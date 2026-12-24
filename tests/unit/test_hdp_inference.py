"""Contract and parity checks for the temporal CDC HDP model."""

import pytest

from src.inference import cdc_weights, hdp


HISTORY = {
    "age_at_due_date_years": 28, "prepregnancy_bmi": 21.7,
    "previous_live_births": 0, "previous_terminations": 0,
    "previous_preterm_birth": False, "chronic_hypertension": False,
    "preexisting_diabetes": False, "previous_cesarean": False,
    "pregnancy_ongoing": True, "singleton_confirmed": True, "dating_confirmed": True,
}
# Independent input rows and direct predict_proba[:, 1] from the pinned 2023
# artifact. Cases include high parity and cesarean with no prior live birth.
CASES = [
    (HISTORY, [28, 21.7, 0, 0, 0, 0, 0, 0, 0, 0], 0.07911110095638663),
    (dict(HISTORY, age_at_due_date_years=35, prepregnancy_bmi=29.3,
          previous_live_births=6.0, previous_terminations=2.0, preexisting_diabetes=True,
          previous_preterm_birth=True), [35, 29.3, 3, 2, 1, 1, 0, 0, 0, 0], 0.2353349435091848),
    (dict(HISTORY, age_at_due_date_years=39, prepregnancy_bmi=36.8,
          previous_live_births=1, preexisting_diabetes=True, previous_cesarean=True),
     [39, 36.8, 1, 0, 1, 0, 1, 0, 0, 0], 0.2687833546294818),
    (dict(HISTORY, age_at_due_date_years=29, prepregnancy_bmi=19.5,
          previous_terminations=1, previous_cesarean=True),
     [29, 19.5, 0, 1, 0, 0, 1, 0, 0, 0], 0.06623402366159097),
]


class Model:
    feature_names_ = list(hdp.FEATURES)
    classes_ = [0, 1]
    output = [[0.81, 0.19]]

    def predict_proba(self, rows, thread_count):
        self.rows = rows
        return self.output


@pytest.fixture
def model(monkeypatch):
    fake = Model()
    monkeypatch.setattr(hdp, "load_catboost", lambda key: {"hdp": fake}[key])
    return fake


def assert_failure(result, status):
    assert result["status"] == status
    assert result["input_contract_version"] == "hdp-history-v1"
    assert result["reasons"] and "secret" not in str(result["reasons"])
    assert "probabilities" not in result


@pytest.mark.parametrize("history,row,expected", CASES)
def test_complete_history_contract(model, history, row, expected):
    assert hdp.predict_hdp(history) == {
        "input_contract_version": "hdp-history-v1",
        "status": "OK",
        "model_version": "cdc-hdp-catboost-2023-08d1effab5f7",
        "probabilities": {"hdp_recorded": 0.19},
        "reasons": [],
    }
    assert model.rows == [row]


@pytest.mark.parametrize("key", HISTORY)
def test_missing_or_null_never_imputed(monkeypatch, key):
    monkeypatch.setattr(hdp, "load_catboost", lambda _: pytest.fail("Incomplete history reached model"))
    partial = HISTORY.copy()
    del partial[key]
    for history in (partial, {**partial, key: None}):
        assert_failure(hdp.predict_hdp(history), "INSUFFICIENT_DATA")


@pytest.mark.parametrize("changes", [
    {"singleton_confirmed": False}, {"pregnancy_ongoing": False}, {"chronic_hypertension": True},
    {"target_hdp_proxy": 1}, {"rf_ghype": False}, {"gestational_week": 24},
    {"age_at_due_date_years": 35.5}, {"age_at_due_date_years": 56},
    {"previous_live_births": 1.5}, {"previous_live_births": -1},
    {"previous_terminations": 2.5}, {"previous_terminations": 99},
    {"prepregnancy_bmi": 12.9}, {"prepregnancy_bmi": float("inf")},
    {"prepregnancy_bmi": float("nan")}, {"prepregnancy_bmi": "22.5"},
    *({key: int(value)} for key, value in HISTORY.items() if isinstance(value, bool)),
    *({key: False} for key, value in HISTORY.items() if not isinstance(value, bool)),
])
def test_reject_out_of_scope_or_invalid_inputs(model, changes):
    assert_failure(hdp.predict_hdp({**HISTORY, **changes}), "OUT_OF_SCOPE")
    assert not hasattr(model, "rows")


@pytest.mark.parametrize("changes", [
    {"age_at_due_date_years": 12}, {"age_at_due_date_years": 50},
    {"previous_live_births": 23}, {"previous_terminations": 29},
    {"prepregnancy_bmi": 69.9}, {"previous_preterm_birth": True},
])
def test_outside_serving_limits(model, changes):
    assert_failure(hdp.predict_hdp({**HISTORY, **changes}), "OOD")
    assert not hasattr(model, "rows")


def test_dating_and_inclusive_limits(model):
    assert_failure(hdp.predict_hdp(dict(HISTORY, dating_confirmed=False)), "INSUFFICIENT_DATA")
    assert hdp.predict_hdp(dict(HISTORY, age_at_due_date_years=13, prepregnancy_bmi=13))["status"] == "OK"
    upper = dict(HISTORY, age_at_due_date_years=49, prepregnancy_bmi=69.80000305175781,
                 previous_live_births=22, previous_terminations=28)
    assert hdp.predict_hdp(upper)["status"] == "OK"
    assert model.rows[0][2:4] == [3, 28]


@pytest.mark.parametrize("error", [FileNotFoundError, ImportError, ValueError])
def test_unavailable_or_unverified_artifact(monkeypatch, error):
    def unavailable(key):
        raise error("secret local path")

    monkeypatch.setattr(hdp, "load_catboost", unavailable)
    assert_failure(hdp.predict_hdp(HISTORY), "MODEL_UNAVAILABLE")


@pytest.mark.parametrize("attribute,wrong_order", [
    ("feature_names_", list(reversed(hdp.FEATURES))), ("classes_", [1, 0]),
])
def test_wrong_feature_or_class_order_is_rejected(model, attribute, wrong_order):
    setattr(model, attribute, wrong_order)
    assert_failure(hdp.predict_hdp(HISTORY), "MODEL_UNAVAILABLE")
    assert not hasattr(model, "rows")


@pytest.mark.parametrize("output", [
    None, [], [0.5, 0.5], [[1]], [[0.1, 0.2, 0.7]], [[0, 1], [1, 0]],
    [[0.8, 0.8]], [[-0.1, 1.1]], [[0.7, float("nan")]], [[float("inf"), 0.3]],
    [[False, True]], [["0.7", "0.3"]],
])
def test_invalid_probabilities(model, output):
    model.output = output
    assert_failure(hdp.predict_hdp(HISTORY), "MODEL_ERROR")


def test_prediction_error(model):
    def broken(*args, **kwargs):
        raise RuntimeError("secret details")

    model.predict_proba = broken
    assert_failure(hdp.predict_hdp(HISTORY), "MODEL_ERROR")


def test_matches_training_transform(model):
    pd = pytest.importorskip("pandas")
    from src.data.preeclampsia_cdc import COLUMNS, FEATURES, clean_frame

    assert list(hdp.FEATURES) == FEATURES
    for (history, _, _), dead in zip(CASES, (0, 2, 1, 0), strict=True):
        raw = dict.fromkeys(COLUMNS)
        raw.update(source_year=2023, source_row=1, target_hdp_proxy=0, rf_phype=0,
                   mager=history["age_at_due_date_years"], bmi=history["prepregnancy_bmi"],
                   priorlive=history["previous_live_births"] - dead, priordead=dead,
                   priorterm=history["previous_terminations"],
                   rf_pdiab=int(history["preexisting_diabetes"]),
                   rf_ppterm=int(history["previous_preterm_birth"]), rf_cesar=int(history["previous_cesarean"]))
        reference = clean_frame(pd.DataFrame([raw]))[FEATURES].astype("float32")
        assert hdp.predict_hdp(history)["status"] == "OK"
        actual = pd.DataFrame(model.rows, columns=FEATURES, dtype="float32")
        pd.testing.assert_frame_equal(actual, reference, check_exact=True)


@pytest.mark.skipif(not (cdc_weights.EXPORTS / cdc_weights.HDP).is_file(), reason="No local HDP export")
def test_local_temporal_model_matches_reference():
    pytest.importorskip("catboost")
    model = cdc_weights.load_catboost("hdp")
    for history, row, expected in CASES:
        reference = float(model.predict_proba([row], thread_count=1)[0, 1])
        assert reference == pytest.approx(expected, abs=1e-10)
        output = hdp.predict_hdp(history)
        assert output["status"] == "OK"
        assert output["probabilities"]["hdp_recorded"] == reference
