"""Compatibility and decision boundaries for the explicitly selected 3.1 contract."""

import copy
import json
from pathlib import Path

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from src.ring_health_v3.adapter_core import RingFertilityComponent31, RingMenopauseComponent31
from src.ring_health_v3.api import app
from src.ring_health_v3.cycle_engine import CycleModel
from src.ring_health_v3.engine import RingHealthV3, RingHealthV31
from src.ring_health_v3.schema import AnalyzeRequest31

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def eng():
    return RingHealthV31()


def example(name="fertility_in_window"):
    data = json.loads((ROOT / "examples" / f"{name}_input.json").read_text())
    # Explicit synthetic answer for exercising the model. Never impute it in the engine.
    data["profile"]["hormonal_contraception"] = False
    return data


def test_fever_repro_and_unchanged_control(eng):
    q = example()
    before = json.loads((ROOT / "examples/fertility_in_window_output.json").read_text())
    result = eng.analyze(q)
    assert result["model_version"] == "ring-health-v3.1.0"
    assert before["artifact_registry_sha256"] == result["artifact_registry_sha256"]
    assert before["fertility"] == result["fertility"]
    for row in q["nights"][-4:]:
        row["temperature_deviation"] = round(row["temperature_deviation"] + .5, 2)
        row["resting_hr"] += 6
    f = eng.analyze(q)["fertility"]
    assert f["ovulation"]["status"] != "detected"
    assert f["data_quality"]["possible_illness_nights_last14"] == 4
    assert f["data_quality"]["confidence"] != "high"
    clean = eng.analyze(example("fertility_ovulation_confirmed"))["fertility"]
    assert clean["ovulation"]["status"] == "detected"


def watch(offsets, *, after=0, rise=.3, pulse=4):
    frame = pd.DataFrame({"temperature_deviation": [0.] * (22 + max(offsets) + after), "resting_hr": 60.})
    for offset in offsets:
        frame.loc[21 + offset] += [rise, pulse]
    return CycleModel.illness_mask(frame, watch=True)


def test_five_calendar_days_and_full_fourteen_day_hold():
    assert not watch([0])[2] and not watch([0, 5])[2]
    assert not watch([0, 4], rise=.29)[2] and not watch([0, 4], pulse=3)[2]
    assert watch([0, 4])[1:] == (2, True)
    assert watch([0, 4], after=13)[1:] == (1, True)
    assert watch([0, 4], after=14)[1:] == (0, True)
    assert watch([0, 4], after=15)[1:] == (0, False)
    assert not watch([0, 1, 2, 3], rise=.35, pulse=1)[2]
    assert not watch([0, 1, 2, 3], rise=.55, pulse=0)[2]


def test_logged_only_denial_and_default_use_distinct_posteriors(eng):
    q = json.loads(next((ROOT / "demo_users").glob("03_*/input.json")).read_text())
    q["profile"]["hormonal_contraception"] = False
    suggested = eng.analyze(q)["fertility"]
    assert suggested["cycle_start_source"] == "inferred_from_physiology"
    assert suggested["cycle_start"] == "2026-11-01"
    assert suggested["unlogged_period_suggestions"][0]["probability"] == .886
    q["cycle"]["infer_unlogged"] = False
    logged = eng.analyze(q)["fertility"]
    assert logged["cycle_start"] == "2026-10-03" and logged["cycle_start_source"] == "logged"
    assert logged["cycle_day"] == 38
    assert logged["unlogged_period_suggestions"] == suggested["unlogged_period_suggestions"]
    assert all(logged[key] != suggested[key] for key in ("ovulation", "next_period", "fertile_window"))
    q["cycle"].update(infer_unlogged=True, denied_starts=["2026-11-01"])
    denied = eng.analyze(q)["fertility"]
    assert denied == {**logged, "unlogged_period_suggestions": []}
    q["cycle"]["denied_starts"] = ["2026-11-02"]
    assert eng.analyze(q)["fertility"] == suggested


@pytest.mark.parametrize("changes", [
    {"denied_starts": ["2024-06-24"]}, {"denied_starts": ["2099-01-01"]},
    {"denied_starts": ["2024-06-01"] * 2}, {"denied_starts": ["20240601"]},
    {"infer_unlogged": "false"}, {"infer_unlogged": None},
])
def test_invalid_cycle_overrides(eng, changes):
    q = example()
    q["cycle"].update(changes)
    with pytest.raises(ValueError):
        eng.analyze(q)


def test_profile_gate_applies_to_both_modules_without_emitting_dates(eng):
    q = example()
    q["modules"] = ["fertility", "menopause"]
    for value in (None, "absent"):
        q["profile"]["hormonal_contraception"] = value
        if value == "absent":
            q["profile"].pop("hormonal_contraception")
        result = eng.analyze(q)
        for module in q["modules"]:
            assert result[module] == {"status": "profile_required", "needed": ["profile.hormonal_contraception"]}
    q["profile"]["hormonal_contraception"] = True
    assert all(eng.analyze(q)[m]["status"] == "out_of_scope" for m in q["modules"])
    q["profile"]["hormonal_contraception"] = 0
    with pytest.raises(ValueError):
        eng.analyze(q)


def test_outlier_removed_before_coverage_or_prediction_and_not_mutated(eng):
    q = example()
    q["nights"][-10]["temperature_deviation"] = 3.03
    saved = copy.deepcopy(q)
    result = eng.analyze(q)
    assert saved == q
    assert result["data_quality"]["dropped"] == [
        {"date": q["nights"][-10]["date"], "field": "temperature_deviation", "value": 3.03}]
    q["nights"][-10]["temperature_deviation"] = None
    expected = eng.analyze(q)
    assert result["data_quality"]["coverage"] == expected["data_quality"]["coverage"]
    assert result["fertility"] == expected["fertility"]


def test_majority_rule_ignores_missing_and_keeps_other_channels(eng):
    q = example()
    q["nights"] = [{"date": f"2024-07-0{i}", "temperature_deviation": t, "resting_hr": 65}
                   for i, t in enumerate([-3, 3, 3.01, -3.1, None, None], 1)]
    quality = eng.analyze(q)["data_quality"]
    assert not quality["unit_errors"] and len(quality["dropped"]) == 2
    q["nights"][4]["temperature_deviation"] = 35
    quality = eng.analyze(q)["data_quality"]
    assert quality["unit_errors"] == ["temperature_deviation"] and len(quality["dropped"]) == 5
    assert quality["coverage"]["temperature_deviation"]["nights_last30"] == 0
    assert quality["coverage"]["resting_hr"]["nights_last30"] == 6


def test_oura_and_direct_inputs_have_the_same_range_policy(eng):
    q = example()
    q.pop("nights")
    q["oura"] = {"daily_readiness": [{"day": q["as_of"], "temperature_deviation": -3.5}],
                 "sleep": [{"type": "long_sleep", "day": q["as_of"], "lowest_heart_rate": 60}]}
    quality = eng.analyze(q)["data_quality"]
    assert quality["unit_errors"] == ["temperature_deviation"]
    assert quality["coverage"]["resting_hr"]["nights_last30"] == 1
    assert quality["dropped"][0]["value"] == -3.5


@pytest.mark.parametrize("value", [True, "60", float("nan"), float("inf")])
def test_invalid_types_still_rejected(eng, value):
    q = example()
    q["nights"][1]["resting_hr"] = value
    with pytest.raises(ValueError):
        eng.analyze(q)


def test_interval_allowance_for_variable_cycles_and_undefined_regularity(eng):
    q = example()
    q["cycle"].update(period_starts=["2024-03-01", "2024-03-24", "2024-04-28", "2024-05-26", "2024-06-24"])
    old = RingHealthV3().analyze(q)["fertility"]
    new = eng.analyze(q)["fertility"]
    assert new["insights"]["regularity"] == "somewhat_irregular"
    assert new["data_quality"]["confidence"] != "high"
    for key in ("ovulation", "next_period"):
        left, right = old[key]["interval_80"]
        lo, hi = new[key]["interval_80"]
        assert lo < left <= right < hi
        assert new[key]["date"] == old[key]["date"]
    q["cycle"]["period_starts"] = q["cycle"]["period_starts"][-3:]
    new = eng.analyze(q)["fertility"]
    assert new["insights"]["regularity"] is None and new["data_quality"]["confidence"] != "high"


def test_http_routes_share_weights_but_not_defaults(monkeypatch, eng):
    monkeypatch.setenv("RING_HEALTH_API_KEY", "example")
    headers = {"Authorization": "Bearer example"}
    with TestClient(app) as client:
        q = example()
        q["profile"].pop("hormonal_contraception")
        assert client.post("/v3.1/analyze", json=q).status_code == 401
        assert client.post("/v3/analyze", json=q, headers=headers).json()["fertility"]["status"] == "ok"
        result = client.post("/v3.1/analyze", json=q, headers=headers).json()
        assert result["fertility"]["status"] == "profile_required"
        assert result == eng.analyze(AnalyzeRequest31.model_validate(q))
        q["cycle"]["infer_unlogged"] = False
        assert client.post("/v3/analyze", json=q, headers=headers).status_code == 422
        q["profile"]["hormonal_contraception"] = False
        q["nights"][1]["temperature_deviation"] = 3.03
        assert client.post("/v3.1/analyze", json=q, headers=headers).json() == eng.analyze(q)


def test_v31_components_propagate_questions_and_denials():
    q = json.loads(next((ROOT / "demo_users").glob("03_*/input.json")).read_text())
    values = {"oura": q["oura"], **q["cycle"], "infer_unlogged": False}
    ctx = {"as_of": q["as_of"], "profile": q["profile"]}
    for component in (RingFertilityComponent31(), RingMenopauseComponent31()):
        card = component.compute(values, ctx)
        assert card["mode"] == "SHADOW" and card["status"] == "insufficient_data"
        assert card["insufficient_data"] == ["profile.hormonal_contraception"]
    ctx["profile"]["hormonal_contraception"] = False
    result = RingFertilityComponent31().compute(values, ctx)["result"]
    assert result["cycle_start"] == "2026-10-03" and result["unlogged_period_suggestions"]
    values["denied_starts"] = ["2026-11-01"]
    assert RingFertilityComponent31().compute(values, ctx)["result"]["unlogged_period_suggestions"] == []
