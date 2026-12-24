"""The enriched research cohort must not rewrite the original clinical scenarios."""

import yaml

from pregnancy_core import default_components
from pregnancy_core.risk import PRETERM_INPUTS, PretermWoman
from tools import seed_pregnancy_cohort as cohort
from tools.ml_cohort_history import enriched_cases


def test_only_history_is_added_and_only_empty_cards_change_priority():
    original = yaml.safe_load(cohort.CASES.read_text(encoding="utf-8"))["cases"]
    enriched = enriched_cases()
    changes = set()
    for case, base in zip(enriched, original, strict=True):
        for step, old in zip(case["steps"], base["steps"], strict=True):
            if step["expect"]["priority"] != old["expect"]["priority"]:
                changes.add((case["id"], step["day"]))
                assert old["expect"]["priority"] == "insufficient_data"
                assert step["expect"]["priority"] == "none"
                old["expect"]["priority"] = "none"
            previous = old.get("observations", [])
            additions = step.get("observations", [])[len(previous):]
            for record in additions:
                assert record["source_ref"].startswith("synthetic-history-")
                if record["concept"] == "dating.us":
                    assert record["value"]["dating_method"] == "crown_rump_length"
                    assert record["sample_day"] == record["value"]["ga_days"] <= step["day"]
            if additions:
                old["observations"] = [*previous, *additions]
    assert changes == {("delayed-ogtt", 196), ("delayed-ogtt", 197), ("dating-review", 99)}
    assert enriched == original


def test_model_input_coverage_at_each_checkpoint_without_loading_weights(tmp_path, monkeypatch):
    seen, incomplete, eligible, calls = set(), set(), set(), []

    def capture(snapshot):
        # Exercise the real shadow adapter and keep the test independent of model binaries.
        calls.append(snapshot)
        return {"status": "MODEL_UNAVAILABLE", "reasons": ["offline test"],
                "input_contract_version": PretermWoman.CONTRACT}

    monkeypatch.setattr(cohort, "default_components", lambda kb: default_components(
        kb, preterm_predict=capture, hdp_predict=lambda _: {"input_contract_version": "hdp-history-v1",
                                                            "status": "MODEL_UNAVAILABLE"}))
    check = cohort._check

    def inspect(core, pid, step, response):
        actual, checked = check(core, pid, step, response)
        state = core.get_state(pid)
        key = (state.timeline_v1_1.subject_id.removeprefix("synthetic-"), step["day"])
        seen.add(key)
        values = {name: state.value(concept) for name, concept in PRETERM_INPUTS.items()}
        assert len(values) == 9
        if any(value in (None, "unknown") for value in values.values()):
            incomplete.add(key)
            assert state.value("derived.age_at_edd") is None
            return actual, checked
        assert state.value("derived.dating_confidence") == "high" and not state.dating.unresolved
        assert 13 <= values["age_at_due_date_years"] <= 49 and 13 <= values["prepregnancy_bmi"] <= 69.8
        assert 0 <= values["previous_live_births"] <= 22 and 0 <= values["previous_terminations"] <= 28
        assert not values["previous_preterm_birth"] or values["previous_live_births"] > 0
        assert 0 <= values["prepregnancy_cigarettes_per_day"] <= 96
        assert all(type(values[name]) is bool for name in (
            "previous_preterm_birth", "previous_cesarean", "preexisting_diabetes", "chronic_hypertension"))
        assert state.value("pregnancy.plurality") == (2 if key[0] == "twins" else 1)
        if (state.week and not state.antenatal_closed and 140 <= state.week.ga_days <= 258
                and state.value("pregnancy.plurality") == 1):
            eligible.add(key)
            panel = core.get_expert_panel(pid)
            assert {**values, "gestational_week": state.week.week, "gestational_day": state.week.ga_days % 7,
                    "pregnancy_ongoing": True, "singleton_confirmed": True, "dating_confirmed": True} in calls
            assert panel["experts"][0]["mode"] == "SHADOW"
            assert "ml.preterm_woman" not in actual["context_md"]
        return actual, checked

    monkeypatch.setattr(cohort, "_check", inspect)
    counts = cohort._replay(tmp_path / "synthetic-ml.sqlite", enriched_cases(), True)
    assert counts["pregnancy"] == 16 and len(seen) == counts["cohort_checkpoint"] == 54
    assert incomplete == {("hypertension", 70), ("undated", 0), ("dating-review", 81)}
    assert len(eligible) == 27 and len({case for case, _ in eligible}) == 11
    assert ("preterm", 236) in eligible and ("ivf", 170) in eligible
