"""Current-cycle review. Synthetic labels are only used by test assertions."""
from datetime import date, timedelta
import json
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from scripts.check_v33 import scenario, evaluate, PAUSE, PENDING
from src.ring_health_v3.adapter_core import RingFertilityComponent33
from src.ring_health_v3.api import app
from src.ring_health_v3.cycle_engine import CycleModel, MODEL_SIGNALS
from src.ring_health_v3.engine import RingHealthV33


@pytest.fixture(scope="module")
def model():
    return RingHealthV33(cycle_only=True)


def missing(seed):
    req, starts, _ = scenario("original", seed)
    req.update(modules=["fertility"], cycle={"period_starts": starts[:-1]})
    return req


def test_continuity_conditions_on_no_new_log():
    # At exactly 50% survival, 90% logging reliability leaves .50 / .55 still open.
    post = {"grid": np.array([12]), "p_o": np.array([.6]), "p_anov": .4}
    per = {"luteal": {"mean": 12.5, "sd": 1.}, "anov_len": {"mean": 24.5, "sd": 1.}}
    cont = CycleModel._continuity
    assert cont(post, per, 25, .9) == pytest.approx(.5 / .55)
    assert cont(post, per, 20, .9) > .999
    assert cont(post, per, 33, .9) < .001
    per["anov_len"]["mean"] = 44
    assert cont(post, per, 33, .9) == pytest.approx(.4)


def test_transition_masks_channels_and_uses_correct_hrv_direction():
    x = np.r_[np.ones(20), np.zeros(7)]
    a = {k: x if k != "lnhrv" else -x for k in MODEL_SIGNALS}
    noise = {k: {"sd": 1.} for k in MODEL_SIGNALS}
    for key in MODEL_SIGNALS:
        a["_use_" + key] = np.full(len(x), True)
    assert CycleModel._transition(a, 20, noise) == set(MODEL_SIGNALS)
    a["_use_temperature_deviation"][22:] = False
    a["lnhrv"] = x
    assert CycleModel._transition(a, 20, noise) == {"resting_hr", "respiratory_rate"}


@pytest.mark.parametrize("seed,checked,expected", [
    (32_000_228, 0, "2026-05-29"),  # before calendar gate
    (32_000_291, 1, "2026-07-21"),  # old split score below threshold
])
def test_both_miss_mechanisms(seed, checked, expected):
    result = evaluate(("original", seed))
    assert result["old_wrong"] and result["checked"] == checked
    assert result["new_suggested"] == expected and result["new_within2"]
    assert not result["new_high"] and not result["new_wrong"]


@pytest.mark.parametrize("infer", [False, True])
def test_answer_paths_and_no_neighbor_reprompt(model, infer):
    q = missing(32_000_228)
    cycle = q["cycle"]
    cycle["infer_unlogged"] = infer
    f = model.analyze(q)["fertility"]
    proposed = f["unlogged_period_suggestions"][0]["date"]
    assert f["status"] == PENDING
    cycle["pending_starts"] = [proposed]
    changed = model.analyze({**q, "nights": []})["fertility"]
    assert changed["status"] == PENDING and changed["unlogged_period_suggestions"][0]["probability"] is None
    cycle.pop("pending_starts")
    for delta in (0, 1, -2):
        cycle["denied_starts"] = [(date.fromisoformat(proposed) + timedelta(days=delta)).isoformat()]
        after = model.analyze(q)["fertility"]
        assert after["status"] == PAUSE and not after["unlogged_period_suggestions"]
    cycle.pop("denied_starts")
    cycle["period_starts"].append("2026-05-28")
    after = model.analyze(q)["fertility"]
    assert after["cycle_start"] == "2026-05-28" and after["cycle_start_source"] == "logged"
    assert after["cycle_day"] == 8


def test_passive_pause_has_no_leaks_or_followup_task(model):
    q = missing(32_000_005)
    f = model.analyze(q)["fertility"]
    assert f == {"status": PAUSE, "ovulation": {"status": "uncertain", "date": None, "interval_80": None},
                 "unlogged_period_suggestions": [],
                 "data_quality": {"confidence": "low", "possible_illness_nights_last14": 1}}
    values = {"nights": q["nights"], **q["cycle"]}
    ctx = {"profile": q["profile"], "as_of": q["as_of"]}
    card = RingFertilityComponent33().compute(values, ctx)
    assert card["result"] == f and card["status"] == "ok" and "insufficient_data" not in card
    values["pending_starts"] = ["2026-05-13"]
    card = RingFertilityComponent33().compute(values, ctx)
    assert card["insufficient_data"] == ["cycle.period_start_confirmation"]


def test_complete_log_and_prior_pending_take_precedence(model):
    q = missing(32_000_228)
    q["cycle"]["period_logs_complete"] = True
    assert model.analyze(q)["fertility"]["status"] == "ok"
    q["cycle"]["pending_starts"] = ["2026-05-29"]
    assert model.analyze(q)["fertility"]["status"] == PENDING


@pytest.mark.parametrize("group,seed", [("long", 33_530_000), ("fever", 33_560_119)])
def test_no_prompt_for_uncorroborated_or_illness_transition(group, seed):
    r = evaluate((group, seed))
    assert r["old_question"] and not r["new_question"] and r["new_pause"]


def test_sparse_measurements_preserve_real_detection():
    r = evaluate(("sparse", 33_550_209))
    assert r["old_correct"] and r["new_correct"]
    assert r["old_ovulation"] == r["new_ovulation"]


def test_prior_fever_is_checked_even_after_the_hold_expires():
    r = evaluate(("anovulatory", 33_540_127))
    assert r["reason"] == "illness" and not r["new_question"]


def test_missing_nights_are_not_a_new_start():
    r = evaluate(("normal", 33_520_019))
    assert r["old_correct"] and r["new_correct"] and not r["new_question"]


def test_sparse_gap_does_not_revive_a_stale_detection_or_mask_a_plausible_long_cycle():
    gap = evaluate(("replication", 34_000_363))
    assert gap["old_wrong"] and gap["new_pause"] and not gap["new_question"]
    ongoing = evaluate(("long", 34_030_088))
    assert ongoing["old_correct"] and ongoing["new_correct"]


def test_inferred_history_cannot_trigger_current_question_if_disabled():
    r = evaluate(("long", 33_530_165))
    assert r["old_question"] and not r["new_question"] and not r["new_pause"]


def test_http_and_profile_gate(monkeypatch, model):
    q = json.loads((Path(__file__).parent / "fixtures/zabyla-otmetit.json").read_text())
    assert model.analyze(q)["fertility"] == model.analyze_v32(q)["fertility"]
    monkeypatch.setenv("RING_HEALTH_API_KEY", "example")
    with TestClient(app) as client:
        assert client.post("/v3.3/analyze", json=q).status_code == 401
        client.headers.update({"Authorization": "Bearer example"})
        assert "ring-health-v3.3.0" in client.get("/health/ready").json()["supported_versions"]
        for payload in (q, missing(32_000_005), missing(32_000_228)):
            res = client.post("/v3.3/analyze", json=payload)
            assert res.status_code == 200 and res.json() == model.analyze(payload)
        q["modules"].append("menopause")
        assert client.post("/v3.3/analyze", json=q).json()["menopause"] == (
            client.post("/v3.2/analyze", json=q).json()["menopause"])
        q["profile"]["pregnant"] = None
        del q["profile"]["breastfeeding"]
        reply = client.post("/v3.3/analyze", json=q).json()
        assert reply["fertility"] == reply["menopause"] == {
            "status": "profile_required", "needed": ["profile.pregnant", "profile.breastfeeding"]}
        q["profile"]["pregnant"] = "false"
        assert client.post("/v3.3/analyze", json=q).status_code == 422
