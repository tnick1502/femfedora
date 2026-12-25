"""Recheck synthetic snapshots with labels confined to the assertions."""
from datetime import date, timedelta
import json
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from scripts.check_v33 import MISSING, PAUSE, PENDING, scenario
from scripts.check_v34 import evaluate
from src.ring_health_v3.adapter_core import RingFertilityComponent34
from src.ring_health_v3.api import app
from src.ring_health_v3.engine import RingHealthV34


@pytest.fixture(scope="module")
def engine():
    return RingHealthV34(cycle_only=True)


def payload(group, seed):
    req, starts, _ = scenario(group, seed)
    req.update(modules=["fertility"], cycle={"period_starts": starts[:-1] if group in MISSING else starts,
                                            "infer_unlogged": False, "period_logs_complete": False})
    return req


@pytest.mark.parametrize("group,seed", [
    ("replication", 35_000_280), ("replication", 35_000_598),
    ("timing", 35_010_012), ("timing", 35_010_100), ("timing", 35_010_172),
    ("timing", 35_010_311), ("timing", 35_010_338), ("timing", 43_010_287),
])
def test_old_cycle_detection_is_suppressed_without_a_new_question(group, seed):
    r = evaluate((group, seed))
    assert r["v33_wrong"] and r["v33_ovulation"] < r["start"].isoformat()
    assert r["v34_pause"] and not r["v34_question"] and not r["v34_ovulation"]


@pytest.mark.parametrize("group,seed,previous_correct", [
    ("long", 35_030_105, 1), ("normal", 36_020_443, 1), ("long", 36_030_330, 1),
    ("long", 35_030_186, 0), ("long", 35_030_321, 0), ("normal", 36_020_054, 0),
])
def test_overdue_intact_cycle_preserves_or_recovers_date(group, seed, previous_correct):
    r = evaluate((group, seed))
    assert r["late"] and r["v33_correct"] == previous_correct and not r["leo_correct"]
    assert r["v34_correct"] and not r["lost"] and not r["v34_high"]
    assert r["gained"] == 1 - previous_correct


@pytest.mark.parametrize("group,seed", [
    ("normal", 37_020_307), ("normal", 37_020_423), ("normal", 49_020_584),
    ("sparse", 45_050_037), ("sparse", 48_050_391),
])
def test_preperiod_dip_or_single_noisy_channel_is_not_a_new_cycle(group, seed):
    r = evaluate((group, seed))
    assert r["v33_correct"] and r["v34_correct"]
    assert r["v34_ovulation"] == r["v33_ovulation"]


@pytest.mark.parametrize("seed,reason", [(42_030_076, "shared_detection"), (44_030_070, "earlier_boundary")])
def test_detection_after_a_possible_split(seed, reason):
    r = evaluate(("long", seed))
    assert r["reason"] == reason and not r["v34_high"]
    assert r["v33_correct"] and r["v34_correct"]
    assert r["v34_ovulation"] == r["v33_ovulation"]


@pytest.mark.parametrize("seed", [35_010_105, 35_010_354, 35_010_519, 35_010_551])
def test_manual_log_clears_previous_cycle_in_difficult_early_cases(seed, engine):
    req = payload("timing", seed)
    _, dates, _ = scenario("timing", seed)
    f = engine.analyze(req)["fertility"]
    assert not f["unlogged_period_suggestions"] and f["data_quality"]["confidence"] != "high"
    req["cycle"]["period_starts"] = dates
    f = engine.analyze(req)["fertility"]
    assert f["cycle_start"] == dates[-1] and f["cycle_start_source"] == "logged"
    assert f["ovulation"]["status"] != "detected"


def test_no_stale_forecast_or_task_and_pending_wins(engine):
    req = payload("replication", 35_000_598)
    cycle = req["cycle"]
    before = engine.analyze_v33(req)["fertility"]
    assert before["next_period"]["late_or_unlogged"]
    f = engine.analyze(req)["fertility"]
    assert f["status"] == PAUSE and not f["unlogged_period_suggestions"]
    assert set(f) == {"status", "data_quality", "ovulation", "unlogged_period_suggestions"}
    ctx = {"profile": req["profile"], "as_of": req["as_of"]}
    values = {"nights": req["nights"], **cycle}
    card = RingFertilityComponent34().compute(values, ctx)
    assert card["result"] == f and card["status"] == "ok" and "insufficient_data" not in card
    cycle["pending_starts"] = ["2026-05-21"]
    assert engine.analyze(req)["fertility"]["status"] == PENDING
    card = RingFertilityComponent34().compute({**values, **cycle}, ctx)
    assert card["insufficient_data"] == ["cycle.period_start_confirmation"]


def test_local_denial_and_explicit_complete_log(engine):
    q = payload("replication", 35_000_280)
    start = date.fromisoformat("2026-07-08")
    for delta in (0, 2, -2, -8):
        q["cycle"]["denied_starts"] = [(start + timedelta(days=delta)).isoformat()]
        assert (engine.analyze(q)["fertility"]["status"] == PAUSE) == (delta == -8)
    q["cycle"].update(period_logs_complete=True, denied_starts=[])
    assert engine.analyze(q)["fertility"] == engine.analyze_v33(q)["fertility"]


def test_lh_evidence_and_no_future_nights(engine):
    q = payload("long", 35_030_186)
    q["lh_tests"] = [{"date": "2026-08-17", "result": "positive"}]
    original = engine.analyze_v33(q)["fertility"]
    updated = engine.analyze(q)["fertility"]
    assert updated["ovulation"] == original["ovulation"]
    q["nights"].append({"date": (date.fromisoformat(q["as_of"]) + timedelta(days=1)).isoformat()})
    with pytest.raises(ValueError):
        engine.analyze(q)


def test_short_tail_observations_in_comparisons_only(engine):
    m = engine.cycle
    key = "temperature_deviation"
    grid = m.grid_for(today_day=3)
    args = (key, np.array([1., 3.]), np.array([.12, .13]), grid,
            {"sd": .2, "rho": .3}, (.3, .01))
    assert m.signal_loglik(*args)[2] is None
    _, evidence, amp = m.signal_loglik(*args, min_obs=1)
    assert np.isfinite(evidence) and evidence != 0 and amp is not None


def test_version_and_contract(monkeypatch, engine):
    q = json.loads((Path(__file__).parent / "fixtures/zabyla-otmetit.json").read_text())
    assert engine.analyze(q)["fertility"] == engine.analyze_v33(q)["fertility"]
    monkeypatch.setenv("RING_HEALTH_API_KEY", "example")
    with TestClient(app) as client:
        assert client.post("/v3.4/analyze", json=q).status_code == 401
        client.headers.update({"Authorization": "Bearer example"})
        assert "ring-health-v3.4.0" in client.get("/health/ready").json()["supported_versions"]
        for request in (q, payload("long", 35_030_186), payload("timing", 35_010_551)):
            reply = client.post("/v3.4/analyze", json=request)
            assert reply.status_code == 200 and reply.json() == engine.analyze(request)
        q["modules"].append("menopause")
        assert client.post("/v3.4/analyze", json=q).json()["menopause"] == (
            client.post("/v3.3/analyze", json=q).json()["menopause"])
        q["profile"]["pregnant"] = None
        assert client.post("/v3.4/analyze", json=q).json()["fertility"]["needed"] == ["profile.pregnant"]
        q["profile"]["pregnant"] = "false"
        assert client.post("/v3.4/analyze", json=q).status_code == 422
