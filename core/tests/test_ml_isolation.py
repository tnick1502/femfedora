"""Scheduled research estimates are a read-time projection outside the clinical transaction."""

from concurrent.futures import ThreadPoolExecutor
from threading import Event

import pytest
from fastapi.testclient import TestClient

from conftest import KB, Clock, fake_predict, new_pregnancy, obs
from pregnancy_core import Core, HDPHistory, consilium, default_components
from pregnancy_core.api import create_app


@pytest.fixture
def episode(tmp_path):
    clock, calls = Clock(), []

    def ptb(snapshot):
        calls.append(("ptb", core.db._conn().in_transaction))
        return fake_predict([])(snapshot)

    def hdp(snapshot):
        calls.append(("hdp", core.db._conn().in_transaction))
        return {"input_contract_version": HDPHistory.CONTRACT, "status": "OK",
                "model_version": "test-hdp", "probabilities": {"hdp_recorded": 0.19}}

    core = Core(f"sqlite:///{tmp_path / 'isolation.db'}", KB,
                default_components(KB, preterm_predict=ptb, hdp_predict=hdp), clock=clock)
    try:
        pid = new_pregnancy(core, clock)
        accepted = core.ingest(pid, [
            obs("dating.established", {"established_on": "2026-10-10", "edd": "2027-02-24"},
                clock, "confirmed-date", source="doctor"),
        ])
        assert accepted["state_status"] == "fresh" and accepted["accepted"] == 1
        assert not calls
        yield core, pid, clock, calls
    finally:
        core.db.close()


def test_clinical_paths_never_start_a_model_even_on_cold_reads(episode):
    core, pid, clock, calls = episode
    clock.advance(days=1)
    assert core.tick() == 1
    assert core.get_state(pid, include_experts=False).risk("ml.preterm_woman") is None
    assert core.evaluate(pid, "calc.preeclampsia_history").kind == "calculator"
    base = f"/v1/pregnancies/{pid}"
    v2 = f"/v2/episodes/{pid}"
    with TestClient(create_app(core, api_keys={"doctor": ["doctor"]}),
                    headers={"X-Api-Key": "doctor"}) as api:
        for path in (base + "/state", v2 + "/state", v2 + "/timeline-events", base + "/context",
                     base + "/patient", base + "/zone", base + "/outbox"):
            clock.advance(days=1)
            response = api.get(path)
            assert response.status_code == 200 and "ml.preterm_woman" not in response.text
        assert api.post(base + "/evaluate/calc.preeclampsia_history").status_code == 200
        assert api.post(base + "/evaluate/ml.preterm_woman").status_code == 404
        assert api.post(base + "/consilium", json={}).status_code == 200
    assert not calls


def test_research_reads_compute_once_without_persisting_scores_or_failures(episode, monkeypatch):
    core, pid, clock, calls = episode
    clock.advance(days=1)
    state = core.get_state(pid)
    assert state.risk("ml.preterm_woman").attached == "20–36"
    assert state.risk("ml.hdp_history") is None
    assert calls == [("ptb", False)]
    calls.clear()
    assert core.evaluate(pid, "ml.hdp_history").value == 0.19
    assert calls == [("hdp", False)]
    ptb = next(c for c in core.components if c.id == "ml.preterm_woman")

    def unavailable(snapshot):
        raise FileNotFoundError

    with monkeypatch.context() as patch:
        patch.setattr(ptb, "_predict", unavailable)
        assert core.get_state(pid).risk(ptb.id).status == "MODEL_UNAVAILABLE"
    assert core.get_state(pid, legacy=True).risk(ptb.id).status == "OK"
    cached = core.db.q("SELECT state FROM snapshot WHERE pregnancy_id = ?", (pid,))[0]["state"]
    assert "ml.preterm_woman" not in cached and "ml.hdp_history" not in cached
    calls.clear()
    clock.advance(days=1)
    panel = core.get_expert_panel(pid)
    assert [r["status"] for r in panel["experts"]] == ["OK", "OK"]
    assert calls == [("ptb", False), ("hdp", False)]
    calls.clear()
    core.end_pregnancy(pid)
    assert core.get_state(pid).risk(ptb.id) is None
    assert all(r["status"] == "NOT_APPLICABLE" for r in core.get_expert_panel(pid)["experts"])
    assert not calls


def test_slow_panel_cannot_block_concurrent_urgent_observation(episode, monkeypatch):
    core, pid, clock, calls = episode
    started, release = Event(), Event()
    ptb = next(c for c in core.components if c.id == "ml.preterm_woman")
    predict = ptb._predict

    def slow_prediction(snapshot):
        started.set()
        if not release.wait(10):
            raise TimeoutError
        return predict(snapshot)

    monkeypatch.setattr(ptb, "_predict", slow_prediction)
    # Force the reader to rebuild first. The writer must finish while the model
    # is still waiting, and the panel must keep the original snapshot identity.
    clock.advance(days=1)
    with ThreadPoolExecutor(max_workers=2) as pool:
        panel = pool.submit(core.get_expert_panel, pid)
        try:
            assert started.wait(5)
            report = obs("bp", {"sys": 165, "dia": 112}, clock, "urgent", hours_ago=0)
            updated = pool.submit(core.ingest, pid, [report]).result(timeout=5)
            assert updated["state_status"] == "fresh" and updated["alerts"]
            assert core.get_zone(pid).priority == "emergency"
            assert not calls
        finally:
            release.set()
        previous = panel.result(timeout=5)
    assert previous["facts_seq"] + 1 == updated["facts_seq"]
    assert calls == [("ptb", False), ("hdp", False)]
    with pytest.raises(ValueError, match="different snapshot"):
        consilium.research_context(core.get_context(pid), previous)
