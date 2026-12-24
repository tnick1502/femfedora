from datetime import datetime, timedelta, timezone

from conftest import obs
from fastapi.testclient import TestClient
from pregnancy_core.api import create_app
from pregnancy_core.core import diff
from test_weekly_timeline import pregnancy, write


def test_offset_identity_and_corrupt_snapshot_recovery(env):
    core, clock, _ = env
    pid = pregnancy(env, 155)
    fact = obs("symptom.bleeding", {"severity": 3}, clock, "first")
    first = core.ingest(pid, [fact])
    assert first["snapshot_facts_seq"] == first["facts_seq"]
    shifted = datetime.fromisoformat(fact["observed_at"]).astimezone(timezone(timedelta(hours=3))).isoformat()
    second = core.ingest(pid, [{**fact, "observed_at": shifted}])
    assert second["duplicates"] == 1 and second["facts_seq"] == first["facts_seq"]
    incident = core.get_state(pid).urgent()[0].incident_id
    for field in ("state", "contexts"):
        core.db.q(f"UPDATE snapshot SET {field}='bad json' WHERE pregnancy_id=?", (pid,))
        assert core.get_state(pid).urgent()[0].incident_id == incident
    assert len([e for e in core.outbox(pid) if e["kind"] == "alert.new" and e["incident_id"] == incident]) == 1


def test_incident_evidence_and_resolution_time(env):
    core, clock, _ = env
    pid = pregnancy(env, 155)
    write(env, pid, "symptom.bleeding", {"severity": 3}, "first")
    incident = core.get_state(pid).urgent()[0].incident_id
    closing = {"incident_id": incident, "action": "documented_outcome"}
    assert write(env, pid, "careplan.safety_resolution", closing, "early", ago=1)["rejected"]
    assert write(env, pid, "careplan.safety_resolution", {**closing, "incident_id": "unknown"}, "bad")["rejected"]
    clock.advance(minutes=2)
    write(env, pid, "symptom.bleeding", {"severity": 3}, "second")
    state = core.get_state(pid)
    assert state.urgent()[0].incident_id == incident
    previous = state.model_copy(deep=True)
    previous.urgent()[0].level = "urgent"
    assert any(e["kind"] == "alert.updated" and e["level"] == "emergency" for e in diff(previous, state, core.kb))
    clock.advance(days=2)
    assert [a.incident_id for a in core.get_state(pid).safety_followups] == [incident]
    assert write(env, pid, "careplan.safety_resolution", closing, "close")["accepted"] == 1
    assert not core.get_state(pid).safety_followups
    assert not core._rebuild(pid)["state"].safety_followups


def test_delivery_id_scope_and_preview(env):
    core, _, _ = env
    pid = pregnancy(env, 155)
    api = TestClient(create_app(core, api_keys={"a": ["app"], "d": ["doctor"]}))
    url = f"/v1/pregnancies/{pid}"
    assert api.get(url + "/context?view=clinician", headers={"X-Api-Key": "a"}).status_code == 403
    assert api.get(url + "/context?view=clinician", headers={"X-Api-Key": "d"}).status_code == 200
    assert not any(e.get("preview") for e in api.get(url + "/outbox", headers={"X-Api-Key": "a"}).json())
    assert write(env, pid, "timeline.delivery", {"delivery_id": "event"}, "first")["accepted"] == 1
    assert write(env, pid, "timeline.delivery", {"delivery_id": "event", "kind": "pregnancy_loss"}, "second")["rejected"]
    assert core.get_state(pid).antenatal_closed


def test_concurrent_revision_never_attached_to_wrong_ack(env, monkeypatch):
    core, clock, _ = env
    pid = pregnancy(env, 155)
    original = core._rebuild
    prior = core.get_state(pid).meta.facts_seq

    def between_commit_and_rebuild(key):
        monkeypatch.setattr(core, "_rebuild", original)
        core.ingest(key, [obs("person.height_cm", 168, clock, "height")])
        return original(key)

    monkeypatch.setattr(core, "_rebuild", between_commit_and_rebuild)
    ack = core.ingest(pid, [obs("lab.hb", 111, clock, "hb")])
    assert ack["facts_seq"] == prior + 1 and ack["snapshot_facts_seq"] == prior + 2
    assert ack["state_status"] == "stale" and not ack["alerts"] and not ack["changes"]
