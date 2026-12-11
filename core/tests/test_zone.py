from fastapi.testclient import TestClient

from conftest import new_pregnancy, obs
from pregnancy_core import consilium
from pregnancy_core.api import create_app
from pregnancy_core.reasoning import ReasoningSignals
from pregnancy_core.zone import assess_zone


class StubLLM:
    def complete(self, blocks):
        return "Тестовый ответ"


def test_recorded_zone_distinguishes_sparse_data_from_no_attention_signals(env):
    core, clock, _ = env
    pid = core.create_pregnancy("zone-test")
    empty = core.get_zone(pid)
    assert empty.color == "yellow" and empty.reasons[0].code == "dating_missing"

    core.ingest(pid, [obs("dating.lmp", {"date": "2026-10-13"}, clock, "lmp"),
                      obs("anamnesis.prev_preeclampsia", "unknown", clock, "unknown-history")])
    dated = core.get_zone(pid)
    assert dated.color == "yellow" and dated.reasons[0].code == "clinical_data_missing"
    gap = next(r for r in dated.notes if r.ref == "rf.bp_severe")
    assert gap.code == "optional_observation_gap" and gap.missing == ["bp: за 24 ч."]
    assert dated.clinical_coverage == "limited" and dated.priority == "insufficient_data"

    core.ingest(pid, [obs("bp", {"sys": 115, "dia": 75}, clock, "normal-bp")])
    green = core.get_zone(pid)
    assert green.color == "green"
    assert green.clinical_scope == "recorded_facts_only" and green.message_safety == "not_assessed"
    assert green.clinical_coverage == "limited" and green.priority == "none"
    assert green.snapshot.kb_review == "includes_draft" and green.snapshot.facts_seq == 3
    assert [r.code for r in green.reasons] == ["no_attention_signals"]
    assert core.get_context(pid, "clinician")["zone"] == core.get_context(pid)["zone"] == green.model_dump()
    clock.advance(days=1)
    stale = core.get_zone(pid)
    assert stale.color == "green" and stale.snapshot.facts_seq == green.snapshot.facts_seq
    assert stale.as_of_date != green.as_of_date and any(r.ref == "rf.bp_severe" for r in stale.notes)
    assert not core.get_state(pid).alerts and not core.get_state(pid).pending_checks


def test_recorded_alerts_take_precedence_and_update_after_correction(env):
    core, clock, _ = env
    pid = new_pregnancy(core, clock)
    core.ingest(pid, [obs("bp", {"sys": 165, "dia": 110}, clock, "bp-zone", hours_ago=0),
                      obs("symptom.nausea", {"severity": 3}, clock, "nausea-zone")])
    before = core.get_state(pid)
    signals = ReasoningSignals(source_ref="message:normal", model_version="test-v1", safety_route="normal")
    ctx = core.get_context(pid)
    result = consilium.run(ctx, None, signals=signals)
    assessment = core.get_zone(pid, signals)
    assert result["generation"] == "clinical_template" and result["zone"] == assessment.model_dump()
    assert assessment.color == "red" and assessment.message_safety == "normal"
    assert assessment.priority == "emergency"
    alerts = [r for r in assessment.reasons if r.code == "clinical_alert"]
    assert [(r.ref, r.status, r.color) for r in alerts] == [
        ("rf.bp_severe", "emergency", "red"),
        ("rf.nausea_severe", "contact_doctor", "yellow"),
    ]
    assert alerts[0].evidence == [before.latest["bp"].obs_id] and alerts[0].ref_version == "2"
    assert alerts[0].because and alerts[0].source_refs[0]["source"] == "ru_preeclampsia_2024"
    with_message = signals.model_copy(update={"safety_route": "urgent"})
    assert core.get_zone(pid, with_message).priority == "emergency"

    core.ingest(pid, [obs("bp", {"sys": 115, "dia": 75}, clock, "bp-zone", hours_ago=0)])
    after = core.get_zone(pid)
    assert after.color == "yellow"
    assert {r.ref for r in after.reasons if r.code == "clinical_alert"} == {"rf.nausea_severe"}
    recombined = consilium.run(ctx | {"zone": after.model_dump()}, None)
    assert recombined["zone"]["color"] == "red" and recombined["generation"] == "clinical_template"
    assert recombined["zone"]["clinical_scope"] == "safety_only" and recombined["zone"]["snapshot"] is None
    for zone in ({"version": "zone-v1", "color": "green"}, {"version": "zone-v2", "color": "green"}):
        assert consilium.run(ctx | {"zone": zone}, None)["zone"]["priority"] == "emergency"
    assert not any(event["kind"].startswith("zone.") for event in core.outbox(pid))


def test_pending_check_and_calculator_results_use_existing_routes(env):
    core, clock, _ = env
    pid = new_pregnancy(core, clock)
    core.ingest(pid, [obs("symptom.headache", {"severity": 2}, clock, "headache-zone"),
                      obs("lab.hb", 100, clock, "hb-zone", source="lab", metadata={"altitude_adjusted": True})])
    ctx = core.get_context(pid)
    result = consilium.run(ctx, StubLLM())
    assert result["reasoning_plan"]["action"] == "answer" and result["zone"]["color"] == "yellow"
    reasons = {r["ref"]: r for r in result["zone"]["reasons"]}
    assert reasons["rf.headache_after_20w"]["code"] == "pending_check"
    assert result["zone"]["priority"] == "measurement_required" and "headache" not in reasons
    assert reasons["rf.headache_after_20w"]["missing"] == ["bp: после начала симптома"]
    assert result["outputs"]["summarizer"].startswith(reasons["rf.headache_after_20w"]["text"])
    assert reasons["calc.anaemia_who"]["code"] == "calculator_followup"
    assert "ml.preterm_woman" not in reasons

    core.ingest(pid, [obs("lab.hb", 65, clock, "hb-zone", source="lab", metadata={"altitude_adjusted": True})])
    urgent = consilium.run(core.get_context(pid), None)
    calculator_reasons = [r for r in urgent["zone"]["reasons"] if r["ref"] == "calc.anaemia_who"]
    assert urgent["generation"] == "clinical_template" and urgent["zone"]["color"] == "red"
    assert [r["code"] for r in calculator_reasons] == ["clinical_alert"]


def test_timeline_reasons_follow_applicability_and_dates(env):
    core, clock, _ = env
    pid = new_pregnancy(core, clock)
    core.ingest(pid, [obs("timeline.fact", {"subject_id": "woman-1", "episode_id": pid, "code": "episode.profile",
                                           "value": "normal_singleton"}, clock, "profile", source="doctor")])
    assessment = core.get_zone(pid)
    assert any(note.code == "timeline_missed_window" and ":kr288.us_t2:" in note.ref for note in assessment.notes)
    assert all("@w" not in note.ref for note in assessment.notes if note.ref)

def test_zone_http_works_without_llm_and_does_not_store_message_signals(env):
    core, clock, _ = env
    pid = new_pregnancy(core, clock, lmp="2026-10-13")
    core.ingest(pid, [obs("bp", {"sys": 115, "dia": 75}, clock, "bp-zone")])
    client = TestClient(create_app(core, api_keys={"test-key": ["app"]}))
    url = f"/v1/pregnancies/{pid}"
    auth = {"X-Api-Key": "test-key"}
    assert client.get(f"{url}/zone").status_code == 401
    assert client.get("/v1/pregnancies/unknown/zone", headers=auth).status_code == 404
    recorded = client.get(f"{url}/zone", headers=auth).json()
    assert recorded["color"] == "green" and not recorded["has_message"]
    prior_state, prior_events = core.get_state(pid), core.outbox(pid)
    missing = client.post(f"{url}/zone", headers=auth, json={"has_message": True}).json()
    assert missing["color"] == "yellow" and missing["reasons"][0]["code"] == "message_not_assessed"
    assert missing["has_message"] and missing["clinical_coverage"] == recorded["clinical_coverage"]
    signals = {"source_ref": "message:test", "model_version": "test-v1",
               "available": False, "safety_route": "urgent"}
    professional = signals | {"safety_route": "recommend_professional"}
    followup = client.post(f"{url}/zone", headers=auth, json={"signals": professional}).json()
    assert followup["color"] == "yellow" and followup["reasons"][0]["code"] == "message_professional"
    normal = signals | {"available": True, "safety_route": "normal"}
    assessed = client.post(f"{url}/zone", headers=auth, json={"signals": normal}).json()
    assert assessed["color"] == "green" and assessed["message_safety"] == "normal"
    urgent = client.post(f"{url}/zone", headers=auth, json={"signals": signals}).json()
    assert urgent["color"] == "red" and urgent["reasons"][0]["ref"] == "message:test"
    assert client.post(f"{url}/consilium", headers=auth, json={"signals": signals}).json()["zone"] == urgent
    assert client.post(f"{url}/consilium", headers=auth, json={}).json()["generation"] == "deterministic_fallback"
    assert client.get(f"{url}/zone", headers=auth).json() == recorded
    assert core.get_state(pid) == prior_state and core.outbox(pid) == prior_events


def test_legacy_context_and_unassessed_question_are_not_green(env):
    core, clock, _ = env
    pid = new_pregnancy(core, clock, lmp="2026-10-13")
    core.ingest(pid, [obs("bp", {"sys": 115, "dia": 75}, clock, "bp-zone")])
    ctx = core.get_context(pid)
    out = consilium.run(ctx, StubLLM(), question="Есть вопрос")
    assert out["reasoning_plan"]["action"] == "answer"
    assert [r["code"] for r in out["zone"]["reasons"]] == ["message_not_assessed"]
    legacy = {key: value for key, value in ctx.items() if key != "zone"}
    assert assess_zone(legacy).clinical_scope == "safety_only" and assess_zone(legacy).color == "yellow"
    assert assess_zone({}).clinical_scope == "unavailable"
    assert consilium.build_blocks(ctx, "summarizer", "задача") == consilium.build_blocks(legacy, "summarizer", "задача")

    outdated_zone = ctx["zone"] | {"snapshot": ctx["zone"]["snapshot"] | {"facts_seq": 0}}
    mismatched = assess_zone(ctx | {"zone": outdated_zone})
    assert mismatched.color == "yellow" and mismatched.clinical_scope == "safety_only"


def test_normal_repeat_preserves_existing_alert_until_its_rule_window_expires(env):
    core, clock, _ = env
    pid = new_pregnancy(core, clock)
    core.ingest(pid, [obs("bp", {"sys": 165, "dia": 110}, clock, "spike-zone", hours_ago=1),
                      obs("bp", {"sys": 115, "dia": 75}, clock, "repeat-zone", hours_ago=0)])
    assert core.get_zone(pid).priority == "emergency"
    clock.advance(days=1)
    assert core.get_zone(pid).priority == "review"
    assert not core.get_state(pid).alerts
    assert core.get_state(pid).safety_followups[0].rule_id == "rf.bp_severe"
    assert any(e["kind"] == "alert.followup" for e in core.outbox(pid))

def test_zone_marks_completed_episode_as_historical(env):
    core, clock, _ = env
    pid = new_pregnancy(core, clock, lmp="2026-10-13")
    core.ingest(pid, [obs("bp", {"sys": 115, "dia": 75}, clock, "bp-zone")])
    active = core.get_zone(pid)
    assert active.snapshot.episode_status == "active"

    core.end_pregnancy(pid)
    clock.advance(days=3)
    ended = core.get_zone(pid)
    assert ended.snapshot.episode_status == "ended" and ended.as_of_date >= active.as_of_date
    assert not core.get_patient_view(pid)["week_texts"]
    assert ended.snapshot.facts_seq == active.snapshot.facts_seq


def test_dating_outside_calendar_cannot_give_green(env):
    core, clock, _ = env
    pid = new_pregnancy(core, clock, lmp="2026-01-05")
    core.ingest(pid, [obs("bp", {"sys": 115, "dia": 75}, clock, "bp-zone")])
    zone = core.get_zone(pid)
    assert zone.color == "yellow" and zone.clinical_coverage == "limited"
    assert any(reason.code == "dating_outside_timeline" for reason in zone.reasons)
