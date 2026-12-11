"""Cross-layer regressions reproduced from the clinical follow-up audit."""

from datetime import timedelta

from fastapi.testclient import TestClient
import pytest

from conftest import ROOT
from pregnancy_core import Core, default_components, load_kb
from pregnancy_core.api import create_app

from test_weekly_timeline import fact, item, order, pregnancy, result, state, visit, write

HEADERS = {"X-Api-Key": "doctor"}
EXPECTED_EPS = {f"item_scores_{i:02}": 0 for i in range(1, 11)}


def test_baseline_bookkeeping_works_with_draft_rules_disabled(tmp_path, env):
    _, clock, predict = env
    kb = load_kb(ROOT / "knowledge", allow_draft=False)
    core = Core(f"sqlite:///{tmp_path / 'restricted.db'}", kb, default_components(kb), clock=clock)
    instance = core, clock, predict
    try:
        pid = pregnancy(instance, None)
        response = write(instance, pid, "bp", {"sys": 185, "dia": 120}, "pressure", unit="mm[Hg]")
        client = TestClient(create_app(core, api_keys={"doctor": ["doctor"]}))
        patient = client.get(f"/v1/pregnancies/{pid}/patient", headers=HEADERS).json()
        record = client.get(f"/v1/pregnancies/{pid}/state", headers=HEADERS).json()
        assert response["alerts"][0]["level"] == "emergency"
        for view in (response, patient, record):
            assert view["safety"]["assessment_status"] == "incomplete"
            assert view["safety"]["coverage"] == "baseline_only"
        assert patient["zone"]["priority"] == "emergency"
    finally:
        core.db.close()


@pytest.mark.parametrize("ga", [None, 55, 139, 140, 230])
def test_elevated_pressure_triggers_without_dating_or_at_any_gestation(env, ga):
    pid = pregnancy(env, ga)
    response = write(env, pid, "bp", {"sys": 140, "dia": 80}, "pressure", unit="mm[Hg]")
    assert any(a["level"] == "urgent" for a in response["alerts"])


def test_severe_neurological_symptom_and_bp_escalate_but_mild_headache_does_not(env):
    pid = pregnancy(env, 133)
    _, clock, _ = env
    write(env, pid, "symptom.headache", {"severity": 1}, "mild", ago=0)
    clock.advance(minutes=2)
    write(env, pid, "bp", {"sys": 150, "dia": 90}, "pressure", unit="mm[Hg]")
    assert env[0].get_zone(pid).priority == "urgent"
    write(env, pid, "symptom.vision", {"severity": 2}, "vision")
    assert env[0].get_zone(pid).priority == "emergency"
    assert all(x.note is None for x in env[0].get_state(pid).symptoms if x.assessment == "red_flag")


def test_only_pressure_at_or_after_new_headache_closes_the_check(env):
    pid = pregnancy(env, 168)
    _, clock, _ = env
    write(env, pid, "bp", {"sys": 115, "dia": 72}, "morning", unit="mm[Hg]")
    clock.advance(hours=4)
    write(env, pid, "symptom.headache", {"severity": 2}, "new-headache")
    assert env[0].get_state(pid).pending_checks[0].missing == ["bp: после начала симптома"]
    clock.advance(minutes=1)
    for code, value, unit in (("vital.bp_systolic", 115, "mm[Hg]"), ("vital.bp_diastolic", 72, "mm[Hg]"),
                              ("vital.pulse_bpm", 71, "/min")):
        result(env, pid, code, value, unit=unit, visit_id="same-visit")
    assert env[0].get_state(pid).value("bp") == {"sys": 115, "dia": 72, "pulse": 71}
    assert not env[0].get_state(pid).pending_checks


def test_bp_parts_from_distinct_readings_do_not_close_a_new_check(env):
    pid = pregnancy(env, 168)
    write(env, pid, "symptom.headache", {"severity": 2}, "new-headache")
    result(env, pid, "vital.bp_systolic", 115, unit="mm[Hg]", visit_id="visit-a", metadata={"measurement_id": "first"})
    result(env, pid, "vital.bp_diastolic", 72, unit="mm[Hg]", visit_id="visit-a", metadata={"measurement_id": "second"})
    assert env[0].get_state(pid).pending_checks


def test_severe_hb_without_altitude_remains_urgent_but_trusted_hb_wins_over_app(env):
    pid = pregnancy(env, 100)
    write(env, pid, "lab.hb", 65, "verified", ago=1, source="lab", unit="g/L")
    write(env, pid, "lab.hb", 120, "unverified", source="app", unit="g/L")
    state_ = env[0].get_state(pid)
    assert state_.value("lab.hb") == 65 and state_.latest["lab.hb"].source == "lab"
    assert any(a.rule_id == "calc.anaemia_who" for a in state_.urgent())
    assert state_.risk("calc.anaemia_who").status == "INSUFFICIENT_DATA"
    assert any(t.id == "review.hb_metadata" for t in state_.todo)


@pytest.mark.parametrize(("hb", "adjusted", "floor"), [(103, False, "mild"), (92, None, "moderate"), (120, None, None)])
def test_hb_without_altitude_provides_only_a_lower_bound(env, hb, adjusted, floor):
    pid = pregnancy(env, 149)
    metadata = {} if adjusted is None else {"altitude_adjusted": adjusted}
    write(env, pid, "lab.hb", hb, "raw-hb", source="lab", unit="g/L", metadata=metadata)
    card = env[0].get_state(pid).risk("calc.anaemia_who")
    assert (card.status, card.category, card.category_floor) == ("INSUFFICIENT_DATA", None, floor)
    assert any(reason.code == "calculator_followup" and reason.ref == "calc.anaemia_who"
               for reason in env[0].get_zone(pid).reasons) == bool(floor)


def test_epds_item_ten_survives_week_change_and_a_new_low_score(env):
    pid = pregnancy(env, 140)
    core, clock, _ = env
    write(env, pid, "form.calculate_epds", EXPECTED_EPS | {"item_scores_10": 1}, "positive", source="app")
    first = next(a for a in core.get_state(pid).alerts if a.rule_id == "calc.epds")
    clock.advance(days=30)
    write(env, pid, "form.calculate_epds", EXPECTED_EPS, "negative", source="app")
    assert any(a.incident_id == first.incident_id for a in core.get_state(pid).safety_followups)
    write(env, pid, "careplan.safety_resolution", {"incident_id": first.incident_id, "action": "assessed"}, "closed")
    assert not core.get_state(pid).safety_followups
    assert any(e["kind"] == "alert.closed" and e["incident_id"] == first.incident_id for e in core.outbox(pid))


def test_unresolved_alert_moves_to_followup_even_after_episode_ends(env):
    pid = pregnancy(env, 250)
    core, clock, _ = env
    core.end_pregnancy(pid)
    write(env, pid, "symptom.bleeding", {"severity": 3}, "new-bleeding")
    alert = core.get_state(pid).urgent()[0]
    assert alert.level == "emergency"
    clock.advance(days=2)
    assert core.tick() == 1
    assert not core.get_state(pid).alerts and core.get_state(pid).safety_followups
    assert not any(e["kind"] == "alert.closed" and e["incident_id"] == alert.incident_id for e in core.outbox(pid))


@pytest.mark.parametrize("ga,history,urgent", [(84, False, False), (84, True, True), (140, False, True),
                                               (None, False, False), (None, True, True)])
def test_fetal_movement_routing_requires_timing_or_established_perception(env, ga, history, urgent):
    pid = pregnancy(env, ga)
    response = write(env, pid, "symptom.reduced_fetal_movements", {"after_established": history}, "mov", source="app")
    assert any(a["rule_id"] == "rf.reduced_fetal_movements" for a in response["alerts"]) is urgent
    if ga is None and not history:
        assert any(a["rule_id"] == "rf.fetal_movements_context" for a in response["alerts"])


@pytest.mark.parametrize("concept,value,rule", [
    ("symptom.vomiting", {"episodes_last_24h": 6}, "rf.vomiting_or_weight_loss"),
    ("symptom.recent_weight_loss", {"kg_lost_in_last_10_days": 3.1}, "rf.vomiting_or_weight_loss"),
    ("symptom.fever", {"temperature_c": 37.6}, "rf.fever"),
    ("symptom.fluid_leak", {}, "rf.severe_abdominal_pain_or_fluid"),
    ("symptom.lower_abdominal_pain", {"severity": 3}, "rf.severe_abdominal_pain_or_fluid"),
    ("symptom.epigastric_pain", {"severity": 1}, "rf.abdominal_pain_or_swelling"),
    ("symptom.face_or_hand_swelling", {}, "rf.abdominal_pain_or_swelling"),
])
def test_source_backed_new_symptom_inputs(env, concept, value, rule):
    pid = pregnancy(env, None)
    response = write(env, pid, concept, value, "new-symptom", source="app")
    assert not response["rejected"] and any(a["rule_id"] == rule for a in response["alerts"])


def test_patient_and_consilium_use_exact_window_and_do_not_export_phrases_or_private_inputs(env):
    pid = pregnancy(env, 207)
    core, clock, _ = env
    fact(env, pid, "pathway.ogtt_eligible", True)
    write(env, pid, "person.birth_date", "1992-03-10", "birth", source="app")
    write(env, pid, "form.calculate_epds", EXPECTED_EPS, "questionnaire", source="app")
    write(env, pid, "lab.ogtt", {"g0": 4.5}, "old-ogtt", source="lab", unit="mmol/L")
    client = TestClient(create_app(core, api_keys={"doctor": ["doctor"]}))
    patient = client.get(f"/v1/pregnancies/{pid}/patient", headers=HEADERS).json()
    assert any(e["check_id"] == "kr288.ogtt" and e["status"] == "missed_window"
               for e in patient["calendar"]["positions"])
    assert all(t["id"] != "ogtt" for t in patient["todo"])
    md = core.get_context(pid)["context_md"]
    assert "1992-03-10" not in md and "item_scores" not in md and clock().date().isoformat() in md
    assert "Точные сроки календаря v1.1" in md
    snapshot = client.get(f"/v1/pregnancies/{pid}/state", headers=HEADERS).json()
    assert not any(r["mode"] == "SHADOW" for r in snapshot["risks"])
    assert client.post(f"/v1/pregnancies/{pid}/evaluate/ml.preterm_woman", headers=HEADERS).status_code == 404


def test_late_rhd_baseline_is_scheduled_and_late_presample_is_not_on_time(env):
    pid = pregnancy(env, 200)
    result(env, pid, "lab.rh_d", "negative", ago=5)
    visit(env, pid, "late-booking", ago=1, booking=True)
    assert item(env, pid, "kr288.anti_rh.1").reason == "rhd_late_booking"
    assert item(env, pid, "kr288.anti_rh.1").timing == "due"
    pid = pregnancy(env, 201)
    result(env, pid, "lab.rh_d", "negative", ago=15)
    result(env, pid, "lab.anti_rh_antibodies", "not_detected", "early-rh", ago=20)
    order(env, pid, "kr288.anti_d", "prophylaxis", 196, 210, ago=3)
    result(env, pid, "lab.anti_rh_antibodies", "not_detected", "late-rh", ago=2,
           reported_at=(env[1]() - timedelta(days=1)).isoformat(),
           metadata={"clinician_order_id": "prophylaxis"})
    late = item(env, pid, "kr288.anti_rh.3")
    assert (late.start_day, late.end_day) == (196, 196)
    assert late.fulfillment == "performed_late" and not late.required_action_ids


def test_calculated_ogtt_applicability_requires_normal_lab_and_known_exclusions(env):
    pid = pregnancy(env, 169)
    result(env, pid, "lab.glucose_fasting_venous", 4.6, unit="mmol/L",
           metadata={"fasting_confirmed": True, "specimen_type": "venous_plasma"})
    assert item(env, pid, "kr288.ogtt").applicability == "needs_info"
    fact(env, pid, "dx.carb_metabolism_disorder", False)
    fact(env, pid, "indication.ogtt_contraindication", False)
    assert item(env, pid, "kr288.ogtt").applicability == "applicable"
    fact(env, pid, "indication.ogtt_contraindication", True)
    assert item(env, pid, "kr288.ogtt").applicability == "not_applicable"


def test_duplicate_result_identity_is_visible_and_cannot_close_item(env):
    pid = pregnancy(env, 245)
    metadata = {"vaginal_and_rectal_sampling": True, "method_culture_or_validated_pcr": True}
    result(env, pid, "lab.gbs", "negative", "shared", metadata=metadata)
    write(env, pid, "timeline.result", {"code": "lab.gbs", "result_id": "shared", "value": "positive",
          "performed": True, "confirmation": "confirmed", "quality": "valid", "metadata": metadata}, "other-record")
    assert item(env, pid, "kr288.gbs").fulfillment == "not_done"
    assert "review_conflicting_result_identity" in state(env, pid).required_action_ids
    assert state(env, pid).result_conflicts[0].result_id == "shared"


def test_dating_review_is_for_clinician_and_verified_early_ultrasound_is_usable(env):
    pid = pregnancy(env, 74)
    date = env[1]().date().isoformat()
    write(env, pid, "dating.us", {"exam_date": date, "ga_days": 62}, "unverified", source="app")
    record = env[0].get_state(pid)
    assert record.timeline_v1_1.scope == "dating_review"
    assert record.todo[0].id == "dating.review"
    write(env, pid, "dating.us", {"exam_date": date, "ga_days": 62, "dating_method": "crown_rump_length"}, "verified")
    assert state(env, pid).ga_days == 62 and state(env, pid).scope == "antenatal"
    assert write(env, pid, "dating.lmp", {"date": date, "cycle_days": 200}, "cycle")["rejected"]


def test_protected_consilium_falls_back_without_exporting_facts_to_llm(env):
    pid = pregnancy(env, 140)

    class ForbiddenLLM:
        def complete(self, blocks):
            pytest.fail("Protected clinical endpoint sent context to an unguarded provider")

    client = TestClient(create_app(env[0], llm=ForbiddenLLM(), api_keys={"doctor": ["doctor"]}))
    reply = client.post(f"/v1/pregnancies/{pid}/consilium", json={"question": "Что с анализами?"}, headers=HEADERS)
    assert reply.json()["generation"] == "deterministic_fallback"


def test_ordered_late_ogtt_is_interpreted_and_found_again_after_week_change(env):
    pid = pregnancy(env, 208)
    fact(env, pid, "pathway.ogtt_eligible", True)
    order(env, pid, "kr288.ogtt", "late-order", 207, 220, ago=1)
    result(env, pid, "lab.ogtt_75g", {"g0": 5.3, "g60": 7.0, "g120": 5.5},
           unit="mmol/L", order_id="late-order", method="test-method",
           metadata={"load_g": 75, "specimen_type": "venous_plasma", "preparation_valid": True,
                     "measurement_timepoints": [0, 60, 120]})
    first = env[0].get_state(pid).risk("calc.ogtt_who")
    assert first.category == "gdm_criteria" and first.details["schedule_basis"] == "ru_gdm_2024_late_order"
    env[1].advance(days=20)
    assert env[0].get_state(pid).risk("calc.ogtt_who").category == "gdm_criteria"


@pytest.mark.parametrize("ga", [197, 208])
def test_unscheduled_negative_ogtt_does_not_clear_routine_screening(env, ga):
    pid = pregnancy(env, ga)
    fact(env, pid, "pathway.ogtt_eligible", True)
    write(env, pid, "lab.ogtt", {"g0": 4.5, "g60": 7.0, "g120": 5.2},
          "out-of-window", source="lab", unit="mmol/L",
          metadata={"venous_plasma": True, "preparation_valid": True})
    card = env[0].get_state(pid).risk("calc.ogtt_who")
    assert (card.status, card.category) == ("MANUAL_REVIEW", None)
    assert "24+0–28+0" in card.reasons[-1]
    assert item(env, pid, "kr288.ogtt").timing == "missed_window"


@pytest.mark.parametrize(("code", "value", "unit", "ga", "action"), [
    ("lab.anti_rh_antibodies", "detected", None, 132, "review_detected_rh_antibodies"),
    ("lab.glucose_fasting_venous", 5.4, "mmol/L", 130, "review_elevated_fasting_glucose"),
    ("lab.gbs", "positive", None, 255, "review_gbs_for_delivery"),
])
def test_confirmed_calendar_finding_reaches_app_zone(env, code, value, unit, ga, action):
    pid = pregnancy(env, ga)
    visit(env, pid, "booking", ago=ga - 70, booking=True)
    result(env, pid, "lab.rh_d", "negative", ago=ga - 70)
    extra = {"unit": unit} if unit else {}
    if code == "lab.glucose_fasting_venous":
        extra["metadata"] = {"fasting_confirmed": True, "specimen_type": "venous_plasma"}
    if code == "lab.gbs":
        extra["metadata"] = {"vaginal_and_rectal_sampling": True, "method_culture_or_validated_pcr": True}
    assert not result(env, pid, code, value, **extra)["rejected"]
    app = TestClient(create_app(env[0], api_keys={"app": ["app"]}))
    zone = app.get(f"/v1/pregnancies/{pid}/patient", headers={"X-Api-Key": "app"}).json()["zone"]
    assert zone["color"] == "yellow"
    assert any(reason["ref"] == action for reason in zone["reasons"])


def test_safety_incident_survives_loss_of_snapshot_and_replay(env):
    pid = pregnancy(env, 155)
    core, clock, _ = env
    write(env, pid, "symptom.bleeding", {"severity": 3}, "new-bleeding")
    incident = core.get_state(pid).urgent()[0].incident_id
    clock.advance(days=2)
    core.db.q("DELETE FROM snapshot WHERE pregnancy_id = ?", (pid,))
    refreshed = core.get_state(pid)
    assert refreshed.safety_followups[0].incident_id == incident
    assert sum(e["kind"] == "alert.new" and e["incident_id"] == incident for e in core.outbox(pid)) == 1
    write(env, pid, "careplan.safety_resolution", {"incident_id": incident, "action": "documented_outcome"}, "closed")
    core.db.q("DELETE FROM snapshot WHERE pregnancy_id = ?", (pid,))
    assert not core.get_state(pid).safety_followups
    assert sum(e["kind"] == "alert.closed" and e["incident_id"] == incident for e in core.outbox(pid)) == 1


def test_epds_item_ten_routes_even_if_other_items_have_not_arrived(env):
    pid = pregnancy(env, None)
    response = write(env, pid, "form.calculate_epds", {"item_scores_10": 1}, "partial-epds", source="app")
    assert response["accepted"] == 1
    assert any(a["rule_id"] == "calc.epds" for a in response["alerts"])
    assert env[0].get_state(pid).value("form.calculate_epds")["item_scores_01"] is None
