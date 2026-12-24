"""Maternal triage on the journal, including corrections and a lost snapshot."""

from datetime import timedelta

import pytest

from conftest import ROOT, obs
from pregnancy_core import Core, clinical, consilium, default_components, load_kb
from test_weekly_timeline import pregnancy, result, write


@pytest.mark.parametrize(("symptom", "value", "priority"), [
    ("seizure", {}, "emergency"),
    ("loss_of_consciousness", {}, "emergency"),
    ("chest_pain", {}, "emergency"),
    ("severe_dyspnea", {}, "emergency"),
    ("unilateral_leg_pain_or_swelling", {}, "urgent"),
    ("face_or_hand_swelling", {"severity": 3}, "urgent"),
    ("fever", {"temperature_c": 37.9}, "contact_professional"),
    ("fever", {"temperature_c": 38}, "urgent"),
])
def test_maternal_signals_continue_after_episode_end(env, symptom, value, priority):
    core, _, _ = env
    pid = pregnancy(env, None)
    core.end_pregnancy(pid)
    response = write(env, pid, f"symptom.{symptom}", value, "diary", source="app")
    assert len(response["alerts"]) == 1
    assert core.get_zone(pid).priority == priority
    if priority in ("emergency", "urgent"):
        assert consilium.run(core.get_context(pid), None)["generation"] == "clinical_template"


@pytest.mark.parametrize(("day", "priority"), [(None, "urgent"), (258, "urgent"), (259, "contact_professional")])
def test_regular_contractions_depend_on_term_and_stop_at_delivery(env, day, priority):
    core, _, _ = env
    pid = pregnancy(env, day)
    write(env, pid, "symptom.regular_contractions", {}, "contractions", source="app")
    assert core.get_zone(pid).priority == priority
    core.end_pregnancy(pid)
    assert not core.get_state(pid).alerts and not core.get_state(pid).safety_followups


def test_preterm_contractions_not_downgraded_at_midnight(env):
    core, clock, _ = env
    pid = pregnancy(env, 258)
    write(env, pid, "symptom.regular_contractions", {}, "first", source="app")
    clock.advance(hours=16)
    assert core.get_state(pid).week.label == "37+0"
    assert core.get_zone(pid).priority == "urgent"
    out = write(env, pid, "symptom.regular_contractions", {}, "again", source="app")
    assert [a["rule_id"] for a in out["alerts"]] == ["rf.contractions_before_term"]
    assert len(out["alerts"][0]["evidence"]) == 2


@pytest.mark.parametrize(("first", "value", "second", "expected"), [
    ("symptom.bleeding", {"severity": 1}, "lower_abdominal_pain", "rf.bleeding_with_severe_pain"),
    ("bp", {"sys": 140, "dia": 75}, "epigastric_pain", "rf.bp_epigastric_emergency"),
    ("bp", {"sys": 122, "dia": 90}, "epigastric_pain", "rf.bp_epigastric_emergency"),
    ("bp", {"sys": 140, "dia": 78}, "headache", "rf.bp_neurological_emergency"),
])
def test_stronger_signal_replaces_weaker_instruction_for_same_evidence(env, first, value, second, expected):
    core, clock, _ = env
    pid = pregnancy(env, None)
    core.ingest(pid, [obs(first, value, clock, "first")])
    response = write(env, pid, f"symptom.{second}", {"severity": 3}, "second", source="app")
    assert [a["rule_id"] for a in response["alerts"]] == [expected]
    assert len(response["alerts"][0]["evidence"]) == 2
    assert not response["safety_followups"] and not response["pending_checks"]
    assert core.get_zone(pid).priority == "emergency"
    assert core.get_patient_view(pid)["alerts"][0]["level"] == "emergency"


def test_emergency_comes_first_but_does_not_hide_unrelated_signal(env):
    core, _, _ = env
    pid = pregnancy(env, 230)
    write(env, pid, "symptom.fluid_leak", {}, "leak")
    write(env, pid, "symptom.lower_abdominal_pain", {"severity": 3}, "pain")
    out = write(env, pid, "symptom.bleeding", {"severity": 1}, "bleeding")
    assert [a["rule_id"] for a in out["alerts"]] == [
        "rf.bleeding_with_severe_pain", "rf.severe_abdominal_pain_or_fluid"]
    assert "подтекание" in core.get_patient_view(pid)["alerts"][1]["text"]


def test_latest_mild_report_cannot_reassure_over_an_open_severe_report(env):
    core, clock, _ = env
    pid = pregnancy(env, 56)
    core.ingest(pid, [obs("symptom.nausea", {"severity": 3}, clock, "severe"),
                      obs("symptom.nausea", {"severity": 1}, clock, "mild", hours_ago=0)])
    latest = core.get_state(pid).symptoms[0]
    assert latest.severity == 1 and latest.assessment == "discuss_with_doctor" and latest.note is None


def test_fractional_severity_is_rejected_without_breaking_other_entries(env):
    core, clock, _ = env
    pid = pregnancy(env, 70)
    out = core.ingest(pid, [obs("symptom.headache", {"severity": 1.5}, clock, "bad"),
                            obs("symptom.chest_pain", {}, clock, "valid")])
    assert out["state_status"] == "fresh" and [row["index"] for row in out["rejected"]] == [0]
    assert out["alerts"][0]["level"] == "emergency"


def _resolve(env, pid, incident):
    out = write(env, pid, "careplan.safety_resolution", {"action": "assessed", "incident_id": incident},
                "closure-" + incident)
    assert not out["rejected"]


def test_repeated_reading_does_not_leave_phantom_followup_after_review(env):
    core, clock, _ = env
    pid = pregnancy(env, 135)
    for ref in ("first", "second"):
        write(env, pid, "bp", {"sys": 169, "dia": 109}, ref, unit="mm[Hg]")
        clock.advance(hours=1)
    both = core.get_state(pid).urgent()[0]
    assert len(both.evidence) == 2
    _resolve(env, pid, both.incident_id)
    for hours in (22, 1, 24):
        clock.advance(hours=hours)
        core.db.q("DELETE FROM snapshot WHERE pregnancy_id = ?", (pid,))
        state = core.get_state(pid)
        assert not state.alerts and not state.safety_followups
    assert not any(e["kind"] == "alert.followup" for e in core.outbox(pid))
    write(env, pid, "bp", {"sys": 169, "dia": 109}, "recurrence", unit="mm[Hg]")
    assert core.get_state(pid).urgent()[0].incident_id != both.incident_id


def test_retracted_review_reopens_expired_incident_with_original_identity(env):
    core, clock, _ = env
    pid = pregnancy(env, 80)
    out = write(env, pid, "symptom.chest_pain", {}, "chest")
    incident = out["alerts"][0]["incident_id"]
    _resolve(env, pid, incident)
    clock.advance(days=2)
    assert not core.get_state(pid).safety_followups
    out = write(env, pid, "careplan.safety_resolution", None, "closure-" + incident, status="entered_in_error")
    assert [a["incident_id"] for a in out["safety_followups"]] == [incident]
    assert not out["alerts"]


def test_correcting_an_independent_measurement_retains_the_other_unreviewed_reading(env):
    core, clock, _ = env
    pid = pregnancy(env, 220)
    readings = [obs("bp", {"sys": 169, "dia": 108}, clock, ref) for ref in ("a", "b")]
    out = core.ingest(pid, readings)
    first, _ = out["alerts"][0]["evidence"]
    clock.advance(days=2)
    assert core.get_state(pid).safety_followups
    out = core.ingest(pid, [readings[1] | {"value": {"sys": 123, "dia": 81}}])
    assert [a["evidence"] for a in out["safety_followups"]] == [[first]]


@pytest.mark.parametrize("elapsed", [0, 25])
def test_correction_of_second_reading_does_not_reopen_reviewed_first(env, elapsed):
    core, clock, _ = env
    pid = pregnancy(env, 190)
    first = write(env, pid, "bp", {"sys": 165, "dia": 100}, "first", unit="mm[Hg]")
    _resolve(env, pid, first["alerts"][0]["incident_id"])
    clock.advance(hours=1)
    second = obs("bp", {"sys": 168, "dia": 108}, clock, "second", hours_ago=0, source="doctor")
    assert core.ingest(pid, [second])["alerts"]
    clock.advance(hours=elapsed)
    out = core.ingest(pid, [second | {"value": {"sys": 125, "dia": 76}}])
    assert not out["alerts"] and not out["safety_followups"]


def test_correction_of_high_field_removes_composite_alert(env):
    core, _, _ = env
    pid = pregnancy(env, 212)
    for code, value in (("vital.bp_diastolic", 78), ("vital.bp_systolic", 168)):
        result(env, pid, code, value, unit="mm[Hg]", visit_id="v1")
    assert core.get_zone(pid).priority == "emergency"
    out = result(env, pid, "vital.bp_systolic", 118, unit="mm[Hg]", visit_id="v1")
    assert out["corrected"] == 1 and not out["alerts"] and not out["safety_followups"]


@pytest.mark.parametrize(("concept", "value", "expected"), [
    ("lab.hb", 65, "calc.anaemia_who"),
    ("form.calculate_epds", {"item_scores_10": 1}, "calc.epds"),
])
def test_stale_abnormal_result_imported_without_prior_snapshot_requires_followup(
        env, tmp_path, concept, value, expected):
    _, clock, _ = env
    kb = load_kb(ROOT / "knowledge", allow_draft=False)
    core = Core(f"sqlite:///{tmp_path / 'restricted.db'}", kb, default_components(kb), clock=clock)
    try:
        pid = core.create_pregnancy("late")
        out = core.ingest(pid, [obs(concept, value, clock, "late", hours_ago=168, source="doctor")])
        assert not out["alerts"] and [a["rule_id"] for a in out["safety_followups"]] == [expected]
        assert core.get_zone(pid).priority == "review"
        incident = out["safety_followups"][0]["incident_id"]
        _resolve((core, clock, []), pid, incident)
        clock.advance(days=1)
        assert not core.get_state(pid).safety_followups and not core.get_state(pid).alerts
    finally:
        core.db.close()


def test_newer_normal_measurement_limits_historical_import(env):
    core, clock, _ = env
    pid = pregnancy(env, 245)
    out = core.ingest(pid, [obs("lab.hb", 65, clock, "old", hours_ago=300, source="lab"),
                            obs("lab.hb", 120, clock, "new", hours_ago=180, source="lab")])
    assert not out["alerts"] and not out["safety_followups"]


def test_new_release_of_older_hb_requires_assessment_after_release(env):
    core, clock, _ = env
    pid = pregnancy(env, 200)
    release = (clock() - timedelta(hours=1)).isoformat()
    out = result(env, pid, "lab.hemoglobin", 69, unit="g/L", ago=12, reported_at=release, source="lab")
    assert [a["rule_id"] for a in out["alerts"]] == ["calc.anaemia_who"]
    incident = out["alerts"][0]["incident_id"]
    out = write(env, pid, "careplan.safety_resolution", {"action": "assessed", "incident_id": incident},
                "before-release", ago=2)
    assert out["rejected"] and core.get_zone(pid).priority == "urgent"
    _resolve(env, pid, incident)
    clock.advance(days=8)
    assert not core.get_state(pid).alerts and not core.get_state(pid).safety_followups


def test_epds_protocol_preserves_positive_item_ten_independently_of_period():
    answers = {f"item_scores_{i:02}": value for i, value in enumerate([2] * 5 + [0] * 5, 1)}
    assert clinical.calculate("calculate_epds", answers).category == "below_screening_threshold"
    assert clinical.calculate("calculate_epds", answers, postpartum=True).category == "further_assessment"
    for postpartum in (False, True):
        assert clinical.calculate("calculate_epds", answers | {"item_scores_10": 1}, postpartum=postpartum).urgent
