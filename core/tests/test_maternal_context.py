"""Maternal evidence across partial measurements, dating review and birth."""

from datetime import timedelta

import pytest

from conftest import obs
from test_weekly_timeline import pregnancy, result, write


def test_isolated_pressure_is_traceable_without_overwriting_the_last_pair(env):
    core, clock, _ = env
    pid = pregnancy(env, 180)
    write(env, pid, "bp", {"sys": 145, "dia": 88}, "home", unit="mmHg", source="app")
    clock.advance(days=1)
    result(env, pid, "vital.bp_diastolic", 111, "dia", unit="mm[Hg]")
    result(env, pid, "vital.pulse_bpm", 83, "pulse", unit="/min")
    s = core.get_state(pid)
    partial = s.last_partial_bp
    assert partial.value == {"dia": 111} and partial.ga == "25+6" and partial.source == "doctor"
    assert partial.observed_at == (clock() - timedelta(minutes=1)).isoformat()
    assert s.urgent()[0].evidence == [partial.obs_id]
    assert s.value("bp") == {"sys": 145, "dia": 88}
    assert [point["obs_id"] for point in s.series["bp"]] == [s.latest["bp"].obs_id]
    clock.advance(days=1)
    s = core.get_state(pid)
    assert s.last_partial_bp == partial and not s.urgent()
    assert any(partial.obs_id in a.evidence for a in s.safety_followups)


def test_matching_second_field_replaces_partial_and_retraction_restores_it(env):
    core, _, _ = env
    pid = pregnancy(env, 160)
    result(env, pid, "vital.bp_systolic", 119, "sys", unit="mm[Hg]")
    first = core.get_state(pid)
    assert first.value("bp") is None and first.last_partial_bp.value == {"sys": 119}
    result(env, pid, "vital.bp_diastolic", 82, "dia", unit="mm[Hg]")
    assert core.get_state(pid).last_partial_bp is None
    assert core.get_state(pid).value("bp") == {"sys": 119, "dia": 82}
    write(env, pid, "timeline.result", None, "dia", status="entered_in_error")
    assert core.get_state(pid).last_partial_bp == first.last_partial_bp


def test_postnatal_data_starts_after_delivery_in_local_time_and_excludes_late_reports(env):
    core, clock, _ = env
    pid = pregnancy(env, 274)
    write(env, pid, "bp", {"sys": 115, "dia": 70}, "antenatal", unit="mmHg")
    clock.advance(hours=15, minutes=15)
    write(env, pid, "timeline.delivery", {"delivery_id": "d"}, "d")
    assert core.get_state(pid).ended_on == "2026-11-04"  # 21:14 UTC, следующий день в Москве
    assert not core.get_state(pid).has_postnatal_observations
    clock.advance(hours=2)
    result(env, pid, "lab.hemoglobin", 120, ago=1, reported_at=clock().isoformat(), unit="g/L")
    result(env, pid, "lab.hemoglobin", 110, "candidate", confirmation="candidate", unit="g/L")
    write(env, pid, "symptom.reduced_fetal_movements", {"after_established": True}, "fetal")
    write(env, pid, "form.calculate_epds", {"item_scores_10": None}, "blank")
    write(env, pid, "anamnesis.previous_live_births", 1, "history")
    assert not core.get_state(pid).has_postnatal_observations
    write(env, pid, "symptom.fever", {"temperature_c": 38.2}, "fever")
    assert core.get_state(pid).has_postnatal_observations
    write(env, pid, "symptom.fever", None, "fever", status="entered_in_error")
    assert not core.get_state(pid).has_postnatal_observations


@pytest.mark.parametrize(("concept", "value"), [
    ("form.calculate_epds", {"item_scores_10": 0}),
    ("bp", {"sys": 125, "dia": 79}),
    ("lab.hb", 112),
    ("wellbeing.checkin", {"mood": 4}),
])
def test_current_maternal_observation_after_birth_counts_even_when_reassuring(env, concept, value):
    core, clock, _ = env
    pid = pregnancy(env, 273)
    write(env, pid, "timeline.delivery", {"delivery_id": "d"}, "d")
    clock.advance(hours=1)
    assert core.ingest(pid, [obs(concept, value, clock, "postnatal", hours_ago=0)])["accepted"] == 1
    s = core.get_state(pid)
    assert s.has_postnatal_observations and s.week is None and s.latest[concept].ga is None


def test_measurement_identifier_cannot_join_antenatal_and_postnatal_pressures(env):
    core, clock, _ = env
    pid = pregnancy(env, 273)
    meta = {"measurement_id": "same"}
    result(env, pid, "vital.bp_systolic", 120, unit="mm[Hg]", metadata=meta)
    clock.advance(hours=1)
    write(env, pid, "timeline.delivery", {"delivery_id": "d"}, "d")
    clock.advance(hours=1)
    result(env, pid, "vital.bp_diastolic", 110, unit="mm[Hg]", metadata=meta)
    s = core.get_state(pid)
    assert s.value("bp") is None and s.last_partial_bp.value == {"dia": 110}
    assert s.has_postnatal_observations and s.last_partial_bp.ga is None and s.urgent()[0].level == "emergency"


@pytest.mark.parametrize("kind", ["administrative", "pregnancy_loss"])
def test_closure_alone_cannot_confirm_postpartum_period(env, kind):
    core, clock, _ = env
    pid = pregnancy(env, 74)
    if kind == "administrative":
        core.end_pregnancy(pid)
    else:
        write(env, pid, "timeline.delivery", {"delivery_id": "loss", "kind": kind}, "loss")
    clock.advance(days=1)
    write(env, pid, "symptom.bleeding", {"severity": 3}, "bleeding")
    s = core.get_state(pid)
    assert s.antenatal_closed and s.ended_on == "2026-11-03" and not s.has_postnatal_observations
    assert s.urgent()[0].rule_id == "rf.heavy_bleeding"


@pytest.mark.parametrize(("day", "report"), [(189, {}), (189, {"after_established": True}),
                                             (None, {"after_established": True})])
def test_established_or_dated_movement_alert_has_no_contradictory_input_gap(env, day, report):
    core, _, _ = env
    pid = pregnancy(env, day)
    write(env, pid, "symptom.reduced_fetal_movements", report, "movements", source="app")
    assert [a.rule_id for a in core.get_state(pid).urgent()] == ["rf.reduced_fetal_movements"]
    assert not any(r.ref == "rf.fetal_movements_context" for r in core.get_zone(pid).reasons)


def test_established_edd_closes_current_conflict_but_keeps_dating_audit(env):
    core, clock, _ = env
    pid = pregnancy(env, 81)
    today = clock().date()
    write(env, pid, "dating.us", {"exam_date": today.isoformat(), "ga_days": 65}, "scan", source="app")
    assert core.get_state(pid).conflicts[0].rule_id == "dq.dating_conflict"
    write(env, pid, "dating.established", {"established_on": today.isoformat(),
                                         "edd": (today + timedelta(days=199)).isoformat()}, "accepted")
    s = core.get_state(pid)
    assert s.week.label == "11+4" and not s.conflicts and not s.dating.unresolved
    assert s.dating.conflicts[0]["method"] == "us" and s.dating.conflicts[0]["diff_days"] == 16
    write(env, pid, "dating.established", None, "accepted", status="entered_in_error")
    assert core.get_state(pid).week is None and core.get_state(pid).conflicts[0].rule_id == "dq.dating_conflict"
