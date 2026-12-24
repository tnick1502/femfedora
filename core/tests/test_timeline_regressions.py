"""Longitudinal regressions for exact-day pregnancy chronology and evidence allocation."""

from datetime import timedelta

import pytest

from conftest import KB
from pregnancy_core.timeline_spec import ogtt_method_valid
from pregnancy_core.timeline_v11 import build_weekly_timeline
from test_weekly_timeline import SUBJECT, fact, item, items, order, pregnancy, result, state, visit, write

FASTING = {"fasting_confirmed": True, "specimen_type": "venous_plasma"}
GBS = {"vaginal_and_rectal_sampling": True, "method_culture_or_validated_pcr": True}
OGTT = {"load_g": 75, "specimen_type": "venous_plasma", "preparation_valid": True,
        "measurement_timepoints": [0, 60, 120]}
CURVE = {"g0": 4.5, "g60": 7.0, "g120": 5.2}


def test_complete_gestation_by_day_matches_russian_screening_windows(env):
    """Recalculate all 42 weekly slices from the same journal, including every boundary day."""
    pid = pregnancy(env, 0)
    fact(env, pid, "pathway.ogtt_eligible", True)
    journal = env[0]._facts(pid)
    windows = {"kr288.us_t1": (77, 97), "kr288.screen_t1_bio": (77, 97),
               "kr288.us_t2": (126, 146), "kr288.ogtt": (168, 196),
               "kr288.us_t3": (238, 251), "kr288.gbs": (245, 259)}
    for day in range(294):
        timeline = build_weekly_timeline(journal, KB, subject_id=SUBJECT, episode_id=pid,
                                         as_of=env[1]() + timedelta(days=day), tz="Europe/Moscow")
        assert timeline.ga_days == day and timeline.week.week == day // 7
        assert timeline.trimester == (1 if day < 98 else 2 if day < 196 else 3)
        assert ("review_birth_plan_41w" in timeline.required_action_ids) == (day >= 287)
        assert len({p.item_id for p in timeline.positions}) == 89
        ids = [p.occurrence_id for p in timeline.positions if p.occurrence_id]
        assert len(set(ids)) == len(ids)
        actual = {p.item_id: p for p in timeline.positions if p.item_id in windows}
        assert actual.keys() == windows.keys()
        for key, (first, last) in windows.items():
            row = actual[key]
            assert row.applicability == "applicable"
            assert row.timing == ("future" if day < first else "due" if day <= last else "missed_window")
            slices = [w for w in timeline.week.windows if w.occurrence_id == row.occurrence_id]
            clipped = max(day - day % 7, first), min(day - day % 7 + 6, last)
            assert [(s.start_day, s.end_day) for s in slices] == ([clipped] if clipped[0] <= clipped[1] else [])


def test_open_episode_beyond_calendar_requires_review_until_birth(env):
    pid = pregnancy(env, 294)
    assert "review_birth_plan_41w" in state(env, pid).required_action_ids
    write(env, pid, "timeline.delivery", {"delivery_id": "delivery"}, "delivery")
    assert "review_birth_plan_41w" not in state(env, pid).required_action_ids


@pytest.mark.parametrize("code", ["proc.doppler", "proc.us_t3"])
def test_t3_ultrasound_and_uteroplacental_doppler_are_checked_separately(env, code):
    core, clock, _ = env
    pid = pregnancy(env, 237)
    examined = {"uteroplacental_doppler": True}
    action = "review_t3_doppler"
    result(env, pid, "proc.doppler", "completed", "earlier", metadata=examined)
    assert action not in item(env, pid, "kr288.us_t3").required_action_ids
    clock.advance(days=1)
    result(env, pid, "proc.us_t3", "completed")
    row = item(env, pid, "kr288.us_t3")
    assert row.fulfillment == "satisfied" and action in row.required_action_ids
    assert "кровотока" in core.get_patient_view(pid)["week_summary"]
    assert result(env, pid, code, "completed", metadata={"uteroplacental_doppler": "yes"})["rejected"]
    result(env, pid, "proc.doppler", "completed", "candidate", confirmation="candidate", metadata=examined)
    assert action in item(env, pid, "kr288.us_t3").required_action_ids
    result(env, pid, code, "completed", metadata=examined)
    assert action not in item(env, pid, "kr288.us_t3").required_action_ids
    assert "кровотока" not in core.get_patient_view(pid)["week_summary"]
    clock.advance(days=14)
    result(env, pid, code, "completed", metadata=examined)
    assert action in item(env, pid, "kr288.us_t3").required_action_ids
    write(env, pid, "timeline.delivery", {"delivery_id": "closed"}, "delivery")
    assert "кровотока" not in core.get_patient_view(pid)["week_summary"]


def test_unresolved_dating_conflict_defers_birth_plan_review(env):
    pid = pregnancy(env, 289)
    exam_date = (env[1]().date() - timedelta(days=215)).isoformat()
    write(env, pid, "dating.us", {"exam_date": exam_date, "ga_days": 90}, "unverified", source="app")
    assert env[0].get_state(pid).dating.unresolved
    assert "review_birth_plan_41w" not in state(env, pid).required_action_ids


def test_expired_late_ogtt_order_does_not_extend_the_window(env):
    pid = pregnancy(env, 224)
    fact(env, pid, "pathway.ogtt_eligible", True)
    order(env, pid, "kr288.ogtt", "late", 207, 223, ago=20)
    late = next(p for p in items(env, pid, "kr288.ogtt") if p.order_id == "late")
    assert late.timing == "missed_window" and late.required_action_ids == ["review_missed_window"]


@pytest.mark.parametrize("value", ["not_detected", "detected"])
def test_antibodies_before_dating_do_not_break_the_calendar(env, value):
    pid = pregnancy(env, None)
    result(env, pid, "lab.rh_d", "negative")
    result(env, pid, "lab.anti_rh_antibodies", value)
    calendar = state(env, pid)
    assert calendar.scope == "needs_dating" and calendar.week is None
    assert ("review_detected_rh_antibodies" in calendar.required_action_ids) == (value == "detected")
    assert item(env, pid, "kr288.anti_d").timing == "unscheduled"


def test_fetal_result_before_validated_order_cannot_suppress_rh_followup(env):
    pid = pregnancy(env, 132)
    result(env, pid, "lab.rh_d", "negative", ago=70)
    result(env, pid, "lab.anti_rh_antibodies", "not_detected", ago=60)
    fact(env, pid, "indication.fetal_rhd_test", True)
    order(env, pid, "ru.fetal_rhd", "fetal", 105, 135, assay_min_day=105, ago=48)
    for ago, expected in [(40, "applicable"), (10, "not_applicable")]:
        result(env, pid, "lab.fetal_rhd", "negative", ago=ago, order_id="fetal", method="test-method",
               metadata={"assay_validated": True})
        assert item(env, pid, "kr288.anti_rh.2").applicability == expected


def test_preconception_negative_is_not_antenatal_antibody_screen(env):
    pid = pregnancy(env, 132)
    result(env, pid, "lab.rh_d", "negative")
    result(env, pid, "lab.anti_rh_antibodies", "not_detected", ago=135)
    assert item(env, pid, "kr288.anti_rh.2").applicability == "needs_info"


def test_a_declined_procedure_does_not_clear_a_sensitizing_event(env):
    pid = pregnancy(env, 132)
    result(env, pid, "lab.rh_d", "negative")
    write(env, pid, "symptom.bleeding", {"severity": 1}, "event", ago=1)
    observation = next(f["id"] for f in env[0]._facts(pid) if f["concept"] == "symptom.bleeding")
    result(env, pid, "proc.anti_d_given", "declined",
           metadata={"prophylaxis_kind": "sensitizing_event", "sensitizing_event_observation_id": observation})
    assert "review_rh_sensitizing_event" in state(env, pid).required_action_ids


def test_positive_gbs_survives_other_negatives_and_stops_at_delivery(env):
    pid = pregnancy(env, 254)
    result(env, pid, "lab.gbs", "negative", "a", metadata=GBS, ago=5)
    result(env, pid, "lab.gbs", "positive", "b", metadata=GBS, ago=4)
    result(env, pid, "lab.gbs", "negative", "c", metadata=GBS, ago=2)
    row = item(env, pid, "kr288.gbs")
    assert row.fulfillment == "satisfied" and row.evidence_ids == ["b"]
    assert row.required_action_ids == ["review_gbs_for_delivery"]
    write(env, pid, "timeline.delivery", {"delivery_id": "birth"}, "birth")
    assert not item(env, pid, "kr288.gbs").required_action_ids


def test_late_gbs_result_needs_review_but_cannot_complete_the_screen(env):
    pid = pregnancy(env, 265)
    result(env, pid, "lab.gbs", "positive", source="lab", metadata=GBS)
    row = item(env, pid, "kr288.gbs")
    assert row.timing == "missed_window" and row.fulfillment == "not_done"
    assert "review_gbs_for_delivery" in row.required_action_ids


def test_as_of_excludes_unavailable_reports_but_assigns_by_sampling_day(env):
    pid = pregnancy(env, 259)
    core, clock, _ = env
    clock.advance(days=4)
    report = clock() - timedelta(days=1)
    result(env, pid, "lab.gbs", "positive", ago=4, metadata=GBS, reported_at=report.isoformat())
    journal = core._facts(pid)
    record = next(f for f in journal if f["concept"] == "timeline.result")

    def at(cutoff):
        timeline = build_weekly_timeline(journal, KB, subject_id=SUBJECT, episode_id=pid,
                                         as_of=cutoff, tz="Europe/Moscow")
        return next(p for p in timeline.positions if p.item_id == "kr288.gbs")

    assert at(report).fulfillment == "not_done"
    assert at(clock()).fulfillment == "satisfied"
    record["received_at"] = report - timedelta(days=1)
    assert at(report - timedelta(seconds=1)).fulfillment == "not_done"
    assert at(report).fulfillment == "satisfied"


def test_repeat_glucose_requires_a_new_confirmed_sample_after_the_trigger(env):
    pid = pregnancy(env, 130)
    result(env, pid, "lab.glucose_fasting_venous", 7.0, "baseline", unit="mmol/L", ago=3,
           specimen_id="first", metadata=FASTING)
    order(env, pid, "kr288.glucose_repeat", "repeat", 129, 133, ago=2)
    for specimen, metadata, status in [("first", FASTING, "not_done"), ("second", {}, "not_done"),
                                       ("second", FASTING, "satisfied")]:
        result(env, pid, "lab.glucose_fasting_venous", 4.6, "control", unit="mmol/L",
               method="test-method", order_id="repeat", specimen_id=specimen, metadata=metadata)
        row = item(env, pid, "kr288.glucose_repeat")
        assert row.applicability == "applicable" and row.fulfillment == status


def test_initial_abnormal_glucose_cannot_close_its_own_repeat(env):
    pid = pregnancy(env, 130)
    order(env, pid, "kr288.glucose_repeat", "repeat", 129, 133, ago=2)
    result(env, pid, "lab.glucose_fasting_venous", 7.0, "baseline", unit="mmol/L", metadata=FASTING,
           method="test-method", order_id="repeat")
    assert item(env, pid, "kr288.glucose_repeat").fulfillment == "not_done"


def test_late_booking_requires_fasting_sample_before_ogtt_and_diabetes_blocks_it(env):
    pid = pregnancy(env, 180)
    visit(env, pid, "first", booking=True)
    fact(env, pid, "pathway.ogtt_eligible", True)
    test = item(env, pid, "kr288.ogtt")
    assert test.applicability == "needs_info" and "lab.glucose_fasting_venous" in test.unresolved_inputs
    result(env, pid, "lab.glucose_fasting_venous", 4.8, unit="mmol/L", metadata=FASTING)
    assert item(env, pid, "kr288.ogtt").applicability == "applicable"
    write(env, pid, "anamnesis.pregestational_diabetes", True, "pregestational")
    assert item(env, pid, "kr288.ogtt").applicability == "not_applicable"


def test_partial_ogtt_retains_only_actual_points_for_risk():
    row = {"value": {"g0": 5.3}, "metadata": OGTT | {"measurement_timepoints": [0]}, "unit": "mmol/L"}
    assert ogtt_method_valid(row, require_complete=False)
    assert not ogtt_method_valid(row)
    assert not ogtt_method_valid(row | {"value": {"g60": 11.0}}, require_complete=False)
    assert not ogtt_method_valid(row | {"unit": "mg/dL"}, require_complete=False)


def test_signed_routine_order_closes_exact_window_only_for_matching_method(env):
    pid = pregnancy(env, 180)
    fact(env, pid, "pathway.ogtt_eligible", True)
    order(env, pid, "kr288.ogtt", "standard", 175, 186, ago=8)
    for method, expected in [("other", "not_done"), ("test-method", "satisfied")]:
        result(env, pid, "lab.ogtt_75g", CURVE, order_id="standard", unit="mmol/L", method=method, metadata=OGTT)
        assert item(env, pid, "kr288.ogtt").fulfillment == expected


def test_legacy_verified_full_ogtt_and_unverified_result_stay_distinct(env):
    pid = pregnancy(env, 180)
    fact(env, pid, "pathway.ogtt_eligible", True)
    for valid, expected in [(False, "not_done"), (True, "satisfied")]:
        write(env, pid, "lab.ogtt", CURVE, "legacy", source="lab", unit="mmol/L",
              metadata={"venous_plasma": True, "preparation_valid": valid})
        assert item(env, pid, "kr288.ogtt").fulfillment == expected


def test_glucose_before_pregnancy_and_invalid_zero_never_drive_decisions(env):
    pid = pregnancy(env, 175)
    result(env, pid, "lab.glucose_fasting_venous", 7.3, unit="mmol/L", ago=180, metadata=FASTING)
    assert "review_elevated_fasting_glucose" not in state(env, pid).required_action_ids
    assert item(env, pid, "kr288.glucose_repeat").applicability == "needs_info"
    assert result(env, pid, "lab.glucose_fasting_venous", 0, unit="mmol/L", metadata=FASTING)["rejected"]


def test_same_visit_must_not_stitch_different_bp_readings(env):
    pid = pregnancy(env, 172)
    visit(env, pid, "exam", booking=True)
    for code, value, reading in (("vital.bp_systolic", 110, "a"), ("vital.bp_diastolic", 75, "b"),
                                 ("vital.pulse_bpm", 75, "a")):
        result(env, pid, code, value, unit=KB.timeline["fact_catalog"][code]["canonical_unit"],
               visit_id="exam", metadata={"measurement_id": reading})
    assert item(env, pid, "kr288.bp_pulse").fulfillment == "partial"
    result(env, pid, "vital.bp_diastolic", 75, unit="mm[Hg]", visit_id="exam", metadata={"measurement_id": "a"})
    assert item(env, pid, "kr288.bp_pulse").fulfillment == "satisfied"


def test_biochemical_screen_rejects_mixed_samples_and_invalid_mom(env):
    pid = pregnancy(env, 80)
    result(env, pid, "lab.papp_a_mom", 1.0, specimen_id="a")
    result(env, pid, "lab.free_bhcg_mom", 0.9, specimen_id="b")
    assert item(env, pid, "kr288.screen_t1_bio").fulfillment == "partial"
    assert result(env, pid, "lab.free_bhcg_mom", "negative", specimen_id="a")["rejected"]
    result(env, pid, "lab.free_bhcg_mom", 0.9, specimen_id="a")
    assert item(env, pid, "kr288.screen_t1_bio").fulfillment == "satisfied"


def test_specialist_can_have_two_combined_screening_orders_without_calendar_failure(env):
    pid = pregnancy(env, 92, profile=False)
    fact(env, pid, "episode.profile", "specialist_required")
    for key in ["a", "b"]:
        order(env, pid, "ru.t1_combined.completed", key, 77, 97, ago=16)
    assert len(items(env, pid, "ru.t1_combined.completed")) == 2


def test_rubella_after_second_trimester_cannot_backfill_booking_window(env):
    pid = pregnancy(env, 196)
    visit(env, pid, "first", ago=120, booking=True)
    result(env, pid, "lab.rubella_igg", "positive")
    result(env, pid, "lab.rubella_igm", "negative")
    assert item(env, pid, "kr288.rubella").fulfillment == "not_done"
