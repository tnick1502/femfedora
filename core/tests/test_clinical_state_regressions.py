"""Integration boundaries between journal, safety, calendar, calculators and the two public views."""

import json
from datetime import timedelta
from itertools import combinations

import pytest

from conftest import ANAMNESIS_NONE, KB, new_pregnancy, obs
from pregnancy_core import clinical, consilium, default_components
from pregnancy_core.api import _from_env
from pregnancy_core.calendar_view import displayed_positions
from pregnancy_core.risk import HISTORY_REVIEW
from pregnancy_core.state import Ctx, build_state
from test_weekly_timeline import SUBJECT, fact, item, order, pregnancy, result, visit, write

OGTT = {"load_g": 75, "specimen_type": "venous_plasma", "preparation_valid": True,
        "measurement_timepoints": [0, 60, 120]}
NORMAL = {"g0": 4.5, "g60": 7.0, "g120": 5.2}


def test_missing_age_or_bmi_can_only_give_positive_or_incomplete_pe_findings():
    """Compare partial decisions to the audited NICE form with both unknown factors below threshold."""
    comp = next(c for c in default_components(KB) if c.id == "calc.preeclampsia_history")
    moderate = ["anamnesis.nulliparous", "anamnesis.family_history_pe",
                "anamnesis.pregnancy_interval_over_10y", "pregnancy.plurality",
                "derived.age_at_assessment", "derived.bmi_at_booking"]
    positives = {**dict.fromkeys(moderate + list(HISTORY_REVIEW), True),
                 "pregnancy.plurality": 2, "derived.age_at_assessment": 40, "derived.bmi_at_booking": 35}
    for selected in [(), *((k,) for k in positives), *combinations(moderate, 2)]:
        data = ANAMNESIS_NONE | {"pregnancy.plurality": 1} | {k: positives[k] for k in selected}
        derived = {k: v for k, v in data.items() if k.startswith("derived.")}
        if len(derived) == 2:
            continue
        ctx = Ctx([], {"latest": {k: {"value": v} for k, v in data.items()}, "derived": derived}, None, "UTC")
        partial = comp.compute({}, ctx)
        answers, _, _ = comp.build_answers(ctx)
        reference = clinical.calculate(comp.form_id, answers | {
            "age_years": answers["age_years"] or 39, "bmi_at_booking": answers["bmi_at_booking"] or 34.99})
        assert (partial["category"] == "screening_criteria_met") == (reference.category == "screening_criteria_met"), selected
        assert partial["status"] in ("OK", "INSUFFICIENT_DATA") and partial["missing"]
        if partial["category"] is None:
            assert partial["status"] == "INSUFFICIENT_DATA"


def test_pe_uses_booking_measurements_and_age_now_not_edd_or_current_weight(env):
    core, clock, _ = env
    pid = pregnancy(env, 84)
    write(env, pid, "person.birth_date", "1986-12-01", "birth")
    write(env, pid, "pregnancy.weight_pre_kg", 112, "pre", unit="kg")
    write(env, pid, "anamnesis.nulliparous", True, "nulliparous")
    visit(env, pid, "booking", booking=True)
    result(env, pid, "person.height_cm", 160, unit="cm", visit_id="booking")
    result(env, pid, "anthro.weight_kg", 89.59, unit="kg", visit_id="booking")
    clock.advance(days=5)
    write(env, pid, "weight", 95, "weight", unit="kg")
    s = core.get_state(pid)
    assert s.value("derived.age_at_assessment") == 39 and s.value("derived.age_at_edd") == 40
    assert s.value("derived.bmi_at_booking") < 35 < s.value("derived.bmi_pre")
    assert s.risk("calc.preeclampsia_history").status == "INSUFFICIENT_DATA"
    clock.advance(days=24)
    assert core.get_state(pid).risk("calc.preeclampsia_history").category == "screening_criteria_met"


def test_no_booking_bmi_from_preconception_visit(env):
    pid = pregnancy(env, 80)
    visit(env, pid, "other", booking=True, ago=100)
    for code, value, unit in (("person.height_cm", 170, "cm"), ("anthro.weight_kg", 113, "kg")):
        result(env, pid, code, value, unit=unit, visit_id="other", ago=100)
    write(env, pid, "anamnesis.nulliparous", True, "nulliparous")
    s = env[0].get_state(pid)
    assert s.value("derived.bmi_at_booking") is None
    assert s.risk("calc.preeclampsia_history").status == "INSUFFICIENT_DATA"


@pytest.mark.parametrize("later", [4.5, 5.4])
def test_distinct_ogtt_cannot_erase_higher_prior_threshold_but_correction_can(env, later):
    core, _, _ = env
    pid = pregnancy(env, 180)
    fact(env, pid, "pathway.ogtt_eligible", True)
    def sample(ref, glucose, ago):
        result(env, pid, "lab.ogtt_75g", NORMAL | {"g0": glucose}, ref, ago=ago, unit="mmol/L", metadata=OGTT)
    sample("first", 7.3, 4)
    sample("second", later, 0)
    s = core.get_state(pid)
    assert s.value("lab.ogtt")["g0"] == later
    card = s.risk("calc.ogtt_who")
    assert card.status == "MANUAL_REVIEW" and card.details["prior_category"] == "diabetes_in_pregnancy_criteria"
    assert "ПГТТ" in core.get_patient_view(pid)["week_summary"]
    assert item(env, pid, "kr288.ogtt").fulfillment == "satisfied"
    sample("first", 4.6, 4)
    assert core.get_state(pid).risk("calc.ogtt_who").status == "OK"


def test_partial_elevated_ogtt_reaches_risk_without_credit_for_full_screen(env):
    pid = pregnancy(env, 176)
    fact(env, pid, "pathway.ogtt_eligible", True)
    result(env, pid, "lab.ogtt_75g", {"g60": 10.0}, unit="mmol/L",
           metadata=OGTT | {"measurement_timepoints": [60]})
    assert env[0].get_state(pid).risk("calc.ogtt_who").category == "gdm_criteria"
    assert item(env, pid, "kr288.ogtt").fulfillment == "not_done"


def test_off_schedule_ogtt_is_interpreted_and_late_order_resolves_patient_reminder(env):
    core = env[0]
    pid = pregnancy(env, 209)
    fact(env, pid, "pathway.ogtt_eligible", True)
    result(env, pid, "lab.ogtt_75g", NORMAL, "off", ago=4, unit="mmol/L", metadata=OGTT)
    assert core.get_state(pid).risk("calc.ogtt_who").status == "MANUAL_REVIEW"
    order(env, pid, "kr288.ogtt", "late", 207, 220, ago=3)
    result(env, pid, "lab.ogtt_75g", NORMAL, "scheduled", unit="mmol/L", order_id="late",
           method="test-method", metadata=OGTT)
    assert core.get_state(pid).risk("calc.ogtt_who").category == "thresholds_not_met"
    tests = [r for r in core.get_patient_view(pid)["calendar"]["positions"] if r["check_id"] == "kr288.ogtt"]
    assert [r["status"] for r in tests] == ["present"]


def test_conflicting_dates_cannot_supply_a_trimester_or_negative_screen(env):
    core, clock, _ = env
    pid = pregnancy(env, 174)
    day = (clock().date() - timedelta(days=95)).isoformat()
    write(env, pid, "dating.us", {"exam_date": day, "ga_days": 60}, "us", source="app")
    write(env, pid, "lab.hb", 107, "hb", source="lab", metadata={"altitude_adjusted": True}, unit="g/L")
    write(env, pid, "lab.ogtt", NORMAL, "ogtt", source="lab", unit="mmol/L",
          metadata={"venous_plasma": True, "preparation_valid": True})
    s = core.get_state(pid)
    assert s.week is None and s.dating.confidence == "low"
    assert s.latest["lab.hb"].ga is None
    assert s.risk("calc.anaemia_who").status == s.risk("calc.ogtt_who").status == "INSUFFICIENT_DATA"
    assert s.risk("calc.anaemia_who").missing == ["ga.trimester"]
    assert s.risk("calc.ogtt_who").missing == ["ga.days"]
    assert {t.id for t in s.todo}.isdisjoint({"dating", "review.hb_metadata"})
    assert not core.get_patient_view(pid)["calendar"]["positions"]


def test_conflicting_early_studies_need_clinician_and_no_post_delivery_weeks(env):
    core, clock, _ = env
    pid = pregnancy(env, 84)
    day = clock().date()
    for ref, ga in (("scan1", 83), ("scan2", 65)):
        write(env, pid, "dating.us", {"exam_date": day.isoformat(), "ga_days": ga}, ref)
    assert core.get_state(pid).timeline_v1_1.scope == "dating_review"
    write(env, pid, "dating.established", {"established_on": day.isoformat(),
          "edd": (day + timedelta(days=197)).isoformat()}, "accepted")
    assert core.get_state(pid).week.ga_days == 83
    write(env, pid, "timeline.delivery", {"kind": "pregnancy_loss", "delivery_id": "loss"}, "loss")
    clock.advance(days=10)
    write(env, pid, "weight", 65, "after", unit="kg")
    s = core.get_state(pid)
    assert s.week is None and not s.timeline and s.timeline_v1_1.ga_days == 83 and s.latest["weight"].ga is None
    assert core.evaluate(pid, "calc.weight_gain").status == "NOT_APPLICABLE"


def test_cutoff_delayed_hb_release_and_resolution_use_three_distinct_times(env):
    core, clock, _ = env
    pid = pregnancy(env, 201)
    issued = clock() - timedelta(days=1)
    result(env, pid, "lab.hemoglobin", 68, source="lab", unit="g/L", ago=10,
           reported_at=issued.isoformat(), metadata={"altitude_adjusted": True})
    s = core.get_state(pid)
    assert s.latest["lab.hb"].ga == "27+2" and s.urgent()[0].rule_id == "calc.anaemia_who"
    cutoff = clock() - timedelta(seconds=1)
    historical = build_state(core._facts(pid), KB, core.components, today=cutoff.date(), tz="Europe/Moscow",
                             as_of=cutoff, subject_id=SUBJECT, meta={"pregnancy_id": pid})
    assert "lab.hb" not in historical.latest and not historical.alerts
    resolution = {"incident_id": s.urgent()[0].incident_id, "action": "assessed"}
    assert write(env, pid, "careplan.safety_resolution", resolution, "too-early", ago=2)["rejected"]
    other = pregnancy(env, 180)
    assert write(env, other, "careplan.safety_resolution", resolution, "other")["rejected"]
    assert not write(env, pid, "careplan.safety_resolution", resolution, "approved")["rejected"]
    assert not core.get_state(pid).urgent()


def test_expired_perception_and_old_reports_cannot_hide_unknown_movement_context(env):
    pid = pregnancy(env, None)
    write(env, pid, "timeline.fact", {"code": "fact.movement_perception_established", "value": True,
          "valid_until": (env[1]().date() - timedelta(days=2)).isoformat()}, "perception", ago=5)
    write(env, pid, "symptom.reduced_fetal_movements", {"after_established": True}, "old", ago=3)
    out = write(env, pid, "symptom.reduced_fetal_movements", {}, "current")
    assert [a["rule_id"] for a in out["alerts"]] == ["rf.fetal_movements_context"]


def test_exact_dates_in_patient_preview_and_safe_week_summary(env):
    core, clock, _ = env
    pid = pregnancy(env, 167)
    fact(env, pid, "pathway.ogtt_eligible", True)
    patient = core.get_patient_view(pid)
    upcoming = patient["upcoming"]
    assert [e["start_date"] for e in upcoming] == sorted(e["start_date"] for e in upcoming)
    ogtt = next(e for e in upcoming if e["check_id"] == "kr288.ogtt")
    assert ogtt["start_date"] == (clock().date() + timedelta(days=1)).isoformat()
    assert ogtt["days_until_start"] == 1 and ogtt["days_until_end"] == 29
    assert ogtt["start_date"] in patient["week_summary"] and "НИПТ" not in patient["week_summary"]
    assert consilium.run(core.get_context(pid), None)["outputs"]["summarizer"] == patient["week_summary"]
    clock.advance(days=29)
    ogtt = next(e for e in core.get_patient_view(pid)["calendar"]["positions"] if e["check_id"] == "kr288.ogtt")
    assert ogtt["days_until_end"] == 0 and ogtt["status"] == "missing"
    clock.advance(days=1)
    assert item(env, pid, "kr288.ogtt").timing == "missed_window"
    write(env, pid, "symptom.chest_pain", {}, "pain")
    urgent = core.get_patient_view(pid)
    assert urgent["week_summary"] == urgent["alerts"][0]["text"] and not urgent["week_texts"]


def test_malformed_provider_output_and_bad_inputs_cannot_disable_safety(env):
    core, clock, _ = env
    pid = new_pregnancy(core, clock)
    comp = next(c for c in core.components if c.id == "calc.weight_gain")
    comp.compute = lambda *args: {"status": "OK", "mode": "SHADOW", "value": float("nan")}
    out = core.ingest(pid, [
        obs("dating.lmp", {"date": "2027-01-02"}, clock, "future"),
        obs("lab.hb", 10 ** 500, clock, "large", unit="g/dL"),
        obs("pregnancy.plurality", 1.5, clock, "fraction"),
        obs("lab.hb", 120, clock, "  "), obs("bp", {"sys": 163, "dia": 101}, clock, "emergency"),
    ])
    assert [r["index"] for r in out["rejected"]] == [0, 1, 2, 3]
    assert out["state_status"] == "fresh" and out["alerts"][0]["level"] == "emergency"
    assert core.get_state(pid).risk(comp.id).status == "COMPONENT_ERROR"
    assert "ml.preterm_woman" not in str(core.outbox(pid))


@pytest.mark.parametrize("keys", ["null", "{}", "[]", '{" ":["*"]}'])
def test_non_dev_configuration_cannot_start_without_effective_keys(monkeypatch, keys):
    monkeypatch.setenv("FEMCORE_DB", "sqlite:///:memory:")
    monkeypatch.setenv("FEMCORE_API_KEYS", keys)
    monkeypatch.delenv("FEMCORE_ALLOW_DRAFT", raising=False)
    with pytest.raises(RuntimeError, match="FEMCORE_API_KEYS"):
        _from_env()


def test_outbox_reschedules_and_removes_visible_occurrences(env):
    core, clock, _ = env
    pid = pregnancy(env, 115)
    def calendar():
        return {p["id"]: p for p in displayed_positions(core.get_state(pid), core.kb)}
    early = calendar()
    day = clock().date()
    shift = write(env, pid, "dating.established", {"established_on": day.isoformat(),
                  "edd": (day + timedelta(days=166)).isoformat()}, "accepted")
    current = calendar()
    key = next(k for k in current if current[k]["check_id"] == "kr288.us_t2")
    assert early[key]["status"] == current[key]["status"] == "planned"
    change = next(e for e in shift["changes"] if e.get("item_id") == key)
    assert change["kind"] == "timeline.status" and change["preview"]
    assert early[key]["start_date"] != change["start_date"] == current[key]["start_date"]
    assert current[key] in core.get_patient_view(pid)["upcoming"]
    ended = write(env, pid, "timeline.delivery", {"kind": "delivery", "delivery_id": "end"}, "end")
    assert not calendar()
    assert {e["item_id"] for e in ended["changes"] if e["kind"] == "timeline.removed"} == set(current)
    assert not core.tick()


def test_same_measurement_id_on_different_dates_cannot_join_bp(env):
    pid = pregnancy(env, 175)
    result(env, pid, "vital.bp_systolic", 170, ago=3, unit="mm[Hg]", metadata={"measurement_id": "one"})
    result(env, pid, "vital.bp_diastolic", 72, unit="mm[Hg]", metadata={"measurement_id": "one"})
    state = env[0].get_state(pid)
    assert state.value("bp") is None and not state.urgent()


def test_app_cannot_cancel_confirmed_specialist_history_or_restore_routine_ogtt(env):
    core, clock, _ = env
    pid = pregnancy(env, 178)
    fact(env, pid, "pathway.ogtt_eligible", True)
    history = "anamnesis.pregestational_diabetes"
    write(env, pid, history, True, "history", ago=1)
    write(env, pid, history, False, "diary", source="app")
    assert item(env, pid, "kr288.ogtt").applicability == "not_applicable"
    assert core.get_state(pid).risk("calc.preeclampsia_history").category == "screening_criteria_met"
    clock.advance(minutes=10)
    write(env, pid, history, False, "reassessment")
    assert item(env, pid, "kr288.ogtt").applicability == "applicable"
    write(env, pid, "pregnancy.plurality", 2, "scan", ago=1)
    write(env, pid, "pregnancy.plurality", 1, "diary-count", source="app")
    s = core.get_state(pid)
    assert s.value("pregnancy.plurality") == 2 and "review_specialist_profile" in s.timeline_v1_1.required_action_ids


@pytest.mark.parametrize("point,threshold,category", [
    ("g0", 92, "gdm_criteria"), ("g60", 180, "gdm_criteria"), ("g120", 153, "gdm_criteria"),
    ("g0", 126, "diabetes_in_pregnancy_criteria"), ("g120", 200, "diabetes_in_pregnancy_criteria")])
def test_ogtt_mg_dl_at_and_below_who_boundaries_including_legacy_storage(env, point, threshold, category):
    core, clock, _ = env
    pid = pregnancy(env, 170)
    sample = {"g0": 82, "g60": 142, "g120": 108}
    def submit(value):
        return write(env, pid, "lab.ogtt", sample | {point: value}, "curve", source="lab", unit="mg/dL",
                     metadata={"venous_plasma": True, "preparation_valid": True})
    assert submit(threshold - 1)["accepted"] == 1
    below = "gdm_criteria" if category == "diabetes_in_pregnancy_criteria" else "thresholds_not_met"
    assert core.get_state(pid).risk("calc.ogtt_who").category == below
    assert submit(threshold)["corrected"] == 1
    assert core.get_state(pid).risk("calc.ogtt_who").category == category
    original = sample | {point: threshold}
    old = {k: round(v * 0.0555, 4) for k, v in original.items()}
    core.db.q("UPDATE observation SET value = ? WHERE pregnancy_id = ? AND source_ref = 'curve'",
              (json.dumps(old), pid))
    assert submit(threshold)["duplicates"] == 1
    clock.advance(days=1)
    assert core.get_state(pid).risk("calc.ogtt_who").category == category
    row, = core.db.q("SELECT value, raw FROM observation WHERE pregnancy_id = ? AND source_ref = 'curve'", (pid,))
    assert json.loads(row["raw"])["value"] == original and json.loads(row["value"]) == old
