"""Integration regressions for the source-backed weekly calendar and its journal."""

from collections import Counter
from datetime import timedelta

from fastapi.testclient import TestClient
import pytest

from conftest import KB
from pregnancy_core.api import create_app

SUBJECT = "weekly:test"


def pregnancy(env, day, *, profile=True):
    core, clock, _ = env
    pid = core.create_pregnancy(SUBJECT)
    if day is not None:
        lmp = (clock().date() - timedelta(days=day)).isoformat()
        write(env, pid, "dating.lmp", {"date": lmp}, "dating", source="doctor")
    if profile:
        fact(env, pid, "episode.profile", "normal_singleton")
    return pid


def write(env, pid, concept, value, ref, *, ago=0, source="doctor", **extra):
    core, clock, _ = env
    observed_at = (clock() - timedelta(days=ago, minutes=1)).isoformat()
    raw = {"concept": concept, "value": value, "observed_at": observed_at,
           "source": source, "source_ref": str(ref), **extra}
    if concept.startswith("timeline.") and raw.get("status") != "entered_in_error":
        raw["value"] = {"subject_id": SUBJECT, "episode_id": pid, **value}
    response = core.ingest(pid, [raw])
    assert response["state_status"] == "fresh"
    return response


def fact(env, pid, code, value, **kw):
    assert not write(env, pid, "timeline.fact", {"code": code, "value": value}, code, **kw)["rejected"]


def result(env, pid, code, value, ref=None, *, ago=0, source="doctor", **extra):
    ref = ref or code
    return write(env, pid, "timeline.result", {"code": code, "result_id": ref, "value": value,
                 "performed": True, "confirmation": "confirmed", "quality": "valid", **extra},
                 ref, ago=ago, source=source)


def state(env, pid):
    return env[0].get_state(pid).timeline_v1_1


def items(env, pid, item_id):
    return [p for p in state(env, pid).positions if p.item_id == item_id]


def item(env, pid, item_id):
    result = items(env, pid, item_id)
    assert len(result) == 1
    return result[0]


def visit(env, pid, key, *, ago=0, booking=False):
    assert not write(env, pid, "timeline.visit", {"visit_id": key, "booking": booking}, key, ago=ago)["rejected"]


def order(env, pid, item_id, key, start, end, *, method="test-method", ago=0, **schedule):
    return write(env, pid, "timeline.order", {"item_id": item_id, "order_id": key, "issuer_id": "doctor-1",
                 "signature_verified": True, "indication": "synthetic indication", "expected_method": method,
                 "dating_revision": state(env, pid).dating_revision,
                 "schedule": {"start_day": start, "end_day": end, **schedule}}, key, ago=ago)


def test_all_items_from_yaml_in_normal_state_and_exact_week_intersection(env):
    pid = pregnancy(env, 196)
    fact(env, pid, "pathway.ogtt_eligible", True)
    calendar = state(env, pid)
    assert calendar.preview is True and not calendar.clinical_activation_approved
    assert {p.item_id for p in calendar.positions} == {i["id"] for i in KB.timeline["items"]}
    assert len({p.item_id for p in calendar.positions}) == 89
    assert {p.schedule_kind for p in calendar.positions} == {i["schedule"]["kind"] for i in KB.timeline["items"]}
    assert (calendar.week.week, calendar.week.start_day, calendar.week.end_day) == (28, 196, 202)
    row = item(env, pid, "kr288.ogtt")
    assert row.timing == "due"
    window = next(w for w in calendar.week.windows if w.occurrence_id == row.occurrence_id)
    assert (window.start_day, window.end_day) == (196, 196)
    before = len(env[0].outbox(pid, preview=True))
    env[1].advance(days=1)
    assert env[0].tick() == 1
    after = item(env, pid, "kr288.ogtt")
    assert after.timing == "missed_window"
    assert after.timing_reason == "missed_window_review"
    assert after.occurrence_id == row.occurrence_id
    assert state(env, pid).week.week == 28
    assert len(env[0].outbox(pid, preview=True)) == before + 1
    assert env[0].tick() == 0


@pytest.mark.parametrize("ga,expected", [(76, "not_done"), (77, "satisfied"), (97, "satisfied"), (98, "not_done")])
def test_first_screen_exact_result_boundaries_through_ingest(env, ga, expected):
    pid = pregnancy(env, ga)
    result(env, pid, "proc.us_screening_t1", "completed", study_id="us-1")
    code = "us.uterine_artery_pi"
    result(env, pid, code, 1.1, unit=KB.timeline["fact_catalog"][code]["canonical_unit"], study_id="us-1")
    assert item(env, pid, "kr288.us_t1").fulfillment == expected


def test_screening_components_reuse_only_in_the_explicit_parent(env):
    pid = pregnancy(env, 90)
    result(env, pid, "proc.us_screening_t1", "completed", study_id="us-a", ago=1)
    result(env, pid, "us.uterine_artery_pi", 1, unit=KB.timeline["fact_catalog"]["us.uterine_artery_pi"]["canonical_unit"],
           study_id="us-other", ago=1)
    for code in ("lab.papp_a_mom", "lab.free_bhcg_mom"):
        result(env, pid, code, 1, unit=KB.timeline["fact_catalog"][code].get("canonical_unit"), ago=1)
    result(env, pid, "screen.t1.risk_report", "reported")
    assert item(env, pid, "kr288.us_t1").fulfillment == "partial"
    assert item(env, pid, "ru.t1_combined.completed").fulfillment == "partial"
    result(env, pid, "us.uterine_artery_pi", 1, unit=KB.timeline["fact_catalog"]["us.uterine_artery_pi"]["canonical_unit"],
           study_id="us-a", ago=1)
    assert item(env, pid, "ru.t1_combined.completed").fulfillment == "partial"
    result(env, pid, "screen.t1.risk_report", "reported", metadata={"component_result_ids": [
        "proc.us_screening_t1", "us.uterine_artery_pi", "lab.papp_a_mom", "lab.free_bhcg_mom"]})
    parent = item(env, pid, "ru.t1_combined.completed")
    assert parent.fulfillment == "satisfied"
    assert set(parent.evidence_ids) == {"proc.us_screening_t1", "lab.papp_a_mom", "lab.free_bhcg_mom", "screen.t1.risk_report"}


def test_two_visits_same_day_need_separately_linked_results(env):
    pid = pregnancy(env, 163)
    assert item(env, pid, "kr288.bp_pulse").occurrence_id is None
    visit(env, pid, "one", booking=True)
    visit(env, pid, "two")
    for code, value, unit in (("vital.bp_systolic", 110, "mm[Hg]"), ("vital.bp_diastolic", 75, "mm[Hg]"),
                              ("vital.pulse_bpm", 75, "/min")):
        result(env, pid, code, value, unit=unit, visit_id="one")
    rows = {r.visit_id: r for r in items(env, pid, "kr288.bp_pulse")}
    assert rows["one"].fulfillment == "satisfied"
    assert rows["two"].fulfillment == "not_done"
    assert item(env, pid, "kr288.hiv.1").deadline_is_clinical is False


def test_repeats_and_late_results_consume_each_result_once(env):
    pid = pregnancy(env, 252)
    result(env, pid, "proc.ctg", "completed", "ctg-34", ago=14)
    assert [r.start_day for r in items(env, pid, "kr288.ctg")] == [224, 238, 252, 266, 280]
    assert [r.fulfillment for r in items(env, pid, "kr288.ctg")] == [
        "not_done", "satisfied", "not_done", "not_done", "not_done"]
    visit(env, pid, "booking", booking=True, ago=30)
    result(env, pid, "lab.hiv_ag_ab", "negative", ago=3)
    assert item(env, pid, "kr288.hiv.1").fulfillment == "not_done"
    assert item(env, pid, "kr288.hiv.3").fulfillment == "satisfied"
    result(env, pid, "lab.urine_culture", "negative", ago=3)
    assert item(env, pid, "kr288.urine_culture").fulfillment == "performed_late"
    counts = Counter(e for p in state(env, pid).positions for e in p.evidence_ids)
    assert max(counts.values()) == 1


def test_baseline_panels_require_all_components_and_one_specimen(env):
    pid = pregnancy(env, 85)
    visit(env, pid, "booking", booking=True, ago=5)
    result(env, pid, "lab.rh_d", "negative")
    assert item(env, pid, "kr288.abo_rh").fulfillment == "partial"
    result(env, pid, "lab.abo_group", "A")
    assert item(env, pid, "kr288.abo_rh").fulfillment == "satisfied"
    result(env, pid, "lab.hemoglobin", 120, unit="g/L", source="lab")
    assert item(env, pid, "kr288.cbc.1").fulfillment == "not_done"
    panel = next(i["evidence"]["unit_requirements"] for i in KB.timeline["items"] if i["id"] == "kr288.biochem")
    for code, unit in panel.items():
        result(env, pid, code, 4, unit=unit, specimen_id="first" if code != "lab.alt" else "second", source="lab")
    assert item(env, pid, "kr288.biochem").fulfillment == "partial"
    result(env, pid, "lab.alt", 4, unit=panel["lab.alt"], specimen_id="first", source="lab")
    assert item(env, pid, "kr288.biochem").fulfillment == "satisfied"


def test_true_indication_requires_explicit_cadence_order_and_method(env):
    pid = pregnancy(env, 130)
    fact(env, pid, "indication.earlier_ptb_or_late_miscarriage", True)
    assert item(env, pid, "ru.cervical_length.serial").timing == "unscheduled"
    assert order(env, pid, "ru.cervical_length.serial", "plan", 112, 168, interval_days=5)["rejected"]
    assert not order(env, pid, "ru.cervical_length.serial", "plan", 112, 168, ago=20, interval_days=14)["rejected"]
    result(env, pid, "us.cervical_length_mm", 35, unit="mm", order_id="plan", method="wrong")
    assert all(r.fulfillment == "not_done" for r in items(env, pid, "ru.cervical_length.serial"))
    result(env, pid, "us.cervical_length_mm", 35, unit="mm", order_id="plan", method="test-method")
    rows = items(env, pid, "ru.cervical_length.serial")
    assert [r.start_day for r in rows] == [112, 126, 140, 154, 168]
    assert rows[1].fulfillment == "satisfied"
    lmp = (env[1]().date() - timedelta(days=134)).isoformat()
    write(env, pid, "dating.lmp", {"date": lmp}, "dating", source="doctor")
    stale = item(env, pid, "ru.cervical_length.serial")
    assert stale.occurrence_id is None and stale.reason == "dating_revision_changed"
    assert state(env, pid).ga_days == 134


def test_order_only_and_optional_items_do_not_create_background_overdue(env):
    pid = pregnancy(env, 229)
    now = item(env, pid, "local.us28_30")
    assert now.timing == "unscheduled" and not now.required_action_ids
    fact(env, pid, "indication.local.us28_30", True)
    assert not order(env, pid, "local.us28_30", "us-extra", 196, 218)["rejected"]
    now = item(env, pid, "local.us28_30")
    assert now.timing == "closed" and not now.required_action_ids
    assert not item(env, pid, "ru.nipt.offer").required_action_ids
    assert item(env, pid, "ru.ferritin.t2").applicability == "needs_info"
    fact(env, pid, "indication.iron_deficiency_assessment.t2", False)
    assert item(env, pid, "ru.ferritin.t2").applicability == "not_applicable"


def test_rhd_conflicts_and_target_day_are_distinct(env):
    pid = pregnancy(env, 197)
    visit(env, pid, "booking", booking=True, ago=110)
    result(env, pid, "lab.rh_d", "negative")
    result(env, pid, "lab.anti_rh_antibodies", "not_detected", ago=108)
    result(env, pid, "lab.fetal_rhd", "negative", confirmation="candidate")
    due = item(env, pid, "kr288.anti_rh.3")
    assert due.applicability == "applicable" and due.timing == "overdue"
    assert (due.start_day, due.end_day) == (196, 196)
    assert due.timing_reason == "review_before_anti_d"
    fact(env, pid, "partner.rh_d", "negative")
    assert item(env, pid, "kr288.anti_rh.3").applicability == "not_applicable"
    result(env, pid, "lab.fetal_rhd", "positive", metadata={"assay_validated": True})
    assert item(env, pid, "kr288.anti_rh.3").reason == "conflicting_rhd"


def test_ended_episode_closes_future_calendar_and_freezes_week(env):
    pid = pregnancy(env, 252)
    result(env, pid, "proc.ctg", "completed", "done")
    write(env, pid, "timeline.delivery", {"delivery_id": "birth"}, "birth")
    ended = state(env, pid)
    assert ended.scope == "ended" and ended.week is None
    assert all(p.timing == "closed" for p in ended.positions)
    assert all(p.start_day is None or p.start_day <= 252 for p in ended.positions)
    assert any(p.fulfillment == "satisfied" for p in items(env, pid, "kr288.ctg"))
    env[1].advance(days=2)
    assert state(env, pid).ga_days == 252


def test_missing_dating_and_out_of_scope_do_not_hide_recorded_safety(env):
    core, clock, _ = env
    pid = pregnancy(env, None)
    response = write(env, pid, "bp", {"sys": 170, "dia": 112}, "bp", unit="mm[Hg]")
    assert response["alerts"]
    client = TestClient(create_app(core, api_keys={"doctor": ["doctor"], "app": ["app"]}))
    path = f"/v2/episodes/{pid}/state"
    assert client.get(path, headers={"X-Api-Key": "app"}).status_code == 403
    view = client.get(path, headers={"X-Api-Key": "doctor"})
    assert view.status_code == 200 and view.json()["scope"] == "needs_dating" and view.json()["alerts"]
    assert client.get(f"/v1/pregnancies/{pid}/state", headers={"X-Api-Key": "app"}).json().get("timeline_v1_1") is None
    result = write(env, pid, "dating.lmp", {"date": (clock().date() - timedelta(days=294)).isoformat()}, "dating")
    assert result["alerts"]
    after = state(env, pid)
    assert after.scope == "outside_supported_ga" and after.ga_days == 294 and after.week is None


def test_evidence_scope_and_source_and_preview_outbox_isolation(env):
    core, _, _ = env
    pid = pregnancy(env, 245)
    fact(env, pid, "episode.fetus_id", "singleton")
    metadata = {"vaginal_and_rectal_sampling": True, "method_culture_or_validated_pcr": True}
    assert result(env, pid, "lab.gbs", "negative", subject_id="other", metadata=metadata)["rejected"]
    assert result(env, pid, "lab.gbs", "negative", episode_id="another", metadata=metadata)["rejected"]
    assert result(env, pid, "lab.gbs", "negative", source="app", metadata=metadata)["rejected"]
    assert not result(env, pid, "lab.gbs", "negative", fetus_id="other", metadata=metadata)["rejected"]
    assert item(env, pid, "kr288.gbs").fulfillment == "not_done"
    assert not result(env, pid, "lab.gbs", "negative", fetus_id="singleton", metadata=metadata)["rejected"]
    assert item(env, pid, "kr288.gbs").fulfillment == "satisfied"
    count = len(core.outbox(pid, preview=True))
    duplicate = result(env, pid, "lab.gbs", "negative", fetus_id="singleton", metadata=metadata)
    assert duplicate["duplicates"] == 1 and len(core.outbox(pid, preview=True)) == count
    assert all(e["kind"] != "timeline.preview.updated" for e in core.outbox(pid))
    assert all(e["preview"] for e in core.outbox(pid, preview=True))
    write(env, pid, "timeline.result", None, "lab.gbs", status="entered_in_error")
    assert item(env, pid, "kr288.gbs").fulfillment == "not_done"


def test_specialist_profile_does_not_apply_routine_plan_and_accepts_explicit_order(env):
    pid = pregnancy(env, 242, profile=False)
    assert item(env, pid, "kr288.us_t3").applicability == "needs_info"
    fact(env, pid, "episode.profile", "specialist_required")
    assert item(env, pid, "kr288.us_t3").timing == "unscheduled"
    assert not order(env, pid, "kr288.us_t3", "perinatal-us", 240, 244)["rejected"]
    row = item(env, pid, "kr288.us_t3")
    assert (row.applicability, row.start_day, row.end_day) == ("applicable", 240, 244)
    result(env, pid, "proc.us_t3", "completed", order_id="perinatal-us", method="test-method")
    assert item(env, pid, "kr288.us_t3").fulfillment == "satisfied"


def test_refusal_and_deferral_do_not_change_evidence_or_extend_window(env):
    pid = pregnancy(env, 97)
    row = item(env, pid, "kr288.us_t1")
    write(env, pid, "timeline.disposition", {"item_id": row.item_id, "occurrence_id": row.occurrence_id,
          "action": "declined"}, "decline-us")
    assert item(env, pid, row.item_id).fulfillment == "declined"
    env[1].advance(days=1)
    missed = item(env, pid, row.item_id)
    assert missed.fulfillment == "declined" and missed.timing == "missed_window"
    assert missed.required_action_ids == ["review_missed_window"]
    visit(env, pid, "first", booking=True)
    row = item(env, pid, "kr288.urine_culture")
    until = (env[1]().date() + timedelta(days=1)).isoformat()
    write(env, pid, "timeline.disposition", {"item_id": row.item_id, "occurrence_id": row.occurrence_id,
          "action": "deferred", "until": until}, "defer-cbc")
    assert item(env, pid, row.item_id).fulfillment == "deferred"
    env[1].advance(days=2)
    assert item(env, pid, row.item_id).fulfillment == "not_done"


@pytest.mark.parametrize("ga,valid", [(195, True), (196, True), (197, False)])
def test_ogtt_needs_complete_measurements_and_exact_sampling_day(env, ga, valid):
    pid = pregnancy(env, ga)
    fact(env, pid, "pathway.ogtt_eligible", True)
    metadata = {"load_g": 75, "specimen_type": "venous_plasma", "preparation_valid": True,
                "measurement_timepoints": [0, 60, 120]}
    result(env, pid, "lab.ogtt_75g", {"g0": 4.5, "g60": 7.0}, unit="mmol/L", metadata=metadata)
    assert item(env, pid, "kr288.ogtt").fulfillment == "not_done"
    result(env, pid, "lab.ogtt_75g", {"g0": 4.5, "g60": 7.0, "g120": 5.2}, unit="mmol/L", metadata=metadata)
    assert (item(env, pid, "kr288.ogtt").fulfillment == "satisfied") is valid


def test_pre_prophylaxis_uses_sample_timestamp_not_boolean_alone(env):
    pid = pregnancy(env, 203)
    result(env, pid, "lab.rh_d", "negative", ago=3)
    metadata = {"anti_rh_sample_before_prophylaxis": True, "clinician_order_id": "doctor-order",
                "anti_rh_result_id": "sample", "prophylaxis_kind": "scheduled_antenatal"}
    result(env, pid, "proc.anti_d_given", "documented", ago=1, metadata=metadata, method="test-method")
    result(env, pid, "lab.anti_rh_antibodies", "not_detected", "sample")
    assert item(env, pid, "kr288.anti_d").fulfillment == "not_done"
    result(env, pid, "lab.anti_rh_antibodies", "not_detected", "sample", ago=2,
           reported_at=(env[1]() - timedelta(days=1, hours=1)).isoformat())
    assert item(env, pid, "kr288.anti_d").fulfillment == "not_done"
    assert not order(env, pid, "kr288.anti_d", "doctor-order", 196, 210, ago=3)["rejected"]
    assert item(env, pid, "kr288.anti_d").fulfillment == "satisfied"


def test_midnight_is_in_episode_timezone(env):
    pid = pregnancy(env, 196)
    fact(env, pid, "pathway.ogtt_eligible", True)
    cutoff = state(env, pid).next_invalidation_at
    assert (cutoff.hour, cutoff.utcoffset()) == (0, timedelta(hours=3))
    env[1].t = cutoff - timedelta(seconds=1)
    assert item(env, pid, "kr288.ogtt").timing == "due"
    env[1].advance(seconds=1)
    assert item(env, pid, "kr288.ogtt").timing == "missed_window"


def test_migration_builds_weekly_state_for_existing_observations(tmp_path, env):
    import sqlite3

    from pregnancy_core.core import MIGRATIONS

    original, clock, _ = env
    db_file = tmp_path / "existing-v05.sqlite"
    at = clock().isoformat()
    with sqlite3.connect(db_file) as conn:
        conn.executescript(MIGRATIONS[0].format(ID="INTEGER PRIMARY KEY AUTOINCREMENT"))
        conn.execute("CREATE TABLE schema_migrations (version INTEGER PRIMARY KEY, applied_at TEXT NOT NULL)")
        conn.execute("INSERT INTO schema_migrations VALUES (1, ?)", (at,))
        conn.execute("INSERT INTO pregnancy (id, person_id, tz, created_at, facts_seq) VALUES (?, ?, ?, ?, 1)",
                     ("existing", SUBJECT, "Europe/Moscow", at))
        conn.execute("INSERT INTO observation (pregnancy_id, concept, value, observed_at, received_at, source, source_ref) "
                     "VALUES ('existing', 'dating.lmp', ?, ?, ?, 'app', 'lmp')", ('{"date": "2026-05-20"}', at, at))
    migrated = type(original)(f"sqlite:///{db_file}", original.kb, original.components, clock=clock)
    try:
        snapshot = migrated.get_state("existing")
        assert snapshot.meta.facts_seq == 1
        assert snapshot.timeline_v1_1.ga_days == 167
        assert len({row.item_id for row in snapshot.timeline_v1_1.positions}) == 89
        migrated.end_pregnancy("existing")
        assert migrated.get_state("existing").timeline_v1_1.scope == "ended"
        assert migrated.db.q("SELECT version FROM schema_migrations ORDER BY version") == [{"version": 1}, {"version": 2}, {"version": 3}, {"version": 4}, {"version": 5}]
    finally:
        migrated.db.close()


@pytest.mark.parametrize("ga,valid", [(245, True), (259, True), (260, False)])
def test_gbs_uses_inclusive_exact_day_boundaries_and_sampling_metadata(env, ga, valid):
    pid = pregnancy(env, ga)
    result(env, pid, "lab.gbs", "negative", source="lab",
           metadata={"vaginal_and_rectal_sampling": False, "method_culture_or_validated_pcr": True})
    assert item(env, pid, "kr288.gbs").fulfillment == "not_done"
    result(env, pid, "lab.gbs", "negative", source="lab",
           metadata={"vaginal_and_rectal_sampling": True, "method_culture_or_validated_pcr": True})
    assert (item(env, pid, "kr288.gbs").fulfillment == "satisfied") is valid


def test_late_ultrasound_does_not_replace_lmp_but_certified_dating_does(env):
    pid = pregnancy(env, 210)
    original = state(env, pid).dating_revision
    now = env[1]().date()
    write(env, pid, "dating.us", {"exam_date": now.isoformat(), "ga_days": 180}, "late")
    assert state(env, pid).ga_days == 210 and state(env, pid).dating_revision == original
    edd = now + timedelta(days=280 - 206)
    write(env, pid, "dating.established", {"established_on": now.isoformat(), "edd": edd.isoformat()}, "certified")
    assert state(env, pid).ga_days == 206 and state(env, pid).dating_revision != original


def test_cycle_length_and_ivf_contract(env):
    pid = pregnancy(env, 80)
    clock = env[1]
    lmp = (clock().date() - timedelta(days=80)).isoformat()
    write(env, pid, "dating.lmp", {"date": lmp, "cycle_days": 31}, "dating")
    assert state(env, pid).ga_days == 77
    transfer = (clock().date() - timedelta(days=65)).isoformat()
    assert write(env, pid, "dating.ivf", {"transfer_date": transfer}, "ivf")["rejected"]
    assert write(env, pid, "dating.us", {"exam_date": clock().date().isoformat(), "ga_days": 77.5}, "us")["rejected"]
    assert write(env, pid, "dating.lmp", {"date": "9999-12-30"}, "invalid")["rejected"]


def test_late_first_visit_does_not_duplicate_trimester_schedule(env):
    pid = pregnancy(env, 210)
    visit(env, pid, "first", booking=True)
    for code, late in (("kr288.cbc.1", "kr288.cbc.3"), ("kr288.ua.1", "kr288.ua.3"),
                       ("kr288.hiv.1", "kr288.hiv.3")):
        before = item(env, pid, code)
        assert before.applicability == "not_applicable" and not before.required_action_ids
        assert item(env, pid, late).timing == "due"
    assert item(env, pid, "kr288.biochem").timing == "due"


def test_reused_preconception_abo_requires_explicit_confirmation(env):
    pid = pregnancy(env, 70)
    visit(env, pid, "first", booking=True)
    result(env, pid, "lab.abo_group", "A", ago=90)
    result(env, pid, "lab.rh_d", "positive", ago=90)
    assert item(env, pid, "kr288.abo_rh").fulfillment == "not_done"
    result(env, pid, "lab.abo_group", "A", ago=90, metadata={"carried_forward_preconception": True})
    result(env, pid, "lab.rh_d", "positive", ago=90, metadata={"carried_forward_preconception": True})
    assert item(env, pid, "kr288.abo_rh").fulfillment == "satisfied"


def test_rhd_repeat_cannot_supply_its_own_prerequisite(env):
    pid = pregnancy(env, 132)
    result(env, pid, "lab.rh_d", "negative", ago=50)
    result(env, pid, "lab.anti_rh_antibodies", "not_detected", "repeat")
    repeat = item(env, pid, "kr288.anti_rh.2")
    assert repeat.applicability == "needs_info" and repeat.fulfillment == "performed"
    result(env, pid, "lab.anti_rh_antibodies", "not_detected", "baseline", ago=40)
    assert item(env, pid, "kr288.anti_rh.2").fulfillment == "satisfied"
    result(env, pid, "lab.anti_rh_antibodies", "detected", "baseline", ago=40)
    assert item(env, pid, "kr288.anti_rh.2").applicability == "manual_review"
    assert "review_detected_rh_antibodies" in state(env, pid).required_action_ids


def test_late_ogtt_requires_a_separate_order_and_ends_before_32w(env):
    pid = pregnancy(env, 207)
    fact(env, pid, "pathway.ogtt_eligible", True)
    assert order(env, pid, "kr288.ogtt", "invalid", 207, 224)["rejected"]
    assert not order(env, pid, "kr288.ogtt", "late", 207, 223, ago=1)["rejected"]
    metadata = {"load_g": 75, "specimen_type": "venous_plasma", "preparation_valid": True,
                "measurement_timepoints": [0, 60, 120]}
    result(env, pid, "lab.ogtt_75g", {"g0": 4.5, "g60": 7.0, "g120": 5.2},
           unit="mmol/L", order_id="late", method="test-method", metadata=metadata)
    routine, late = items(env, pid, "kr288.ogtt")
    assert routine.timing == "missed_window" and not routine.required_action_ids
    assert late.fulfillment == "satisfied" and late.evidence_ids == ["lab.ogtt_75g"]


def test_elevated_verified_fasting_glucose_requires_review_of_eligibility(env):
    pid = pregnancy(env, 175)
    fact(env, pid, "pathway.ogtt_eligible", True)
    result(env, pid, "lab.glucose_fasting_venous", 7.0, unit="mmol/L", source="lab")
    assert item(env, pid, "kr288.ogtt").applicability == "applicable"
    result(env, pid, "lab.glucose_fasting_venous", 7.0, unit="mmol/L", source="lab",
           metadata={"fasting_confirmed": True, "specimen_type": "venous_plasma"})
    assert item(env, pid, "kr288.ogtt").applicability == "needs_info"
    assert item(env, pid, "kr288.glucose_repeat").applicability == "applicable"
    assert "review_elevated_fasting_glucose" in state(env, pid).required_action_ids


def test_loss_stops_planning_and_retains_maternal_safety(env):
    pid = pregnancy(env, 90)
    write(env, pid, "timeline.delivery", {"delivery_id": "loss", "kind": "pregnancy_loss"}, "loss")
    result(env, pid, "vital.bp_diastolic", 110, unit="mm[Hg]")
    core = env[0]
    assert state(env, pid).phase == "pregnancy_loss"
    assert core.get_patient_view(pid)["week"] is None
    assert core.get_zone(pid).priority == "emergency"


def test_verified_severe_pressure_survives_local_midnight_with_elapsed_expiry(env):
    pid = pregnancy(env, None)
    core, clock, _ = env
    reading = clock()
    result(env, pid, "vital.bp_systolic", 160, unit="mm[Hg]")
    assert core.get_zone(pid).priority == "emergency"
    clock.t = reading + timedelta(hours=18)  # 03:00 in the episode timezone.
    assert core.get_zone(pid).priority == "emergency"
    clock.t = reading - timedelta(minutes=1) + timedelta(hours=24)
    assert all(r.ref != "rf.bp_severe" or r.priority != "emergency" for r in core.get_zone(pid).reasons)


def test_current_reduced_fetal_movements_get_independent_urgent_route(env):
    pid = pregnancy(env, None)
    response = write(env, pid, "symptom.reduced_fetal_movements", {"after_established": True}, "movement", source="app")
    assert [(a["rule_id"], a["level"]) for a in response["alerts"]] == [("rf.reduced_fetal_movements", "urgent")]


def test_preview_failure_does_not_take_down_safety(env, monkeypatch):
    core, clock, _ = env
    pid = pregnancy(env, None)
    from pregnancy_core import state as state_module

    def broken(*args, **kwargs):
        raise RuntimeError("calendar failed")

    with monkeypatch.context() as patch:
        patch.setattr(state_module, "build_weekly_timeline", broken)
        response = write(env, pid, "bp", {"sys": 160, "dia": 90}, "bp", unit="mm[Hg]")
        assert response["alerts"][0]["level"] == "emergency"
        api = TestClient(create_app(core, api_keys={"doctor": ["doctor"]}))
        response = api.get(f"/v2/episodes/{pid}/state", headers={"X-Api-Key": "doctor"})
        assert response.status_code == 503 and response.json()["detail"]["alerts"][0]["level"] == "emergency"
    clock.advance(minutes=5)
    assert state(env, pid).scope == "needs_dating"


def test_episode_scoped_keys_apply_to_read_and_writes(env):
    core, _, _ = env
    allowed = pregnancy(env, 170)
    other = pregnancy(env, 170)
    api = TestClient(create_app(core, api_keys={"limited": {"sources": ["doctor"], "episodes": [allowed]}}))
    auth = {"X-Api-Key": "limited"}
    assert api.get(f"/v2/episodes/{allowed}/state", headers=auth).status_code == 200
    assert api.get(f"/v2/episodes/{other}/state", headers=auth).status_code == 403
    assert api.get(f"/v2/episodes/{other}/timeline-events", headers=auth).status_code == 403
    assert api.post(f"/v1/pregnancies/{other}/observations", json=[], headers=auth).status_code == 403
    assert api.post("/v1/pregnancies", json={"person_id": "another"}, headers=auth).status_code == 403


def test_unverified_lab_metadata_never_supplies_calculator_preconditions(env):
    pid = pregnancy(env, 174)
    core = env[0]
    values = {"g0": 4.5, "g60": 7.0, "g120": 5.2}
    options = {"unit": "mmol/L", "source": "lab"}
    write(env, pid, "lab.ogtt", values, "ogtt-legacy", **options)
    assert core.evaluate(pid, "calc.ogtt_who").status == "INSUFFICIENT_DATA"
    write(env, pid, "lab.ogtt", values, "ogtt-legacy", metadata={"venous_plasma": True, "preparation_valid": True}, **options)
    assert core.evaluate(pid, "calc.ogtt_who").status == "OK"
    assert write(env, pid, "lab.hb", 125, "unverified-hb", source="app", unit="g/L",
                 metadata={"altitude_adjusted": True})["rejected"]


def test_anemia_uses_the_trimester_of_the_sample_not_current_week(env):
    pid = pregnancy(env, 198)
    write(env, pid, "lab.hb", 107, "hb-end-t2", ago=4, source="lab", unit="g/L", metadata={"altitude_adjusted": True})
    assert env[0].evaluate(pid, "calc.anaemia_who").category == "normal_range"


def test_reactive_gbs_is_fulfilled_and_still_flagged_for_delivery_review(env):
    pid = pregnancy(env, 248)
    result(env, pid, "lab.gbs", "positive", source="lab",
           metadata={"vaginal_and_rectal_sampling": True, "method_culture_or_validated_pcr": True})
    position = item(env, pid, "kr288.gbs")
    assert position.fulfillment == "satisfied"
    assert position.required_action_ids == ["review_gbs_for_delivery"]


def test_final_screening_report_selects_linked_study_among_multiple_examinations(env):
    pid = pregnancy(env, 93)
    unit = KB.timeline["fact_catalog"]["us.uterine_artery_pi"]["canonical_unit"]
    for study, age in (("earlier", 3), ("linked", 2)):
        result(env, pid, "proc.us_screening_t1", "completed", f"us-{study}", study_id=study, ago=age)
        result(env, pid, "us.uterine_artery_pi", 1, f"pi-{study}", unit=unit, study_id=study, ago=age)
    for code in ("lab.papp_a_mom", "lab.free_bhcg_mom"):
        result(env, pid, code, 1, ago=2)
    result(env, pid, "screen.t1.risk_report", "reported", metadata={"component_result_ids": [
        "us-linked", "pi-linked", "lab.papp_a_mom", "lab.free_bhcg_mom"]})
    assert item(env, pid, "ru.t1_combined.completed").fulfillment == "satisfied"
    assert item(env, pid, "kr288.us_t1").evidence_ids == ["us-linked", "pi-linked"]


def test_future_legacy_measurement_cannot_raise_alert_before_observation(env):
    pid = pregnancy(env, None)
    core, clock, _ = env
    response = write(env, pid, "bp", {"sys": 160, "dia": 90}, "future", unit="mm[Hg]",
                     observed_at=(clock() + timedelta(minutes=3)).isoformat())
    assert response["accepted"] == 1 and not response["alerts"]
    clock.advance(minutes=2)
    assert not core.get_state(pid).alerts
    clock.advance(minutes=1)
    assert core.get_state(pid).alerts[0].level == "emergency"


def test_consilium_drops_answer_if_urgent_fact_arrives_during_generation(env):
    pid = pregnancy(env, 140)
    core = env[0]

    class ConcurrentLLM:
        def complete(self, blocks):
            write(env, pid, "bp", {"sys": 165, "dia": 100}, "concurrent", unit="mm[Hg]")
            return "устаревший ответ"

    api = TestClient(create_app(core, llm=ConcurrentLLM()))
    response = api.post(f"/v1/pregnancies/{pid}/consilium", json={})
    assert response.status_code == 200 and response.json()["generation"] == "clinical_template"
    assert "устаревший ответ" not in response.json()["outputs"]["summarizer"]


def test_rhd_loss_handoff_stays_visible_until_addressed(env):
    pid = pregnancy(env, 84)
    result(env, pid, "lab.rh_d", "negative", source="lab")
    write(env, pid, "timeline.delivery", {"delivery_id": "loss-rhd", "kind": "pregnancy_loss"}, "loss-rhd")
    assert "review_rh_sensitizing_event" in state(env, pid).required_action_ids
    env[1].advance(hours=24)
    assert "review_rh_sensitizing_event" in state(env, pid).required_action_ids
    event_id = env[0].db.q("SELECT id FROM observation WHERE pregnancy_id = ? AND source_ref = ?", (pid, "loss-rhd"))[0]["id"]
    result(env, pid, "proc.anti_d_given", "documented", metadata={
        "prophylaxis_kind": "sensitizing_event", "sensitizing_event_observation_id": event_id})
    assert "review_rh_sensitizing_event" not in state(env, pid).required_action_ids


def test_replaying_old_payload_cannot_undo_a_correction_without_current_revision(env):
    pid = pregnancy(env, 127)
    core = env[0]
    record = {"value": "negative", "result_id": "rh", "code": "lab.rh_d", "performed": True,
              "confirmation": "confirmed", "quality": "valid"}
    assert write(env, pid, "timeline.result", record, "rh")["accepted"] == 1
    old_revision = core.get_state(pid).meta.facts_seq
    assert write(env, pid, "timeline.result", record | {"value": "positive"}, "rh",
                 expected_facts_seq=old_revision)["corrected"] == 1
    assert write(env, pid, "timeline.result", record | {"value": "positive"}, "rh",
                 expected_facts_seq=old_revision)["duplicates"] == 1
    assert write(env, pid, "timeline.result", record, "rh")["duplicates"] == 1
    assert write(env, pid, "timeline.result", record, "rh", expected_facts_seq=old_revision)["rejected"]
    current = core.get_state(pid).meta.facts_seq
    assert write(env, pid, "timeline.result", record, "rh", expected_facts_seq=current)["corrected"] == 1
