"""Reproduce the evidence-handling failures from the pre-integration audit."""

from datetime import timedelta, timezone

import pytest
from conftest import KB
from pregnancy_core.state import build_state
from pregnancy_core.timeline_v11 import build_weekly_timeline
from test_weekly_timeline import SUBJECT, item, pregnancy, result, state, visit, write


def _replay(env, pid, facts):
    core, clock, _ = env
    return build_state(facts, KB, core.components, today=clock().date(), tz="UTC", as_of=clock(),
                       subject_id=SUBJECT, meta={"pregnancy_id": pid})


def _observation_id(env, pid, source_ref):
    return env[0].db.q("SELECT id FROM observation WHERE pregnancy_id=? AND source_ref=?",
                       (pid, source_ref))[0]["id"]


@pytest.mark.parametrize("old,fresh", [
    (("vital.bp_systolic", 185), ("vital.bp_diastolic", 72)),
    (("vital.bp_diastolic", 120), ("vital.bp_systolic", 115)),
])
def test_reused_measurement_id_never_refreshes_an_old_component(env, old, fresh):
    pid = pregnancy(env, 168)
    options = {"visit_id": "one-visit", "metadata": {"measurement_id": "reused"}, "unit": "mm[Hg]"}
    assert result(env, pid, *old, ago=2, **options)["accepted"] == 1
    write(env, pid, "symptom.headache", {"severity": 2}, "headache", source="app")
    assert result(env, pid, *fresh, **options)["accepted"] == 1
    snapshot = env[0].get_state(pid)
    assert snapshot.value("bp") is None
    assert not snapshot.alerts
    assert [p.action for p in snapshot.pending_checks] == ["measure_bp"]


def test_fresh_component_is_still_checked_at_its_own_time(env):
    pid = pregnancy(env, 168)
    options = {"metadata": {"measurement_id": "reused"}, "unit": "mm[Hg]"}
    result(env, pid, "vital.bp_diastolic", 72, ago=2, **options)
    response = result(env, pid, "vital.bp_systolic", 185, **options)
    severe = next(alert for alert in response["alerts"] if alert["rule_id"] == "rf.bp_severe")
    assert severe["evidence"] == [_observation_id(env, pid, "vital.bp_systolic")]
    assert env[0].get_state(pid).value("bp") is None


def test_bp_parts_can_share_a_timestamp_across_offsets(env):
    pid = pregnancy(env, 168)
    options = {"metadata": {"measurement_id": "pair"}, "unit": "mm[Hg]"}
    result(env, pid, "vital.bp_systolic", 115, **options)
    env[1].t = env[1]().astimezone(timezone(timedelta(hours=3)))
    result(env, pid, "vital.bp_diastolic", 72, **options)
    assert env[0].get_state(pid).value("bp") == {"sys": 115, "dia": 72}


@pytest.mark.parametrize("value,unit", [
    (-1, "g/L"), (KB.concepts["lab.hb"]["min"] - 1, "g/L"), (KB.concepts["lab.hb"]["max"] + 1, "g/L"),
    (False, "g/L"), (float("inf"), "g/L"), (float("nan"), "g/L"), ("120", "g/L"),
    (120, None), (120, "mg/dL"), (120, "g/dL"),
])
def test_invalid_hb_is_rejected_by_both_routes_without_overwriting_valid_data(env, value, unit):
    pid = pregnancy(env, 100)
    assert result(env, pid, "lab.hemoglobin", 120, unit="g/L", source="lab")["accepted"] == 1
    original_revision = env[0].get_state(pid).meta.facts_seq
    direct = write(env, pid, "lab.hb", value, "direct", unit=unit, source="lab")
    typed = result(env, pid, "lab.hemoglobin", value, unit=unit, source="lab")
    for response in (direct, typed):
        assert response["rejected"][0]["error"]
        assert response["facts_seq"] == original_revision and not response["alerts"]
    assert env[0].get_state(pid).value("lab.hb") == 120


@pytest.mark.parametrize("value,unit,expected", [
    (KB.concepts["lab.hb"]["min"], "g/L", KB.concepts["lab.hb"]["min"]),
    (KB.concepts["lab.hb"]["max"], "g/L", KB.concepts["lab.hb"]["max"]),
    (12.3, "g/dL", 123),
])
def test_typed_hb_uses_direct_units_and_inclusive_limits(env, value, unit, expected):
    pid = pregnancy(env, 100)
    assert result(env, pid, "lab.hemoglobin", value, unit=unit, source="lab")["accepted"] == 1
    assert env[0].get_state(pid).value("lab.hb") == expected
    assert write(env, pid, "lab.hb", value, "direct", unit=unit, source="lab")["accepted"] == 1
    assert env[0].get_state(pid).value("lab.hb") == expected


def test_rebuilding_pre_validation_hb_omits_impossible_results_and_flags_review(env):
    pid = pregnancy(env, 100)
    result(env, pid, "lab.hemoglobin", 120, unit="g/L", source="lab")
    facts = env[0]._facts(pid)
    next(f for f in facts if f["concept"] == "timeline.result")["value"]["value"] = -1
    rebuilt = _replay(env, pid, facts)
    assert not rebuilt.alerts and rebuilt.value("lab.hb") is None
    assert [c.rule_id for c in rebuilt.conflicts] == ["dq.invalid_hemoglobin"]


@pytest.mark.parametrize("history", ["none", "expired", "old_report", "other_episode", "other_fetus", "valid"])
def test_movement_context_only_uses_current_history(env, history):
    pid = pregnancy(env, None)
    fact = {"code": "fact.movement_perception_established", "value": True}
    if history == "old_report":
        write(env, pid, "symptom.reduced_fetal_movements", {"after_established": True}, "old", ago=2)
    elif history == "other_episode":
        other = pregnancy(env, None)
        write(env, other, "timeline.fact", fact, "history", ago=1)
    elif history in {"valid", "expired", "other_fetus"}:
        if history == "other_fetus":
            fact["fetus_id"] = "other"
        fact["valid_until"] = (env[1]().date() - timedelta(days=int(history == "expired"))).isoformat()
        assert write(env, pid, "timeline.fact", fact, "history", ago=2)["accepted"] == 1
    response = write(env, pid, "symptom.reduced_fetal_movements", {}, "current", source="app")
    expected = "rf.reduced_fetal_movements" if history == "valid" else "rf.fetal_movements_context"
    assert [alert["rule_id"] for alert in response["alerts"]] == [expected]
    assert _observation_id(env, pid, "current") in response["alerts"][0]["evidence"]


def test_expiring_prior_symptom_reopens_context_for_new_report(env):
    pid = pregnancy(env, None)
    write(env, pid, "symptom.reduced_fetal_movements", {"after_established": True}, "old")
    env[1].advance(days=2)
    response = write(env, pid, "symptom.reduced_fetal_movements", {"after_established": False}, "new")
    assert [alert["rule_id"] for alert in response["alerts"]] == ["rf.fetal_movements_context"]
    assert response["alerts"][0]["evidence"] == [_observation_id(env, pid, "new")]


@pytest.mark.parametrize("value,extra", [
    (False, {}), (0, {}), ("false", {}), ("not_performed", {}), (" Not_Performed ", {}),
    ("pending", {}), ("cancelled", {}),
    ("documented", {"performed": False}), ("documented", {"confirmation": "candidate"}),
    ("documented", {"quality": "invalid"}), ("documented", {"status": "cancelled"}),
    ("documented", {"ago": 2}), ("documented", {"fetus_id": "other"}),
])
def test_rhd_review_requires_actual_procedure_after_matching_event(env, value, extra):
    pid = pregnancy(env, 84)
    result(env, pid, "lab.rh_d", "negative", source="lab", ago=3)
    write(env, pid, "symptom.bleeding", {"severity": 1}, "event", ago=1)
    event_id = _observation_id(env, pid, "event")
    metadata = {"prophylaxis_kind": "sensitizing_event", "sensitizing_event_observation_id": event_id}
    assert result(env, pid, "proc.anti_d_given", value, metadata=metadata, **extra)["accepted"] == 1
    assert "review_rh_sensitizing_event" in state(env, pid).required_action_ids
    result(env, pid, "proc.anti_d_given", "documented", ref="wrong-event",
           metadata={**metadata, "sensitizing_event_observation_id": event_id + 1})
    assert "review_rh_sensitizing_event" in state(env, pid).required_action_ids
    result(env, pid, "proc.anti_d_given", "documented", ref="confirmed", metadata=metadata)
    assert "review_rh_sensitizing_event" not in state(env, pid).required_action_ids


@pytest.mark.parametrize("typed_first", [False, True])
@pytest.mark.parametrize("extra", [
    {"confirmation": "candidate"}, {"status": "cancelled"}, {"quality": "invalid"}, {"performed": False},
])
def test_unconfirmed_typed_duplicate_never_hides_verified_legacy_rhd(env, typed_first, extra):
    pid = pregnancy(env, 85)
    visit(env, pid, "booking", booking=True, ago=5)
    result(env, pid, "lab.abo_group", "A")
    if typed_first:
        result(env, pid, "lab.rh_d", "negative", **extra)
    write(env, pid, "person.rh", "negative", "legacy", source="lab")
    if not typed_first:
        result(env, pid, "lab.rh_d", "negative", **extra)
    position = item(env, pid, "kr288.abo_rh")
    assert position.fulfillment == "satisfied"
    assert any(e.startswith("legacy:") for e in position.evidence_ids)
    write(env, pid, "person.rh", None, "legacy", source="lab", status="entered_in_error")
    assert item(env, pid, "kr288.abo_rh").fulfillment == "partial"
    result(env, pid, "lab.rh_d", "negative")
    assert item(env, pid, "kr288.abo_rh").fulfillment == "satisfied"


def test_stored_conflicting_delivery_cannot_move_cutoff_or_hide_maternal_alert(env):
    pid = pregnancy(env, 168)
    write(env, pid, "timeline.delivery", {"delivery_id": "birth"}, "birth")
    write(env, pid, "bp", {"sys": 185, "dia": 120}, "pressure", unit="mm[Hg]")
    facts = env[0]._facts(pid)
    first = next(f for f in facts if f["concept"] == "timeline.delivery")
    conflicting = {**first, "id": max(f["id"] for f in facts) + 1,
                   "observed_at": first["observed_at"] - timedelta(days=2),
                   "value": {**first["value"], "kind": "pregnancy_loss"}}
    rebuilt = _replay(env, pid, [conflicting, *facts])
    assert rebuilt.antenatal_closed and rebuilt.timeline_v1_1.scope == "ended"
    assert rebuilt.timeline_v1_1.phase == "delivery" and rebuilt.timeline_v1_1.ga_days == 168
    assert "review_conflicting_delivery_identity" in rebuilt.timeline_v1_1.required_action_ids
    assert any(c.rule_id == "dq.conflicting_delivery_identity" for c in rebuilt.conflicts)
    assert any(a.rule_id == "rf.bp_severe" for a in rebuilt.alerts)


def test_cutoff_excludes_late_receipts_from_both_calculations(env):
    pid = pregnancy(env, 168)
    write(env, pid, "timeline.delivery", {"delivery_id": "birth"}, "birth")
    write(env, pid, "bp", {"sys": 185, "dia": 120}, "pressure", unit="mm[Hg]")
    facts = env[0]._facts(pid)
    for fact in facts:
        if fact["concept"] in {"timeline.delivery", "bp"}:
            fact["received_at"] = env[1]() + timedelta(minutes=5)
        else:
            fact.pop("received_at", None)
    rebuilt = _replay(env, pid, facts)
    assert not rebuilt.alerts and rebuilt.value("bp") is None
    assert not rebuilt.antenatal_closed and rebuilt.timeline_v1_1.ga_days == 168
    assert rebuilt.meta.next_safety_check_at == env[1]() + timedelta(minutes=5)
    standalone = build_weekly_timeline(facts, KB, subject_id=SUBJECT, episode_id=pid, as_of=env[1](), tz="UTC")
    assert standalone.scope == "antenatal"
    env[1].advance(minutes=5)
    after = _replay(env, pid, facts)
    assert after.antenatal_closed and any(a.rule_id == "rf.bp_severe" for a in after.alerts)
