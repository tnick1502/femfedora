"""Check lab routing through the journal, timeline and visible zone in both profiles."""

from datetime import timedelta

import pytest

from conftest import KB, ROOT, Clock, Core, default_components, load_kb
from test_timeline_regressions import CURVE, FASTING, OGTT
from test_weekly_timeline import fact, item, order, pregnancy, result, state, visit, write


@pytest.fixture(scope="module", params=[False, True], ids=["baseline", "draft"])
def lab_kb(request):
    return KB if request.param else load_kb(ROOT / "knowledge", allow_draft=False)


@pytest.fixture
def lab(lab_kb):
    clock = Clock()
    core = Core("sqlite:///:memory:", lab_kb, default_components(lab_kb), clock=clock)
    yield core, clock, []
    core.db.close()


def _patient(env, day=180):
    # A routine observation prevents a missing-data warning from masking a missed lab review.
    pid = pregnancy(env, day)
    assert not write(env, pid, "bp", {"sys": 114, "dia": 78}, "bp", unit="mmHg")["rejected"]
    assert env[0].get_zone(pid).color == "green"
    return pid


def _review(env, pid, *refs):
    zone = env[0].get_zone(pid)
    assert (zone.color, zone.priority) == ("yellow", "review")
    assert any(r.ref in refs and r.priority == "review" for r in zone.reasons), zone.reasons


@pytest.mark.parametrize(("day", "value", "route"), [
    (97, 109, "low"), (97, 110, "no_trigger"), (98, 105, "no_trigger"), (98, 104, "low"),
    (195, 105, "no_trigger"), (196, 105, "low"), (196, 110, "no_trigger"), (196, 150, "scope"),
])
def test_hb_uses_trimester_at_sampling_even_if_report_arrives_next_day(lab, day, value, route):
    core, clock, _ = lab
    pid = _patient(lab, day + 1)
    assert not result(lab, pid, "lab.hemoglobin", value, unit="g/L", source="lab", ago=1,
                      reported_at=clock().isoformat(), metadata={"altitude_adjusted": True})["rejected"]
    s = core.get_state(pid)
    assert s.lab_review["lab.hb"] == route
    if route == "no_trigger":
        zone = core.get_zone(pid)
        assert zone.color == "green"
        if not core.kb.allow_draft:
            assert s.risk("calc.anaemia_who") is None
            assert any(n.code == "limited_lab_review" and n.ref == "lab.hb" for n in zone.notes)
    else:
        _review(lab, pid, "lab.hb", "calc.anaemia_who")


@pytest.mark.parametrize("meta", [{}, {"altitude_adjusted": False}])
def test_hb_without_required_adjustment_is_not_cleared(lab, meta):
    pid = _patient(lab)
    assert not result(lab, pid, "lab.hemoglobin", 120, unit="g/L", metadata=meta)["rejected"]
    assert lab[0].get_state(pid).lab_review["lab.hb"] == "verify"
    _review(lab, pid, "lab.hb", "calc.anaemia_who")


@pytest.mark.parametrize(("day", "value", "route"), [
    (167, CURVE, "verify"), (168, CURVE, "no_trigger"), (196, CURVE, "no_trigger"), (197, CURVE, "verify"),
    (175, {"g0": 4.7}, "verify"), (175, {"g60": 10}, "high"), (175, CURVE | {"g120": 8.5}, "high"),
    (175, CURVE | {"g0": 5.1}, "high"), (175, CURVE | {"g60": 3.8}, "low"),
])
def test_ogtt_windows_and_individual_points(lab, day, value, route):
    pid = _patient(lab, day)
    fact(lab, pid, "pathway.ogtt_eligible", True)
    assert not result(lab, pid, "lab.ogtt_75g", value, unit="mmol/L", metadata=OGTT)["rejected"]
    assert lab[0].get_state(pid).lab_review["lab.ogtt"] == route
    if route == "no_trigger":
        assert lab[0].get_zone(pid).color == "green"
        assert item(lab, pid, "kr288.ogtt").fulfillment == "satisfied"
    else:
        _review(lab, pid, "lab.ogtt", "calc.ogtt_who")
        if len(value) < 3 or day not in range(168, 197):
            assert item(lab, pid, "kr288.ogtt").fulfillment != "satisfied"


@pytest.mark.parametrize(("value", "meta"), [
    (CURVE, {}), (CURVE, OGTT | {"preparation_valid": False}),
    (CURVE, OGTT | {"measurement_timepoints": [0, 60]}), (CURVE, OGTT | {"load_g": 50}),
    (CURVE | {"g60": 0}, OGTT), (CURVE | {"g120": "8.9"}, OGTT), (CURVE | {"g90": 13.9}, OGTT),
])
def test_invalid_curve_cannot_clear_screen_or_produce_normal_assessment(lab, value, meta):
    pid = _patient(lab)
    fact(lab, pid, "pathway.ogtt_eligible", True)
    assert not result(lab, pid, "lab.ogtt_75g", value, unit="mmol/L", metadata=meta)["rejected"]
    assert item(lab, pid, "kr288.ogtt").fulfillment != "satisfied"
    assert lab[0].get_state(pid).value("lab.ogtt") is None
    _review(lab, pid, "review_glucose_method")


def test_linked_late_ogtt_respects_signed_order(lab):
    pid = _patient(lab, 210)
    fact(lab, pid, "pathway.ogtt_eligible", True)
    assert not order(lab, pid, "kr288.ogtt", "late", 207, 220, ago=4)["rejected"]
    assert not result(lab, pid, "lab.ogtt_75g", CURVE, unit="mmol/L", order_id="late",
                      method="test-method", metadata=OGTT)["rejected"]
    assert lab[0].get_state(pid).lab_review["lab.ogtt"] == "no_trigger"
    assert lab[0].get_zone(pid).color == "green"


def test_repeat_normal_curve_does_not_cancel_previous_abnormal_test(lab):
    pid = _patient(lab)
    for ref, days, curve in (("earlier", 5, CURVE | {"g60": 10.1}), ("later", 0, CURVE)):
        assert not result(lab, pid, "lab.ogtt_75g", curve, ref, ago=days, unit="mmol/L", metadata=OGTT)["rejected"]
    assert lab[0].get_state(pid).lab_review["lab.ogtt"] == "prior"
    _review(lab, pid, "lab.ogtt", "calc.ogtt_who")


@pytest.mark.parametrize(("code", "concept", "unit", "meta", "verified", "new"), [
    ("lab.hemoglobin", "lab.hb", "g/L", {"altitude_adjusted": True}, 125, 90),
    ("lab.ogtt_75g", "lab.ogtt", "mmol/L", OGTT, CURVE, CURVE | {"g60": 11.3}),
])
def test_new_discordant_self_report_needs_review_but_cannot_replace_verified_value(
        lab, code, concept, unit, meta, verified, new):
    pid = _patient(lab)
    assert not result(lab, pid, code, verified, "verified", ago=1, unit=unit, metadata=meta)["rejected"]
    assert not write(lab, pid, concept, new, "home", unit=unit, source="app")["rejected"]
    s = lab[0].get_state(pid)
    assert s.value(concept) == verified
    _review(lab, pid, concept)
    assert any(r.status == "discrepancy" and r.evidence == [s.latest[concept].obs_id, s.lab_discrepancies[concept]]
               for r in lab[0].get_zone(pid).reasons)


@pytest.mark.parametrize(("day", "value", "action"), [
    (62, 3.9, None), (120, 5.09, None), (72, 5.1, "review_elevated_fasting_glucose"),
    (174, 2.4, "review_low_glucose"), (252, 7.0, "review_elevated_fasting_glucose"),
])
def test_fasting_early_late_and_low_glucose(lab, day, value, action):
    pid = _patient(lab, day)
    fact(lab, pid, "dx.carb_metabolism_disorder", False)
    fact(lab, pid, "indication.ogtt_contraindication", False)
    assert not result(lab, pid, "lab.glucose_fasting_venous", value, unit="mmol/L", metadata=FASTING)["rejected"]
    if action:
        assert action in state(lab, pid).required_action_ids
        _review(lab, pid, action)
        assert item(lab, pid, "kr288.ogtt").applicability != "applicable"
    else:
        assert lab[0].get_zone(pid).color == "green"
        assert item(lab, pid, "kr288.ogtt").applicability == "applicable"


@pytest.mark.parametrize("data", [
    {"metadata": {}}, {"metadata": FASTING | {"fasting_confirmed": False}},
    {"metadata": FASTING | {"specimen_type": "capillary"}}, {"quality": "invalid"}, {"confirmation": "candidate"},
])
def test_unverified_fasting_result_does_not_clear_late_booking_or_confirm_high_glucose(lab, data):
    pid = _patient(lab)
    visit(lab, pid, "first", booking=True)
    fact(lab, pid, "pathway.ogtt_eligible", True)
    assert not result(lab, pid, "lab.glucose_fasting_venous", 8.0, unit="mmol/L",
                      **({"metadata": FASTING} | data))["rejected"]
    assert item(lab, pid, "kr288.ogtt").applicability == "needs_info"
    assert "review_elevated_fasting_glucose" not in state(lab, pid).required_action_ids
    assert lab[0].get_state(pid).fasting_glucose is None
    _review(lab, pid, "review_glucose_method")


@pytest.mark.parametrize(("value", "unit"), [(0, "mmol/L"), (-1, "mmol/L"), ("8", "mmol/L"), (126, "mg/dL")])
def test_invalid_replacement_does_not_remove_previous_glucose_warning(lab, value, unit):
    pid = _patient(lab)
    code = "lab.glucose_fasting_venous"
    assert not result(lab, pid, code, 7.1, unit="mmol/L", metadata=FASTING)["rejected"]
    assert result(lab, pid, code, value, unit=unit, metadata=FASTING)["rejected"]
    assert lab[0].get_state(pid).fasting_glucose.value == 7.1
    _review(lab, pid, "review_elevated_fasting_glucose")


def test_conflicting_result_identity_requires_reconciliation_before_displaying_glucose(lab):
    pid = _patient(lab)
    code = "lab.glucose_fasting_venous"
    assert not result(lab, pid, code, 7.2, "same", unit="mmol/L", metadata=FASTING)["rejected"]
    conflict = {"code": code, "result_id": "same", "value": 4.7, "unit": "mmol/L", "metadata": FASTING,
                "performed": True, "confirmation": "confirmed", "quality": "valid"}
    assert not write(lab, pid, "timeline.result", conflict, "duplicate")["rejected"]
    assert lab[0].get_state(pid).fasting_glucose is None
    assert "review_elevated_fasting_glucose" not in state(lab, pid).required_action_ids
    _review(lab, pid, "review_conflicting_result_identity")


@pytest.mark.parametrize(("code", "value", "extra", "action"), [
    ("lab.urine_protein", "2+", {}, "review_proteinuria"),
    ("lab.urine_protein", "положительный", {}, "review_proteinuria"),
    ("lab.urine_protein", 0.3, {"unit": "g/L"}, "review_proteinuria"),
    ("lab.urine_protein", 1.8, {"unit": "g/L"}, "review_proteinuria"),
    ("lab.urine_protein", "0.9", {"unit": "g/L"}, "review_proteinuria"),
    ("lab.urine_protein", "1,0", {"unit": "г/л"}, "review_proteinuria"),
    ("lab.urine_protein", 30, {"unit": "mg/dL"}, "review_proteinuria"),
    ("lab.urine_protein", 300, {"unit": "мг/л"}, "review_proteinuria"),
    ("lab.urine_protein", 1.8, {}, "review_abnormal_screen"),
    ("lab.urine_protein", 29, {"unit": "mg/dL"}, None),
    ("lab.urine_protein", 0.05, {"unit": "g/L"}, None),
    ("lab.urine_protein", 0, {"unit": "g/L"}, None),
    ("lab.urine_culture", "положительный", {}, "review_urine_culture"),
    ("lab.urine_culture", " POSITIVE ", {}, "review_urine_culture"),
    ("lab.urine_culture", "negative", {}, None),
    ("lab.hiv_ag_ab", "reactive", {}, "review_abnormal_screen"),
    ("lab.hiv_ag_ab", "negative", {}, None),
    ("lab.tsh", 7.0, {"unit": "mIU/L", "metadata": {"abnormal": True}}, "review_abnormal_screen"),
])
def test_screening_flags_and_explicit_negative_controls(lab, code, value, extra, action):
    pid = _patient(lab)
    assert not result(lab, pid, code, value, **extra)["rejected"]
    if action:
        assert action in state(lab, pid).required_action_ids
        _review(lab, pid, action)
    else:
        assert lab[0].get_zone(pid).color == "green"


def test_critical_hb_uses_release_time_and_one_incident_until_review(lab):
    core, clock, _ = lab
    pid = _patient(lab, 203)
    released = (clock() - timedelta(hours=1)).isoformat()
    response = result(lab, pid, "lab.hemoglobin", 66, ago=12, unit="g/L", source="lab", reported_at=released,
                      metadata={"altitude_adjusted": True, "critical": True})
    alert, = response["alerts"]
    assert alert["rule_id"] == "rf.lab_critical" and alert["level"] == "urgent"
    assert alert["evidence"] == [core.get_state(pid).latest["lab.hb"].obs_id]
    assert core.get_zone(pid).color == "red"
    closure = {"action": "assessed", "incident_id": alert["incident_id"]}
    assert write(lab, pid, "careplan.safety_resolution", closure, "too-early", ago=1)["rejected"]
    clock.advance(hours=23)
    _review(lab, pid, "rf.lab_critical")
    followup, = core.get_state(pid).safety_followups
    assert followup.incident_id == alert["incident_id"]
    assert not write(lab, pid, "careplan.safety_resolution", closure, "review")["rejected"]
    assert not core.get_state(pid).safety_followups and not core.get_state(pid).alerts


def test_critical_non_calculator_report_after_birth_and_retraction(lab):
    core, clock, _ = lab
    pid = _patient(lab, 274)
    write(lab, pid, "timeline.delivery", {"delivery_id": "d"}, "d")
    clock.advance(days=1)
    out = result(lab, pid, "lab.tsh", 15.0, "tsh", unit="mIU/L", metadata={"critical": True})
    assert [a["rule_id"] for a in out["alerts"]] == ["rf.lab_critical"]
    assert core.get_zone(pid).priority == "urgent"
    assert not write(lab, pid, "timeline.result", None, "tsh", status="entered_in_error")["rejected"]
    assert not core.get_state(pid).alerts and not core.get_state(pid).safety_followups


@pytest.mark.parametrize(("code", "value", "unit", "flags"), [
    ("lab.hemoglobin", 63, "g/L", {"quality": "invalid"}),
    ("lab.hemoglobin", 63, "g/L", {"confirmation": "candidate"}),
    ("lab.hemoglobin", 63, "g/L", {"quality": "unknown", "metadata": {"critical": True}}),
    ("lab.tsh", 35, "mIU/L", {"quality": "invalid", "metadata": {"critical": True}}),
])
def test_unconfirmed_report_needs_verification_without_confirmed_critical_alert(lab, code, value, unit, flags):
    pid = _patient(lab)
    assert not result(lab, pid, code, value, unit=unit, **flags)["rejected"]
    s = lab[0].get_state(pid)
    assert not s.alerts and not s.safety_followups and s.value("lab.hb") is None
    assert lab[0].get_zone(pid).priority == "review"


@pytest.mark.parametrize("kind", ["delivery", "pregnancy_loss"])
@pytest.mark.parametrize("code", ["lab.hb", "lab.hemoglobin", "lab.tsh"])
def test_new_maternal_result_after_outcome_requires_review_without_antenatal_calculation(lab, kind, code):
    core, clock, _ = lab
    pid = _patient(lab, 274 if kind == "delivery" else 71)
    assert not write(lab, pid, "timeline.delivery", {"delivery_id": "d", "kind": kind}, "d")["rejected"]
    clock.advance(hours=1)
    if code == "lab.hb":
        out = write(lab, pid, code, 90, "post", unit="g/L", source="lab")
    elif code == "lab.hemoglobin":
        out = result(lab, pid, code, 90, unit="g/L", metadata={"altitude_adjusted": True})
    else:
        out = result(lab, pid, code, 35, unit="mIU/L", metadata={"abnormal": True})
    assert not out["rejected"]
    assert core.get_state(pid).risk("calc.anaemia_who") is None
    assert core.get_zone(pid).priority == "review"


@pytest.mark.parametrize("extra", [{"status": "cancelled"}, {"performed": False}, {"fetus_id": "A"}])
def test_cancelled_unperformed_or_fetal_report_cannot_trigger_maternal_alert(lab, extra):
    pid = _patient(lab)
    assert not result(lab, pid, "lab.tsh", 15.0, unit="mIU/L", metadata={"critical": True}, **extra)["rejected"]
    assert not lab[0].get_state(pid).alerts


def test_text_boolean_cannot_create_or_remove_critical_result(lab):
    pid = _patient(lab)
    assert not result(lab, pid, "lab.tsh", 15.0, unit="mIU/L", metadata={"critical": True})["rejected"]
    assert result(lab, pid, "lab.tsh", 15.0, unit="mIU/L", metadata={"critical": "false"})["rejected"]
    assert lab[0].get_zone(pid).priority == "urgent"
