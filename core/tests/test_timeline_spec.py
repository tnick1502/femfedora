"""Boundary and clinical-applicability checks for the source-complete timeline specification."""

from copy import deepcopy
from datetime import datetime, timezone

import pytest
from jsonschema import Draft202012Validator
import json
from pathlib import Path

from pregnancy_core.timeline_spec import (
    derive_rhd_control, evaluate_applicability, evidence_satisfies, gestational_day,
    load_timeline_spec, preview_windows, validate_timeline_spec,
)

SPEC = load_timeline_spec()
ITEMS = {item["id"]: item for item in SPEC["items"]}
NOW = datetime(2026, 12, 6, 12, tzinfo=timezone.utc)


def result(code: str, day: int, value: object = "negative", **changes: object) -> dict:
    """Create a confirmed synthetic result with explicit completion.

    :param code: result type
    :param day: gestational day of sampling
    :param value: actual result, including a valid negative result
    :param changes: additional metadata or invalid cases
    :return: synthetic observation
    """
    return {"result_id": f"result:{code}", "subject_id": "woman-demo", "episode_id": "preg-demo",
            "code": code, "observed_at": "2026-12-06T09:00:00+00:00", "ga_days_at_observation": day,
            "value": value, "performed": True, "confirmation": "confirmed", "quality": "valid", "status": "active", **changes}


def complete(item_id: str, rows: list[dict], start: int, end: int) -> bool:
    """Check one complete candidate occurrence.

    :param item_id: schedule item identifier
    :param rows: submitted results
    :param start: first valid day
    :param end: last valid day
    :return: whether evidence satisfies the exact window
    """
    return evidence_satisfies(ITEMS[item_id], rows, episode_id="preg-demo", subject_id="woman-demo",
                              start_day=start, end_day=end, as_of=NOW)


def test_all_58_photo_rows_and_original_76_items_have_exact_mapping() -> None:
    """Prevent accidental loss of the supplied checklist or the former clinical plan.

    :return: None
    """
    assert len(SPEC["photo_reconciliation"]) == 58
    assert len(ITEMS) == 89
    assert sum(identifier.startswith("kr288.") for identifier in ITEMS) == 76
    assert len(SPEC["legacy_module_migration"]) == 13
    assert len(SPEC["excluded_image_reference_tables"]) == 3


def test_machine_json_schema_validates_the_complete_yaml() -> None:
    """Verify the schema a deployment agent uses in addition to semantic checks.

    :return: None
    """
    path = Path(__file__).resolve().parents[1] / "knowledge/timeline.schema.json"
    schema = json.loads(path.read_text())
    Draft202012Validator.check_schema(schema)
    Draft202012Validator(schema).validate(SPEC)


@pytest.mark.parametrize("item_id,start,end", [
    ("kr288.us_t1", 77, 97), ("kr288.us_t2", 126, 146),
    ("kr288.us_t3", 238, 251), ("kr288.ogtt", 168, 196),
    ("kr288.gbs", 245, 259), ("kr288.doppler.3", 210, 237),
])
def test_source_windows_are_exact_days(item_id: str, start: int, end: int) -> None:
    """Avoid extending an entire final week or rounding a gestational decimal.

    :param item_id: schedule item
    :param start: exact lower boundary
    :param end: exact upper boundary
    :return: None
    """
    timing = ITEMS[item_id]["schedule"]
    assert (timing["start_day"], timing["end_day"]) == (start, end)
    assert timing["early_tolerance_days"] == timing["late_tolerance_days"] == 0


@pytest.mark.parametrize("value", ["20+7", "33.6", "33,6", "-1+0"])
def test_ambiguous_gestational_notation_is_rejected(value: str) -> None:
    """Keep weeks+days distinct from a decimal number.

    :param value: invalid gestational representation
    :return: None
    """
    with pytest.raises(ValueError):
        gestational_day(value)


@pytest.mark.parametrize("day,expected", [(76, False), (77, True), (97, True), (98, False)])
def test_t1_components_cannot_close_outside_11_plus_0_to_13_plus_6(day: int, expected: bool) -> None:
    """A result just outside the screening window remains outside it.

    :param day: sampling day
    :param expected: expected completion
    :return: None
    """
    rows = [result("proc.us_screening_t1", day), result("us.uterine_artery_pi", day, 1.2, unit="1")]
    assert complete("kr288.us_t1", rows, 77, 97) is expected


def test_composite_tsh_tpo_and_abo_rhd_require_both_results() -> None:
    """One member of a paired test must not close the whole requirement.

    :return: None
    """
    tsh = result("lab.tsh", 70, 2.0, unit="mIU/L")
    assert not complete("kr288.tsh_tpo", [tsh], 0, 100)
    assert complete("kr288.tsh_tpo", [tsh, result("lab.tpo_antibodies", 70, 5, unit="IU/mL")], 0, 100)
    assert not complete("kr288.abo_rh", [result("lab.rh_d", 70)], 0, 100)
    assert complete("kr288.abo_rh", [result("lab.rh_d", 70), result("lab.abo_group", 70, "A")], 0, 100)


def test_valid_negative_result_is_performed_and_false_completion_is_not() -> None:
    """Distinguish a negative laboratory result from a procedure that was not performed.

    :return: None
    """
    negative = result("lab.hiv_ag_ab", 70, False)
    assert complete("kr288.hiv.1", [negative], 0, 100)
    assert not complete("kr288.hiv.1", [negative | {"performed": False}], 0, 100)


def test_vital_signs_and_anthropometry_require_all_named_measurements() -> None:
    """Prevent a blood pressure or weight alone from closing a composite visit requirement.

    :return: None
    """
    for identifier in ("kr288.bp_pulse", "kr288.weight_height"):
        item = ITEMS[identifier]
        rows = [result(code, 70, 70, unit=item["evidence"]["unit_requirements"][code])
                for code in item["evidence"]["codes"]]
        assert not complete(identifier, rows[:-1], 70, 70)
        assert complete(identifier, rows, 70, 70)


@pytest.mark.parametrize("changes", [{"confirmation": "candidate"}, {"quality": "invalid"},
                                      {"episode_id": "other"}, {"subject_id": "other"},
                                      {"value": {}}, {"value": None}, {"status": "entered_in_error"},
                                      {"observed_at": "2026-12-07T09:00:00+00:00"},
                                      {"observed_at": "not-a-date"}, {"observed_at": None},
                                      {"status": None}])
def test_unusable_or_cross_patient_evidence_does_not_close_item(changes: dict) -> None:
    """Reject unsafe completion evidence.

    :param changes: invalid result properties
    :return: None
    """
    assert not complete("kr288.hiv.1", [result("lab.hiv_ag_ab", 70, **changes)], 0, 100)


def test_optional_nipt_and_local_ultrasound_are_not_routine() -> None:
    """The photograph cannot turn optional or ordered tests into universal obligations.

    :return: None
    """
    assert ITEMS["ru.nipt.offer"]["category"] == ITEMS["ru.nipt.test"]["category"] == "optional"
    assert ITEMS["local.us28_30"]["category"] == "local_order"
    assert preview_windows(ITEMS["local.us28_30"], episode_id="preg-demo") == []
    assert all(ITEMS[f"ru.ferritin.t{tri}"]["category"] == "indicated" for tri in (1, 2, 3))
    assert len({ITEMS[f"ru.ferritin.t{tri}"]["applies_if"]["fact"] for tri in (1, 2, 3)}) == 3


def test_cervical_length_repeat_requires_explicit_cadence_and_start() -> None:
    """Do not invent a weekly follow-up schedule from a 1–2 week range.

    :return: None
    """
    item = ITEMS["ru.cervical_length.serial"]
    assert preview_windows(item, episode_id="preg-demo") == []
    out = preview_windows(item, episode_id="preg-demo", clinician_plan={"start_day": 112, "end_day": 168, "interval_days": 14})
    assert [row["start_day"] for row in out] == [112, 126, 140, 154, 168]
    with pytest.raises(ValueError):
        preview_windows(item, episode_id="preg-demo", clinician_plan={"start_day": 112, "end_day": 168, "interval_days": 5})


def test_ctg_cadence_and_real_visit_occurrence_identity() -> None:
    """Create separate repeat occurrences and do not invent appointments.

    :return: None
    """
    out = preview_windows(ITEMS["kr288.ctg"], episode_id="preg-demo")
    assert [row["start_day"] for row in out] == [224, 238, 252, 266, 280]
    assert preview_windows(ITEMS["kr288.urine_protein"], episode_id="preg-demo") == []
    visits = preview_windows(ITEMS["kr288.urine_protein"], episode_id="preg-demo",
                             visit_days=[("visit-before", 153), ("visit-22", 154), ("visit-24", 168)])
    assert len(visits) == 2 and visits[0]["occurrence_id"] != visits[1]["occurrence_id"]


@pytest.mark.parametrize("values,expected", [
    ({}, None), ({"lab.rh_d": "positive"}, False),
    ({"lab.rh_d": "negative"}, True),
    ({"lab.rh_d": "negative", "partner.rh_d": "negative"}, False),
    ({"lab.rh_d": "negative", "lab.fetal_rhd": "negative"}, True),
    ({"lab.rh_d": "negative", "lab.fetal_rhd": "negative", "quality.fetal_rhd_valid": True}, False),
    ({"lab.rh_d": "negative", "partner.rh_d": "negative", "lab.fetal_rhd": "positive", "quality.fetal_rhd_valid": True}, None),
])
def test_rhd_unknown_and_unvalidated_fetal_results_do_not_suppress_control(values: dict, expected: bool | None) -> None:
    """Only a validated negative fetal result may suppress the corresponding RhD pathway.

    :param values: confirmed facts and assay quality
    :param expected: expected branch applicability
    :return: None
    """
    assert derive_rhd_control(values) is expected


def test_ogtt_requires_75g_venous_plasma_preparation_and_three_points() -> None:
    """Reject mismatched test methods instead of treating any glucose as a completed OGTT.

    :return: None
    """
    metadata = {"load_g": 75, "specimen_type": "venous_plasma", "preparation_valid": True,
                "measurement_timepoints": [0, 60, 120]}
    valid = result("lab.ogtt_75g", 175, {"g0": 4.5, "g60": 7.0, "g120": 5.2}, metadata=metadata)
    assert complete("kr288.ogtt", [valid], 168, 196)
    for change in [{"load_g": 50}, {"specimen_type": "capillary"}, {"preparation_valid": "true"},
                   {"measurement_timepoints": [0, 120]}]:
        assert not complete("kr288.ogtt", [valid | {"metadata": metadata | change}], 168, 196)


def test_biochemistry_cannot_mix_specimens_or_close_with_one_glucose() -> None:
    """Require the complete panel from a single valid sample.

    :return: None
    """
    item = ITEMS["kr288.biochem"]
    rows = [result(code, 70, 1, unit=item["evidence"]["unit_requirements"][code], specimen_id="one")
            for code in item["evidence"]["codes"]]
    assert complete(item["id"], rows, 0, 100)
    assert not complete(item["id"], rows[:-1], 0, 100)
    assert not complete(item["id"], rows[:-1] + [rows[-1] | {"specimen_id": "other"}], 0, 100)
    assert not complete(item["id"], [rows[-1]], 0, 100)


def test_quantity_units_and_boolean_report_metadata_are_strict() -> None:
    """A different measurement unit or string flag cannot become valid completion evidence.

    :return: None
    """
    row = result("us.cervical_length_mm", 130, 35, unit="mm")
    assert complete("ru.cervical_length.serial", [row], 126, 139)
    assert not complete("ru.cervical_length.serial", [row | {"unit": "cm"}], 126, 139)
    assert not complete("ru.cervical_length.serial", [row | {"value": float("nan")}], 126, 139)
    cbc = result("lab.cbc", 70, {"report_id": "cbc-1"}, metadata={"validated_complete_cbc_report": "false"})
    assert not complete("kr288.cbc.1", [cbc], 0, 100)


def test_unknown_applicability_stays_unknown_and_invalid_boolean_is_not_negative() -> None:
    """Do not erase unknown clinical eligibility.

    :return: None
    """
    node = {"not": {"fact": "diabetes", "eq": True}}
    assert evaluate_applicability(node, {}) is None
    assert evaluate_applicability(node, {"diabetes": False}) is True
    assert evaluate_applicability(node, {"diabetes": 0}) is None


@pytest.mark.parametrize("mutation", ["window", "source", "photo", "condition", "approval"])
def test_validator_rejects_broken_clinical_specification(mutation: str) -> None:
    """Protect a deployment agent from silent malformed specification input.

    :param mutation: intentional contract defect
    :return: None
    """
    spec = deepcopy(SPEC)
    if mutation == "window":
        next(row for row in spec["items"] if row["id"] == "kr288.us_t1")["schedule"]["end_day"] += 1
    elif mutation == "source":
        spec["items"][0]["source_refs"][0]["source"] = "missing"
    elif mutation == "photo":
        spec["photo_reconciliation"].pop()
    elif mutation == "condition":
        spec["items"][0]["applies_if"] = {"python": "arbitrary"}
    else:
        spec["clinical_activation_approved"] = True
    with pytest.raises(ValueError):
        validate_timeline_spec(spec)
