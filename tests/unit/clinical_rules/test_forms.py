"""Проверки готовности русских форм и границ их медицинской применимости."""

from datetime import date
import json
import math
from pathlib import Path

from jsonschema import Draft202012Validator
import pytest

from src import clinical_rules as cr
from src.clinical_rules import russian_guidelines
from src.clinical_rules.forms import calculate_from_form, get_form, list_forms, prepare_arguments

ROOT = Path(__file__).resolve().parents[3]
BASE = ROOT / "src/clinical_rules"
FORM_IDS = [record["id"] for record in list_forms()]


def example(form_id):
    payload = json.loads((BASE / get_form(form_id)["example_path"]).read_text())
    assert payload["synthetic_example_only"] is True
    return payload["answers"]


@pytest.mark.parametrize("form_id", FORM_IDS)
def test_every_existing_function_has_a_schema_valid_executable_form_and_synthetic_example(form_id):
    form = get_form(form_id)
    schema = json.loads((BASE / "forms/schema.json").read_text())
    Draft202012Validator(schema).validate(form)
    field_ids = [field["id"] for field in form["fields"]]
    assert len(field_ids) == len(set(field_ids))
    assert all(any("А" <= char <= "я" for char in field["question"]) for field in form["fields"])
    arguments = prepare_arguments(form_id, example(form_id))
    assert isinstance(arguments, dict)
    calculate_from_form(form_id, example(form_id))


def test_index_covers_all_53_existing_functions_without_copying_questionnaire_files():
    audit = json.loads((BASE / "evidence/clinical_audit.json").read_text())
    active = {row["api"] for row in audit["records"] if row["disposition"] != "removed"}
    records = list_forms()
    assert len(records) == len(active) == 53
    assert {row["id"] for row in records} == active
    paths = [row["path"] for row in records]
    assert len(paths) == len(set(paths))
    assert {path.resolve() for path in BASE.rglob("*.yaml") if path.name != "results.yaml"} == {(BASE / path).resolve() for path in paths}


def test_russian_namespace_matches_reviewed_selection_and_reuses_original_functions():
    registry = json.loads((BASE / "evidence/russian_guidelines.json").read_text())
    selected = {row["api"] for row in registry["records"] if row["included"]}
    assert len(selected) == 16
    assert set(russian_guidelines.__all__) == selected
    assert {row["id"] for row in list_forms(russian_only=True)} == selected
    for row in registry["records"]:
        for source_id in row["source_ids"]:
            assert cr.get_clinical_source(source_id)["local_path"]
        if row["included"]:
            function = getattr(russian_guidelines, row["api"])
            assert function.__module__.startswith("src.clinical_rules.")
            assert ".russian_guidelines." not in function.__module__
            assert get_form(row["api"])["function"]["fixed_arguments"] == row["fixed_arguments"]
            assert row["pdf_pages"] and row["section"]
            assert row["software_clinical_approval"] is False


@pytest.mark.parametrize("name", [
    "classify_pop_q", "classify_confirmed_icp_rcog", "assess_ogtt_75g",
    "calculate_urine_protein_creatinine_ratio", "assess_preeclampsia_history",
])
def test_documented_protocol_or_analyte_mismatches_are_not_presented_as_russian_implementations(name):
    assert not hasattr(russian_guidelines, name)
    assert get_form(name)["russian_guidelines"]["included"] is False


@pytest.mark.parametrize("total,category", [
    (9, "below_screening_threshold"), (10, "further_assessment"),
    (12, "further_assessment"), (13, "further_assessment"),
])
def test_russian_epds_uses_ten_points_without_changing_cope_default(total, category):
    values = [0] * 10
    for index in range(total):
        values[index // 3] += 1
    result = cr.calculate_epds(values, protocol="ru_postpartum_2024")
    assert result.category == category
    assert result.source_ids == ("ru_postpartum_care_2024", "cope_epds")
    assert cr.calculate_epds(values).category == (
        "further_assessment" if total >= 13 else "below_screening_threshold"
    )


def test_epds_form_preserves_urgent_item_with_missing_answers():
    answers = example("calculate_epds")
    answers["item_scores_01"] = None
    answers["item_scores_10"] = 1
    result = calculate_from_form("calculate_epds", answers)
    assert result.value is None and result.urgent
    assert result.category == "immediate_assessment"
    assert get_form("calculate_epds")["fields"][9]["answer"]["options"][0]["label"] == "Никогда"


@pytest.mark.parametrize("submitted", [2, {"value": 2, "unit": "ng/mL"},
    {"value": 2, "unit": "nmol/L", "note": "лишний ключ"},
    {"value": None, "unit": "nmol/L"}])
def test_laboratory_answers_require_explicit_matching_units(submitted):
    answers = example("calculate_free_androgen_index")
    answers["testosterone_nmol_l"] = submitted
    with pytest.raises(cr.ClinicalInputError):
        calculate_from_form("calculate_free_androgen_index", answers)


@pytest.mark.parametrize("submitted", [True, "2", math.nan, math.inf, -1, 10**1000])
def test_laboratory_values_reject_coercion_nonfinite_and_out_of_contract_values(submitted):
    answers = example("calculate_free_androgen_index")
    answers["testosterone_nmol_l"] = {"value": submitted, "unit": "nmol/L"}
    with pytest.raises((TypeError, cr.ClinicalInputError)):
        calculate_from_form("calculate_free_androgen_index", answers)


def test_all_laboratory_fields_have_russian_labels_specimen_and_explicit_units():
    found = 0
    for form_id in FORM_IDS:
        for field in get_form(form_id)["fields"]:
            if field["data_kind"] != "laboratory_analysis":
                continue
            found += 1
            assert field["analysis"]["is_laboratory_test"] is True
            assert field["analysis"]["specimen_ru"]
            assert field["unit"]["code"] and field["unit"]["label"]
            assert field["submission_format"] == "quantity"
            assert field["range_kind"] == "software_input_range_not_reference_interval"
    assert found >= 20


def test_russian_vte_form_pins_ru_version_and_rejects_protocol_injection():
    answers = example("assess_vte_risk")
    answers["bmi_at_booking"] = 50
    assert calculate_from_form("assess_vte_risk", answers).value == 2
    assert prepare_arguments("assess_vte_risk", answers)["protocol"] == "ru_vte_2025"
    answers["protocol"] = "rcog_2026"
    with pytest.raises(cr.ClinicalInputError, match="Неизвестные"):
        prepare_arguments("assess_vte_risk", answers)


def test_hidden_postpartum_fields_do_not_accept_antenatal_delivery_data():
    answers = example("assess_vte_risk")
    assert prepare_arguments("assess_vte_risk", answers)["postpartum_days"] is None
    answers["postpartum_days"] = 3
    with pytest.raises(cr.ClinicalInputError, match="не относится"):
        prepare_arguments("assess_vte_risk", answers)


def test_explicit_missing_is_different_from_omitted_answer():
    answers = example("calculate_epds")
    del answers["item_scores_01"]
    with pytest.raises(cr.ClinicalInputError, match="явный ответ"):
        prepare_arguments("calculate_epds", answers)
    answers["item_scores_01"] = None
    assert calculate_from_form("calculate_epds", answers).category == "insufficient_data"


def test_shim_form_allows_absent_activity_in_items_two_to_five_but_not_confidence_item():
    answers = example("calculate_shim")
    answers["item_scores_02"] = 0
    assert calculate_from_form("calculate_shim", answers).category == "insufficient_activity_for_interpretation"
    answers["item_scores_01"] = 0
    with pytest.raises(cr.ClinicalInputError):
        calculate_from_form("calculate_shim", answers)


def test_inactive_pisq_form_does_not_require_inapplicable_sexual_questions():
    result = calculate_from_form("calculate_pisq12", {"sexually_active": False})
    assert result.value is None and result.category == "not_applicable"


def test_pfdi_global_item_numbers_and_bindings_do_not_mix_subscales():
    form = get_form("calculate_pfdi20")
    assert [field["original_item_number"] for field in form["fields"]] == list(range(1, 21))
    answers = example("calculate_pfdi20")
    answers["cradi8_01"] = 4
    arguments = prepare_arguments("calculate_pfdi20", answers)
    assert arguments["cradi8"][0] == 4 and arguments["popdi6"][0] == 0


def test_bp_and_single_test_cross_field_rules_are_enforced_before_calculation():
    answers = example("calculate_mean_arterial_pressure")
    answers.update(systolic_mmhg=100, diastolic_mmhg=100)
    with pytest.raises(cr.ClinicalInputError, match="выше диастолического"):
        prepare_arguments("calculate_mean_arterial_pressure", answers)
    answers = example("assess_suspected_preterm_labour_nice")
    answers["fetal_fibronectin_ng_ml"] = {"value": 10, "unit": "ng/mL"}
    with pytest.raises(cr.ClinicalInputError, match="только один"):
        prepare_arguments("assess_suspected_preterm_labour_nice", answers)


def test_dates_are_converted_explicitly_and_empty_source_reference_is_rejected():
    arguments = prepare_arguments("calculate_due_date", example("calculate_due_date"))
    assert type(arguments["reference_date"]) is date
    answers = example("assess_fetal_growth_ru")
    answers["reference_standard"] = "   "
    with pytest.raises(cr.ClinicalInputError):
        prepare_arguments("assess_fetal_growth_ru", answers)


def test_unknown_forms_cannot_be_used_as_paths_and_loaded_forms_are_independent():
    with pytest.raises(cr.ClinicalInputError):
        get_form("../../private")
    form = get_form("calculate_bmi")
    form["fields"].clear()
    assert get_form("calculate_bmi")["fields"]
