"""Регрессии замечаний повторного аудита и привязка заключений к проверенным файлам."""

import hashlib
from importlib import import_module
import json
from pathlib import Path

import pytest

from src import clinical_rules as cr
from src.clinical_rules.forms import calculate_from_form, get_form, prepare_arguments

ROOT = Path(__file__).resolve().parents[3]
BASE = ROOT / "src/clinical_rules"
INDEX = json.loads((BASE / "clinical/index.json").read_text())["tools"]
AUDIT = json.loads((BASE / "evidence/deep_audit.json").read_text())
ARRAY_FORMS = [tool for tool in INDEX if get_form(tool["id"])["function"]["containers"]
               and any(container["type"] == "array"
                       for container in get_form(tool["id"])["function"]["containers"].values())]


def _answers(name):
    return json.loads((BASE / get_form(name)["example_path"]).read_text())["answers"]


@pytest.mark.parametrize("tool", INDEX, ids=[tool["id"] for tool in INDEX])
def test_individual_audit_matches_current_code_form_rules_and_materials(tool):
    folder = BASE / tool["path"]
    record = json.loads((folder / "audit.json").read_text())
    assert record == next(row for row in AUDIT["records"] if row["tool_id"] == tool["id"])
    assert record["review_type"] == "source_and_software_audit"
    assert record["verified_ru"] and record["source_anchor_ru"] and record["residual_limits_ru"]
    assert record["form_fields_reviewed"] == len(get_form(tool["id"])["fields"])
    assert record["russian_guidelines"] == get_form(tool["id"])["russian_guidelines"]
    assert record["software_clinical_approval"] is False
    assert record["independent_clinical_validation"] is False
    assert (folder / "AUDIT.md").exists()
    for path, expected in record["artefact_sha256"].items():
        assert hashlib.sha256((folder / path).read_bytes()).hexdigest() == expected
    for path, expected in record["shared_dependency_sha256"].items():
        assert hashlib.sha256((BASE / path).read_bytes()).hexdigest() == expected


@pytest.mark.parametrize("tool", ARRAY_FORMS, ids=[tool["id"] for tool in ARRAY_FORMS])
@pytest.mark.parametrize("binary_type", [bytearray, memoryview])
def test_binary_buffers_cannot_become_validated_patient_scores(tool, binary_type):
    form = get_form(tool["id"])
    arguments = prepare_arguments(tool["id"], _answers(tool["id"]))
    parameter, container = next((key, value) for key, value in form["function"]["containers"].items()
                                if value["type"] == "array")
    arguments[parameter] = binary_type(bytes(container["length"]))
    module, name = tool["function"].rsplit(".", 1)
    with pytest.raises(TypeError, match="список или кортеж"):
        getattr(import_module(module), name)(**arguments)


def test_id_migraine_retains_the_one_day_disability_condition():
    question = next(field for field in get_form("calculate_id_migraine")["fields"]
                    if field["id"] == "answers_03")
    assert "один день или более" in question["question"]


def test_pisq_first_item_uses_the_published_erratum_and_no_double_reversal():
    form = get_form("calculate_pisq12")
    assert form["fields"][0]["id"] == "sexually_active"
    item = next(field for field in form["fields"] if field["id"] == "item_scores_01")
    labels = {option["value"]: option["label"] for option in item["answer"]["options"]}
    assert labels[4] == "Ежедневно" and labels[0] == "Никогда"
    answers = _answers("calculate_pisq12")
    for key in answers:
        if key.startswith("item_scores_"):
            answers[key] = 4
    result = calculate_from_form("calculate_pisq12", answers)
    assert result.value == 48


def test_musa_known_indirect_does_not_hide_unassessed_direct_signs():
    signs = dict.fromkeys(cr.MUSA_DIRECT_SIGNS + cr.MUSA_INDIRECT_SIGNS, False)
    signs.update(globular_uterus=True, myometrial_cysts=None)
    result = cr.assess_musa_features(signs)
    assert result.category == "insufficient_data"
    assert "indirect:globular_uterus" in result.reasons
    assert result.missing == ("myometrial_cysts",)


@pytest.mark.parametrize("name", ["calculate_pedt", "calculate_epds", "calculate_pfdi20",
                                 "calculate_iciq_ui_sf", "calculate_pisq12"])
def test_noncanonical_archival_forms_are_labelled_and_not_presented_as_the_original_key(name):
    tool = next(row for row in INDEX if row["id"] == name)
    folder = BASE / tool["path"]
    materials = json.loads((folder / "materials.json").read_text())
    asset = next(asset for asset in materials["assets"]
                 if asset["role"] == "archived_site_form_with_known_discrepancy")
    assert asset["clinical_scoring_reference"] is False
    assert asset["path"] == "assets/archived_site_form.pdf"
    assert not (folder / "assets/original_form.pdf").exists()


def test_audit_keeps_unresolved_expert_and_language_constraints_visible():
    assert AUDIT["record_count"] == len(AUDIT["records"]) == 40
    assert len({row["tool_id"] for row in AUDIT["records"]}) == 40
    assert AUDIT["reviewed_by_licensed_clinician"] is False
    assert AUDIT["clinical_deployment_approved"] is False
    assert len(AUDIT["issues"]) == 15
    popq = next(row for row in AUDIT["records"] if row["tool_id"] == "classify_pop_q")
    assert popq["status"] == "restricted_pending_expert_protocol_resolution"


def test_exhaustive_report_is_bound_to_current_package_and_is_not_clinical_validation():
    report = json.loads((ROOT / "research/reports/clinical_deep_audit_checks_2026_11_03.json").read_text())
    assert report["passed"] and report["exhaustive_epds"]
    assert report["tool_count"] == 40 and report["form_count"] == 53
    assert report["form_checks"]["fields"] == 438
    assert report["independent_clinical_validation"] is False
    assert report["reference_checks_by_function"]["score_epds_response_positions"] >= 4**10
    for path, expected in report["code_sha256"].items():
        assert hashlib.sha256((ROOT / path).read_bytes()).hexdigest() == expected
    tool = ROOT / "tools/deep_audit_clinical_rules.py"
    assert hashlib.sha256(tool.read_bytes()).hexdigest() == report["tool_sha256"]


def test_threshold_mutation_report_has_no_surviving_sign_changes_and_current_inputs():
    report = json.loads((ROOT / "research/reports/clinical_threshold_mutations_2026_11_03.json").read_text())
    assert report["mutants"] == report["detected"] == 79
    assert not report["survivors"]
    assert report["source_files_modified"] is False
    for path, expected in report["input_sha256"].items():
        assert hashlib.sha256((ROOT / path).read_bytes()).hexdigest() == expected
    tool = ROOT / "tools/mutation_check_clinical_thresholds.py"
    assert hashlib.sha256(tool.read_bytes()).hexdigest() == report["tool_sha256"]
