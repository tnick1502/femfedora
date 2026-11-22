"""Защита границ применения после медицинского разбора источников."""

import ast
from collections import Counter
from importlib import import_module
import inspect
import json
from pathlib import Path

import pytest

from src import clinical_rules as cr
from src.clinical_rules import clinical, reference_only, restricted

ROOT = Path(__file__).resolve().parents[3]
BASE = ROOT / "src/clinical_rules"
AUDIT = json.loads((BASE / "evidence/clinical_audit.json").read_text())


def test_every_original_public_function_has_exactly_one_review_disposition():
    original = json.loads((BASE / "evidence/original_api.json").read_text())
    records = AUDIT["records"]
    assert len(records) == len(original) == 56
    assert {record["api"] for record in records} == set(original)
    assert dict(Counter(record["disposition"] for record in records)) == AUDIT["counts"]
    assert AUDIT["clinical_deployment_approved"] is False
    assert AUDIT["reviewed_by_licensed_clinician"] is False


def test_primary_sources_and_input_contracts_are_available_for_every_clinical_function():
    audited = {row["api"] for row in AUDIT["records"] if row["disposition"] == "clinical"}
    exported = {name for name in clinical.__all__ if inspect.isfunction(getattr(clinical, name))}
    assert exported == audited
    assert len(exported) == 40
    for row in AUDIT["records"]:
        assert row["source_ids"] and row["limits"]
        for source_id in row["source_ids"]:
            assert cr.get_clinical_source(source_id)["checked_on"] == AUDIT["review_date"]
        if row["canonical_api"]:
            module, name = row["canonical_api"].rsplit(".", 1)
            function = getattr(import_module(module), name)
            assert str(inspect.signature(function)) == row["signature"]
            assert row["input_contract"]
        assert row["clinical_approval"] is False
        assert row["independent_implementation_clinical_validation"] is False


def test_no_public_calculator_has_multiple_implementations_or_legacy_module_wrappers():
    definitions = []
    for path in BASE.rglob("*.py"):
        for node in ast.parse(path.read_text()).body:
            if isinstance(node, ast.FunctionDef) and not node.name.startswith("_"):
                definitions.append(node.name)
    assert all(count == 1 for count in Counter(definitions).values())
    for name in ("calculators", "scales", "pregnancy", "gynaecology", "risk_rules", "references"):
        assert not (BASE / f"{name}.py").exists()


@pytest.mark.parametrize("name", [
    "calculate_fomin_mief", "calculate_krips", "calculate_fomin_bleeding_index",
])
def test_removed_algorithms_cannot_be_called_from_any_supported_group(name):
    for module in (cr, clinical, restricted, reference_only):
        assert not hasattr(module, name)


@pytest.mark.parametrize("name", [
    "calculate_homa_ir", "calculate_caro_index", "calculate_quicki", "calculate_roma_percent",
    "assess_pmdd_symptoms", "screen_heavy_menstrual_bleeding", "screen_contraception_checklist",
])
def test_restricted_and_archival_tools_are_not_in_default_clinical_imports(name):
    assert not hasattr(cr, name)
    assert not hasattr(clinical, name)


def test_input_groups_distinguish_patient_answers_from_lab_results_and_expert_examination():
    assert cr.calculate_pain_nrs.__module__.endswith("questionnaires.calculate_pain_nrs.function")
    assert cr.calculate_ferriman_gallwey.__module__.endswith("objective_data.calculate_ferriman_gallwey.function")
    assert cr.assess_ogtt_75g.__module__.endswith("objective_data.assess_ogtt_75g.function")
    assert cr.calculate_rmi_i.__module__.endswith("mixed.calculate_rmi_i.function")
    assert cr.assess_vte_risk.__module__.endswith("mixed.assess_vte_risk.function")
    assert AUDIT["clinical_input_groups"] == {"questionnaires": 14, "objective_data": 18, "mixed": 8}


@pytest.mark.parametrize("values", [
    [1, 0, 1, 1, 1], [1, 1, 0, 1, 1], [1, 1, 1, 0, 1], [1, 1, 1, 1, 0],
])
def test_shim_absent_activity_is_never_classified_as_severe_dysfunction(values):
    result = cr.calculate_shim(values, sexual_activity_assessable=True)
    assert result.category == "insufficient_activity_for_interpretation"
    assert result.value == 4


def test_shim_confidence_item_has_no_zero_option():
    with pytest.raises(cr.ClinicalInputError):
        cr.calculate_shim([0, 1, 1, 1, 1], sexual_activity_assessable=True)


def test_nice_singleton_rule_does_not_reassure_in_multiple_pregnancy():
    result = cr.assess_suspected_preterm_labour_nice(
        210, 40, None, symptomatic=True, membranes_intact=True,
        test_quality_valid=True, singleton_pregnancy=False,
    )
    assert result.category == "not_applicable"


@pytest.mark.parametrize("api,arguments", [
    (cr.assess_preeclampsia_history, dict(
        age_years=30, bmi_at_booking=24,
        factors=dict.fromkeys(cr.PREECLAMPSIA_HISTORY_FACTORS, False),
    )),
    (cr.assess_vte_risk, dict(
        age_years=30, bmi_at_booking=24, parity=0, previous_vte="none",
        thrombophilia="none", delivery_mode="undelivered", gestational_age_days=140,
        phase="antenatal", postpartum_days=None, factors=dict.fromkeys(cr.VTE_FACTORS, False),
    )),
])
def test_site_snapshot_protocols_are_not_executable_clinical_protocols(api, arguments):
    with pytest.raises(cr.ClinicalInputError, match="protocol"):
        api(**arguments, protocol="fomin_snapshot_2026")
