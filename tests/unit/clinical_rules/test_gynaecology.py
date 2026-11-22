"""Согласованность измерений, анкет и неизменность исходного каталога."""

import hashlib
import json
from pathlib import Path

import pytest

from src import clinical_rules as cr
from src.clinical_rules import reference_only as archive


@pytest.mark.parametrize("aa,ba,c,ap,bp,tvl,d,expected", [
    (-3, -3, -8, -3, -3, 10, -9, 0),
    (-3, -2, -7, -3, -3, 10, -8, 1),
    (-1, -1, -7, -3, -3, 10, -8, 2),
    (1, 1, -7, -3, -3, 10, None, 2),
    (1, 1.01, -7, -3, -3, 10, -8, 3),
    (3, 7.99, -7, -3, -3, 10, -8, 3),
    (3, 8, -7, -3, -3, 10, -8, 4),
])
def test_popq_boundaries_include_tvl_minus_two_in_stage_four(aa, ba, c, ap, bp, tvl, d, expected):
    assert cr.classify_pop_q(aa, ba, c, ap, bp, tvl, d).value == expected


@pytest.mark.parametrize("args", [(-4, -3, -8, -3, -3, 10, -9),
    (-1, -2, -8, -3, -3, 10, -9), (-3, -3, -8, -3, -3, 10, -7),
    (-3, 11, -8, -3, -3, 10, -9)])
def test_popq_rejects_anatomically_inconsistent_or_out_of_range_points(args):
    with pytest.raises(cr.ClinicalInputError):
        cr.classify_pop_q(*args)


def test_visual_classifications_are_manual_and_validate_codes():
    assert archive.describe_ludwig_pattern("II-1") == "II-1"
    assert cr.describe_tanner_breast_stage(5).startswith("B5")
    assert "Гибридный" in cr.describe_figo_fibroid_type("2-5")
    assert "Пролапс отсутствует" in archive.describe_baden_walker_stage(0)
    with pytest.raises(cr.ClinicalInputError):
        archive.describe_ludwig_pattern("4")
    with pytest.raises(cr.ClinicalInputError):
        cr.describe_figo_fibroid_type("9")


def test_musa_indirect_signs_are_not_an_automatic_adenomyosis_diagnosis():
    signs = dict.fromkeys(cr.MUSA_DIRECT_SIGNS + cr.MUSA_INDIRECT_SIGNS, False)
    signs["globular_uterus"] = True
    assert cr.assess_musa_features(signs).category == "indirect_features_only"
    signs["myometrial_cysts"] = True
    assert cr.assess_musa_features(signs).category == "direct_features_present"
    signs["myometrial_cysts"] = None
    assert "myometrial_cysts" in cr.assess_musa_features(signs).missing


def test_ifcpc_transformation_zone_is_not_lesion_histology():
    assert cr.classify_ifcpc_transformation_zone("fully_visible", endocervical_component=False) == 1
    assert cr.classify_ifcpc_transformation_zone("fully_visible", endocervical_component=True) == 2
    assert cr.classify_ifcpc_transformation_zone("partly_visible", endocervical_component=True) == 3
    with pytest.raises(cr.ClinicalInputError):
        cr.classify_ifcpc_transformation_zone("not_visible", endocervical_component=False)


def test_hmb_positive_survives_missing_answers():
    result = archive.screen_heavy_menstrual_bleeding([True, None, False, False, False, False])
    assert result.category == "clinical_review" and result.value is None and result.missing
    assert archive.screen_heavy_menstrual_bleeding([None] * 6).category == "insufficient_data"


def test_pmdd_requires_timing_function_and_prospective_confirmation():
    symptoms = dict.fromkeys(archive.PMDD_SYMPTOMS, False)
    for name in archive.PMDD_SYMPTOMS[:5]:
        symptoms[name] = True
    context = dict(cyclical_pattern_confirmed=True, functional_impairment=True,
                   prospective_two_cycles=False, other_causes_excluded=True)
    assert archive.assess_pmdd_symptoms(symptoms, **context).category == "symptom_threshold_only"
    context["prospective_two_cycles"] = True
    assert archive.assess_pmdd_symptoms(symptoms, **context).category == "criteria_for_clinical_confirmation"
    context["other_causes_excluded"] = None
    assert archive.assess_pmdd_symptoms(symptoms, **context).category == "insufficient_data"


@pytest.mark.parametrize("method,count", [("copper_iud", 11), ("lng_ius", 14), ("progestin_implant", 10),
    ("progestin_pill", 10), ("progestin_injection", 11), ("combined_hormonal", 27)])
def test_all_contraception_forms_are_preserved_without_automatic_eligibility(method, count):
    questions = archive.get_contraception_questions(method)
    assert len(questions) == count
    answers = dict.fromkeys(questions, False)
    if method == "combined_hormonal":
        answers.update(q04="never_smoked", q06="never_used")
    assert archive.screen_contraception_checklist(method, answers).category == "completed_requires_mec_review"
    answers["q01"] = True
    assert archive.screen_contraception_checklist(method, answers).category == "clinical_review"
    answers["q02"] = None
    assert archive.screen_contraception_checklist(method, answers).missing == ("q02",)


def test_contraception_mixed_answer_types_are_checked():
    questions = archive.get_contraception_questions("combined_hormonal")
    answers = dict.fromkeys(questions, False)
    answers.update(q03=True, q04=None, q06="no")
    result = archive.screen_contraception_checklist("combined_hormonal", answers)
    assert "q03" in result.reasons and "q04" not in result.missing
    answers["q04"] = "never_smoked"
    with pytest.raises(cr.ClinicalInputError):
        archive.screen_contraception_checklist("combined_hormonal", answers)


def test_all_34_fomin_sections_and_their_downloaded_assets_are_present():
    tools = archive.list_fomin_tools()
    assert len(tools) == 34
    assert len({tool["id"] for tool in tools}) == 34
    root = Path(__file__).resolve().parents[3]
    for tool in tools:
        reference = archive.get_fomin_reference(tool["id"])
        assert reference["text"]
        for asset in reference["local_assets"]:
            assert (root / asset).is_file(), asset
        assert reference["clinical_use_approved"] is False
    with pytest.raises(cr.ClinicalInputError):
        archive.get_fomin_reference("../secrets")


def test_catalog_returns_separate_objects():
    first = archive.get_fomin_reference("bmi")
    first["text"].clear()
    assert archive.get_fomin_reference("bmi")["text"]


@pytest.mark.parametrize("tool_id", ["caro", "homa", "quicki", "qol", "pelvis-pain"])
def test_unrouted_components_do_not_invent_published_page_urls(tool_id):
    reference = archive.get_fomin_reference(tool_id)
    assert reference["route"] is None
    assert reference["source_url"].endswith("/assets/js/app.js")
    root = Path(__file__).resolve().parents[3]
    for asset in reference["local_assets"]:
        assert (root / asset).is_file()


def test_source_registry_and_coverage_are_traceable():
    root = Path(__file__).resolve().parents[3]
    registry = json.loads((root / "src/clinical_rules/evidence/sources.json").read_text())
    for source_id, record in registry.items():
        assert cr.get_clinical_source(source_id)["url"] == record["url"]
        if record["local_path"]:
            assert hashlib.sha256((root / record["local_path"]).read_bytes()).hexdigest() == record["sha256"]
    coverage = json.loads((root / "src/clinical_rules/evidence/coverage.json").read_text())
    assert {entry["id"] for entry in coverage} == {entry["id"] for entry in archive.list_fomin_tools()}
    for entry in coverage:
        for function in entry["python_api"]:
            from importlib import import_module
            module, name = function.rsplit(".", 1)
            assert callable(getattr(import_module(module), name))


def test_download_manifest_checksums_and_pdf_signatures():
    root = Path(__file__).resolve().parents[3]
    records = json.loads((root / "research/sources/clinical_rules/manifest.json").read_text())
    assert records
    for record in records:
        if record["status"] != "downloaded":
            continue
        body = (root / record["path"]).read_bytes()
        assert len(body) == record["bytes"]
        assert hashlib.sha256(body).hexdigest() == record["sha256"]
        if record["path"].endswith(".pdf"):
            assert body.startswith(b"%PDF-")
