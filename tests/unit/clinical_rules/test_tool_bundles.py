"""Полнота 40 комплектов и ручные примеры после переноса единственных реализаций."""

import ast
import hashlib
from importlib import import_module
import json
from pathlib import Path
import xml.etree.ElementTree as ET

from jsonschema import Draft202012Validator
import pytest
import yaml

from src import clinical_rules as cr
from src.clinical_rules.common.case_checks import _check_case
from src.clinical_rules.forms import get_form

ROOT = Path(__file__).resolve().parents[3]
BASE = ROOT / "src/clinical_rules"
INDEX = json.loads((BASE / "clinical/index.json").read_text())
TOOLS = INDEX["tools"]
CASES = [
    (tool, case)
    for tool in TOOLS
    for case in json.loads((BASE / tool["path"] / "test_cases.json").read_text())["cases"]
]


def test_catalog_has_forty_unique_canonical_tool_folders_and_preserves_groups():
    assert INDEX["tool_count"] == len(TOOLS) == 40
    assert len({tool["id"] for tool in TOOLS}) == 40
    assert len({tool["path"] for tool in TOOLS}) == 40
    for group, count in {"questionnaires": 14, "objective_data": 18, "mixed": 8}.items():
        assert sum(tool["group"] == group for tool in TOOLS) == count
    assert sum(tool["russian_guidelines"] for tool in TOOLS) == 15


@pytest.mark.parametrize("tool", TOOLS, ids=[tool["id"] for tool in TOOLS])
def test_tool_bundle_has_code_one_form_complete_results_sources_examples_and_visual(tool):
    folder = BASE / tool["path"]
    required = {
        "__init__.py", "function.py", "form.yaml", "results.yaml", "README.md",
        "example_answers.json", "example_result.json", "test_cases.json", "test_function.py",
        "materials.json", "assets/guide.svg",
    }
    assert all((folder / filename).is_file() for filename in required)
    definitions = [node.name for node in ast.parse((folder / "function.py").read_text()).body
                   if isinstance(node, ast.FunctionDef) and not node.name.startswith("_")]
    assert definitions == [tool["id"]]
    module, name = tool["function"].rsplit(".", 1)
    assert getattr(import_module(module), name) is getattr(cr, name)
    assert get_form(name)["function"]["import_path"] == tool["function"]
    assert (folder / "form.yaml").resolve() == (BASE / tool["form_path"]).resolve()
    rules = yaml.safe_load((folder / "results.yaml").read_text())
    schema = json.loads((BASE / "clinical/results.schema.json").read_text())
    Draft202012Validator(schema).validate(rules)
    assert rules["tool_id"] == name
    assert rules["formula_ru"] and rules["unit_ru"] and rules["missing_data_ru"]
    assert rules["execution_owner"] == "function.py"
    assert rules["software_clinical_approval"] is False
    assert rules["documentation_is_not_executable_rule_engine"] is True
    assert all(row["condition_ru"] and row["code"] and row["conclusion_ru"] for row in rules["rules"])
    manual = json.loads((folder / "test_cases.json").read_text())
    assert len(manual["cases"]) == tool["case_count"]
    assert any("raises" in case for case in manual["cases"])
    assert manual["independent_clinical_validation"] is False
    categories = {case["expected"]["category"] for case in manual["cases"]
                  if isinstance(case.get("expected"), dict) and "category" in case["expected"]}
    assert categories <= {rule["code"] for rule in rules["rules"]}
    if rules["codes_match_returned_category"]:
        assert categories == {rule["code"] for rule in rules["rules"]}
        for case in manual["cases"]:
            if isinstance(case.get("expected"), dict) and "urgent" in case["expected"]:
                rule = next(rule for rule in rules["rules"]
                            if rule["code"] == case["expected"]["category"])
                assert rule["urgent"] is case["expected"]["urgent"]
    example = json.loads((folder / "example_result.json").read_text())
    assert example["synthetic_example_only"] is True
    _check_case(getattr(cr, name), {"arguments": example["arguments"], "expected": example["result"]})
    materials = json.loads((folder / "materials.json").read_text())
    assert len(materials["assets"]) == tool["asset_count"]
    for asset in materials["assets"]:
        path = (folder / asset["path"]).resolve()
        assert path.is_relative_to(folder.resolve())
        assert hashlib.sha256(path.read_bytes()).hexdigest() == asset["sha256"]
    known_sources = json.loads((BASE / "evidence/sources.json").read_text())
    for asset in materials["assets"]:
        if asset.get("source_id"):
            assert asset["source_id"] in known_sources
    for source in materials["sources"]:
        assert source["id"] in known_sources
        if source["relative_archive_path"]:
            path = (folder / source["relative_archive_path"]).resolve()
            assert path == (ROOT / source["local_path"]).resolve()
            assert hashlib.sha256(path.read_bytes()).hexdigest() == source["sha256"]
    diagram = ET.parse(folder / "assets/guide.svg").getroot()
    height = float(diagram.attrib["height"])
    for element in diagram.iter():
        if element.tag.endswith("text"):
            assert 0 < float(element.attrib["y"]) < height


@pytest.mark.parametrize("tool,case", CASES, ids=[tool["id"] + ":" + case["id"] for tool, case in CASES])
def test_manual_tool_case_matches_documented_arithmetic_boundaries_or_error(tool, case):
    _check_case(getattr(cr, tool["id"]), case)


def test_visual_scales_include_real_atlases_and_faces_are_not_fabricated():
    by_id = {tool["id"]: BASE / tool["path"] for tool in TOOLS}
    mfg = json.loads((by_id["calculate_ferriman_gallwey"] / "materials.json").read_text())
    atlas = next(asset for asset in mfg["assets"] if asset["role"] == "guideline_atlas")
    assert atlas["pdf_page_1_based"] == 63 and atlas["printed_page"] == "64"
    assert sum(asset["role"] == "site_atlas" for asset in mfg["assets"]) == 36
    for name in ("describe_tanner_breast_stage", "describe_figo_fibroid_type", "assess_musa_features"):
        assert (by_id[name] / "assets/atlas.html").exists()
    faces = json.loads((by_id["calculate_wong_baker"] / "materials.json").read_text())
    assert faces["original_scale_access_url"] == "https://wongbakerfaces.org/"
    assert all(asset["role"] == "explanatory_diagram_not_validated_scale" for asset in faces["assets"])
