"""Синтетические проверки assess_ogtt_75g; запуск из корня проекта через pytest."""

import json
from pathlib import Path

import pytest

from src.clinical_rules.clinical.objective_data.assess_ogtt_75g.function import assess_ogtt_75g
from src.clinical_rules.common.case_checks import _check_case

_CASES = json.loads(Path(__file__).with_name("test_cases.json").read_text())["cases"]


@pytest.mark.parametrize("case", _CASES, ids=[case["id"] for case in _CASES])
def test_assess_ogtt_75g(case):
    """Проверить ручные ожидания, границы и недопустимый ввод."""
    _check_case(assess_ogtt_75g, case)
