"""Синтетические проверки assess_vte_risk; запуск из корня проекта через pytest."""

import json
from pathlib import Path

import pytest

from src.clinical_rules.clinical.mixed.assess_vte_risk.function import assess_vte_risk
from src.clinical_rules.common.case_checks import _check_case

_CASES = json.loads(Path(__file__).with_name("test_cases.json").read_text())["cases"]


@pytest.mark.parametrize("case", _CASES, ids=[case["id"] for case in _CASES])
def test_assess_vte_risk(case):
    """Проверить ручные ожидания, границы и недопустимый ввод."""
    _check_case(assess_vte_risk, case)
