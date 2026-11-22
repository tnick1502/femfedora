"""Синтетические проверки calculate_rmi_i; запуск из корня проекта через pytest."""

import json
from pathlib import Path

import pytest

from src.clinical_rules.clinical.mixed.calculate_rmi_i.function import calculate_rmi_i
from src.clinical_rules.common.case_checks import _check_case

_CASES = json.loads(Path(__file__).with_name("test_cases.json").read_text())["cases"]


@pytest.mark.parametrize("case", _CASES, ids=[case["id"] for case in _CASES])
def test_calculate_rmi_i(case):
    """Проверить ручные ожидания, границы и недопустимый ввод."""
    _check_case(calculate_rmi_i, case)
