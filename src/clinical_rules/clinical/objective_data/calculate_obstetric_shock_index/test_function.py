"""Синтетические проверки calculate_obstetric_shock_index; запуск из корня проекта через pytest."""

import json
from pathlib import Path

import pytest

from src.clinical_rules.clinical.objective_data.calculate_obstetric_shock_index.function import calculate_obstetric_shock_index
from src.clinical_rules.common.case_checks import _check_case

_CASES = json.loads(Path(__file__).with_name("test_cases.json").read_text())["cases"]


@pytest.mark.parametrize("case", _CASES, ids=[case["id"] for case in _CASES])
def test_calculate_obstetric_shock_index(case):
    """Проверить ручные ожидания, границы и недопустимый ввод."""
    _check_case(calculate_obstetric_shock_index, case)
