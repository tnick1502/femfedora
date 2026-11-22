"""Синтетические проверки calculate_urine_protein_creatinine_ratio; запуск из корня проекта через pytest."""

import json
from pathlib import Path

import pytest

from src.clinical_rules.clinical.objective_data.calculate_urine_protein_creatinine_ratio.function import calculate_urine_protein_creatinine_ratio
from src.clinical_rules.common.case_checks import _check_case

_CASES = json.loads(Path(__file__).with_name("test_cases.json").read_text())["cases"]


@pytest.mark.parametrize("case", _CASES, ids=[case["id"] for case in _CASES])
def test_calculate_urine_protein_creatinine_ratio(case):
    """Проверить ручные ожидания, границы и недопустимый ввод."""
    _check_case(calculate_urine_protein_creatinine_ratio, case)
