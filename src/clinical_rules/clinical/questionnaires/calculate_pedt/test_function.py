"""Синтетические проверки calculate_pedt; запуск из корня проекта через pytest."""

import json
from pathlib import Path

import pytest

from src.clinical_rules.clinical.questionnaires.calculate_pedt.function import calculate_pedt
from src.clinical_rules.common.case_checks import _check_case

_CASES = json.loads(Path(__file__).with_name("test_cases.json").read_text())["cases"]


@pytest.mark.parametrize("case", _CASES, ids=[case["id"] for case in _CASES])
def test_calculate_pedt(case):
    """Проверить ручные ожидания, границы и недопустимый ввод."""
    _check_case(calculate_pedt, case)
