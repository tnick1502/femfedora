"""Синтетические проверки calculate_pisq12; запуск из корня проекта через pytest."""

import json
from pathlib import Path

import pytest

from src.clinical_rules.clinical.questionnaires.calculate_pisq12.function import calculate_pisq12
from src.clinical_rules.common.case_checks import _check_case

_CASES = json.loads(Path(__file__).with_name("test_cases.json").read_text())["cases"]


@pytest.mark.parametrize("case", _CASES, ids=[case["id"] for case in _CASES])
def test_calculate_pisq12(case):
    """Проверить ручные ожидания, границы и недопустимый ввод."""
    _check_case(calculate_pisq12, case)
