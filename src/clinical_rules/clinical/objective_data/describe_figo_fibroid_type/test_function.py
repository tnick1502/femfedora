"""Синтетические проверки describe_figo_fibroid_type; запуск из корня проекта через pytest."""

import json
from pathlib import Path

import pytest

from src.clinical_rules.clinical.objective_data.describe_figo_fibroid_type.function import describe_figo_fibroid_type
from src.clinical_rules.common.case_checks import _check_case

_CASES = json.loads(Path(__file__).with_name("test_cases.json").read_text())["cases"]


@pytest.mark.parametrize("case", _CASES, ids=[case["id"] for case in _CASES])
def test_describe_figo_fibroid_type(case):
    """Проверить ручные ожидания, границы и недопустимый ввод."""
    _check_case(describe_figo_fibroid_type, case)
