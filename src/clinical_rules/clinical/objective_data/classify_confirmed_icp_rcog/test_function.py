"""Синтетические проверки classify_confirmed_icp_rcog; запуск из корня проекта через pytest."""

import json
from pathlib import Path

import pytest

from src.clinical_rules.clinical.objective_data.classify_confirmed_icp_rcog.function import classify_confirmed_icp_rcog
from src.clinical_rules.common.case_checks import _check_case

_CASES = json.loads(Path(__file__).with_name("test_cases.json").read_text())["cases"]


@pytest.mark.parametrize("case", _CASES, ids=[case["id"] for case in _CASES])
def test_classify_confirmed_icp_rcog(case):
    """Проверить ручные ожидания, границы и недопустимый ввод."""
    _check_case(classify_confirmed_icp_rcog, case)
