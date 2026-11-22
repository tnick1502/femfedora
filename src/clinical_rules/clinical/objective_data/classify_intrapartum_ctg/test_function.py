"""Синтетические проверки classify_intrapartum_ctg; запуск из корня проекта через pytest."""

import json
from pathlib import Path

import pytest

from src.clinical_rules.clinical.objective_data.classify_intrapartum_ctg.function import classify_intrapartum_ctg
from src.clinical_rules.common.case_checks import _check_case

_CASES = json.loads(Path(__file__).with_name("test_cases.json").read_text())["cases"]


@pytest.mark.parametrize("case", _CASES, ids=[case["id"] for case in _CASES])
def test_classify_intrapartum_ctg(case):
    """Проверить ручные ожидания, границы и недопустимый ввод."""
    _check_case(classify_intrapartum_ctg, case)
