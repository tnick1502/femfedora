"""Синтетические проверки score_epds_response_positions; запуск из корня проекта через pytest."""

import json
from pathlib import Path

import pytest

from src.clinical_rules.clinical.questionnaires.score_epds_response_positions.function import score_epds_response_positions
from src.clinical_rules.common.case_checks import _check_case

_CASES = json.loads(Path(__file__).with_name("test_cases.json").read_text())["cases"]


@pytest.mark.parametrize("case", _CASES, ids=[case["id"] for case in _CASES])
def test_score_epds_response_positions(case):
    """Проверить ручные ожидания, границы и недопустимый ввод."""
    _check_case(score_epds_response_positions, case)
