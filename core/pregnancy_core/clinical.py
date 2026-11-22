"""Мост к библиотеке калькуляторов src/clinical_rules (формы + функции).

Ядро не дублирует пороги и шкалы: оно собирает ответы формы из состояния и вызывает
forms.runtime.calculate_from_form. Путь к репозиторию — FEMCORE_RULES_ROOT (по умолчанию core/..).
"""

from __future__ import annotations

import os
import sys
from functools import lru_cache
from pathlib import Path


@lru_cache(maxsize=1)
def lib():
    root = os.environ.get("FEMCORE_RULES_ROOT") or str(Path(__file__).resolve().parents[2])
    if root not in sys.path:
        sys.path.insert(0, root)
    from src.clinical_rules.common.validation import ClinicalInputError
    from src.clinical_rules.forms import runtime
    return runtime, ClinicalInputError


def get_form(form_id: str) -> dict:
    return lib()[0].get_form(form_id)


def check_answers(form_id: str, answers: dict) -> None:
    """Проверка анкеты при приёме: та же, что перед расчётом (типы, единицы, явный null, правила формы)."""
    runtime, _ = lib()
    runtime.prepare_arguments(form_id, answers)


def calculate(form_id: str, answers: dict):
    return lib()[0].calculate_from_form(form_id, answers)


def input_error():
    return lib()[1]
