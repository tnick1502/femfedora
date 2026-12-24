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
    require_pregnancy_form(form_id)
    return lib()[0].get_form(form_id)


def require_pregnancy_form(form_id: str) -> None:
    """Ограничить основной продукт перинатальным каталогом без удаления библиотеки.

    :param form_id: идентификатор запрашиваемой формы
    :return: None; неподходящая форма вызывает ClinicalInputError
    """
    _, error = lib()
    from src.clinical_rules.forms.profiles import get_form_selection
    if get_form_selection(form_id)["profile"] != "pregnancy":
        raise error(f"Форма {form_id} не входит в основной перинатальный профиль")


def pregnancy_forms() -> tuple[dict, ...]:
    """Перечислить формы основного ядра; доступность не заменяет показания и допуск.

    :return: записи основного перинатального каталога
    """
    lib()
    from src.clinical_rules.forms.profiles import list_profile_forms
    return list_profile_forms()


def check_answers(form_id: str, answers: dict) -> None:
    """Проверка анкеты при приёме: та же, что перед расчётом (типы, единицы, явный null, правила формы)."""
    require_pregnancy_form(form_id)
    runtime, _ = lib()
    runtime.prepare_arguments(form_id, answers)


def calculate(form_id: str, answers: dict, *, postpartum: bool = False):
    require_pregnancy_form(form_id)
    runtime, _ = lib()
    if form_id == "calculate_epds":
        from src.clinical_rules.clinical.questionnaires.calculate_epds.function import calculate_epds
        arguments = runtime.prepare_arguments(form_id, answers)
        protocol = "ru_postpartum_2024" if postpartum else "cope_2023"
        return calculate_epds(**(arguments | {"protocol": protocol}))
    return runtime.calculate_from_form(form_id, answers)


def input_error():
    return lib()[1]
