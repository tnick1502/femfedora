"""PISQ-12: сексуальная функция при пролапсе/недержании."""

from __future__ import annotations

from collections.abc import Sequence
from src.clinical_rules.common.results import Assessment
from src.clinical_rules.common.validation import boolean, integer, items


def calculate_pisq12(item_scores: Sequence[int | None], *, sexually_active: bool) -> Assessment:
    """Рассчитать PISQ-12 по баллам, уже направленным согласно ключу PDF.

    :param item_scores: 12 оценок 0–4; более высокий балл соответствует лучшей
        функции; при ≤2 пропусках используется средняя ×12
    :param sexually_active: применима ли форма к сексуально активной пациентке
    :return: сумма/пропорциональная оценка 0–48 либо insufficient_data
    """
    active = boolean(sexually_active, "sexually_active")
    values = items(item_scores, "item_scores", 12)
    observed = [integer(value, f"item_scores[{index}]", 0, 4)
                for index, value in enumerate(values, 1) if value is not None]
    missing = tuple(f"item_{index}" for index, value in enumerate(values, 1) if value is None)
    if not active or len(missing) > 2:
        return Assessment(None, "not_applicable" if not active else "insufficient_data",
                          "pisq12_v1", ("pisq12_original", "fomin_pisq12"), missing=missing)
    return Assessment(12 * sum(observed) / len(observed), "prorated" if missing else "complete",
                      "pisq12_v1", ("pisq12_original", "fomin_pisq12"), missing=missing)
