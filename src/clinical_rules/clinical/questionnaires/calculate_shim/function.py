"""Оригинальный SHIM/IIEF-5."""

from __future__ import annotations

from collections.abc import Sequence
from src.clinical_rules.common.results import Assessment
from src.clinical_rules.common.validation import boolean, integer, items


def calculate_shim(item_scores: Sequence[int], *, sexual_activity_assessable: bool) -> Assessment:
    """Рассчитать оригинальный SHIM/IIEF-5 с границами Rosen 1999.

    :param item_scores: ответы за последние шесть месяцев; пункт 1 — целое 1–5,
        пункты 2–5 — целые 0–5; 0 означает отсутствие активности/попытки
    :param sexual_activity_assessable: достаточно ли активности для интерпретации
    :return: сумма 1–25; при интерпретируемой активности границы 8, 12, 17, 22
    """
    values = items(item_scores, "item_scores", 5)
    checked = (integer(values[0], "item_scores[1]", 1, 5),) + tuple(
        integer(value, f"item_scores[{index}]", 0, 5)
        for index, value in enumerate(values[1:], 2)
    )
    total = sum(checked)
    assessable = boolean(sexual_activity_assessable, "sexual_activity_assessable")
    if not assessable or 0 in checked:
        category = "insufficient_activity_for_interpretation"
    else:
        category = ("screen_negative" if total >= 22 else "mild" if total >= 17 else
                    "mild_to_moderate" if total >= 12 else "moderate" if total >= 8 else "severe")
    return Assessment(total, category, "shim_1999_v1", ("shim_1999", "shim_form"))
