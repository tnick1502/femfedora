"""AMS: симптомы стареющего мужчины."""

from __future__ import annotations

from collections.abc import Sequence
from src.clinical_rules.common.results import Assessment
from src.clinical_rules.common.validation import scores


def calculate_ams(item_scores: Sequence[int]) -> Assessment:
    """Рассчитать выраженность симптомов по AMS; не диагностировать гипогонадизм.

    :param item_scores: 17 целых оценок 1–5 в порядке оригинальной анкеты
    :return: сумма 17–85 и выраженность: minimal, mild, moderate или severe
    """
    total = sum(scores(item_scores, "item_scores", 17, 1, 5))
    category = "minimal" if total <= 26 else "mild" if total <= 36 else "moderate" if total <= 49 else "severe"
    return Assessment(total, category, "ams_17_v1", ("ams_original",),
                      reasons=("Шкала симптомов не подтверждает и не исключает дефицит тестостерона.",))
