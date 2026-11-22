"""NRS-11: интенсивность боли."""

from __future__ import annotations

from src.clinical_rules.common.validation import integer


def calculate_pain_nrs(pain_score: int) -> int:
    """Проверить числовую шкалу боли NRS; не подменять ею шкалу лиц.

    :param pain_score: субъективная оценка пациента, целое 0–10
    :return: оценка 0–10 без автоматически назначаемого обезболивания
    """
    return integer(pain_score, "pain_score", 0, 10)
