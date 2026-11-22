"""Срок недели+дни → дни."""

from __future__ import annotations

from src.clinical_rules.common.validation import integer


def calculate_gestational_days(weeks: int, days: int) -> int:
    """Преобразовать акушерский срок «недели + дни» в целые дни.

    :param weeks: полные недели, целое 0–45
    :param days: дополнительные дни, целое 0–6; 12+6 не равно 12,6 недели
    :return: срок в днях, не более 315
    """
    result = 7 * integer(weeks, "weeks", 0, 45) + integer(days, "days", 0, 6)
    return integer(result, "gestational_age_days", 0, 315)
