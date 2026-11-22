"""Акушерский шоковый индекс."""

from __future__ import annotations

from src.clinical_rules.common.validation import number


def calculate_obstetric_shock_index(heart_rate_bpm: float, systolic_mmhg: float) -> float:
    """Рассчитать акушерский шоковый индекс ЧСС/САД.

    :param heart_rate_bpm: пульс, уд/мин, 20–300
    :param systolic_mmhg: САД, мм рт. ст., 40–300
    :return: безразмерное отношение; нормальный индекс не исключает кровотечение
    """
    pulse = number(heart_rate_bpm, "heart_rate_bpm", 20, 300)
    systolic = number(systolic_mmhg, "systolic_mmhg", 40, 300)
    return pulse / systolic
