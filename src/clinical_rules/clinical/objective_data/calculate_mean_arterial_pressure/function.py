"""Приближенное среднее артериальное давление."""

from __future__ import annotations

from src.clinical_rules.clinical.objective_data._shared import _blood_pressure


def calculate_mean_arterial_pressure(systolic_mmhg: float, diastolic_mmhg: float) -> float:
    """Рассчитать приближенное среднее АД: (САД + 2 × ДАД) / 3.

    Для скрининга FMF дополнительно нужен стандартизированный протокол измерения.

    :param systolic_mmhg: систолическое АД, мм рт. ст., 40–300
    :param diastolic_mmhg: диастолическое АД, мм рт. ст., 10–200 и строго меньше САД
    :return: среднее АД, мм рт. ст.; не риск преэклампсии
    """
    systolic, diastolic = _blood_pressure(systolic_mmhg, diastolic_mmhg)
    return (systolic + 2 * diastolic) / 3
