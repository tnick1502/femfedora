"""Общие внутренние проверки; алгоритмы шкал находятся в отдельных папках."""

from __future__ import annotations

from src.clinical_rules.common.validation import ClinicalInputError, number


def _blood_pressure(systolic: float, diastolic: float) -> tuple[float, float]:
    """Проверить согласованную пару АД, включая выраженную гипотензию."""
    systolic = number(systolic, "systolic_mmhg", 40, 300)
    diastolic = number(diastolic, "diastolic_mmhg", 10, 200)
    if systolic <= diastolic:
        raise ClinicalInputError("Систолическое АД должно превышать диастолическое")
    return systolic, diastolic
