"""Анемия при беременности: WHO 2024."""

from __future__ import annotations

from src.clinical_rules.common.results import Assessment
from src.clinical_rules.common.validation import boolean, integer, number


def assess_pregnancy_anaemia_who(haemoglobin_g_l: float, trimester: int, *, altitude_adjusted: bool) -> Assessment:
    """Классифицировать гемоглобин по триместровым порогам WHO 2024.

    :param haemoglobin_g_l: гемоглобин, г/л, 20–250; не г/дл
    :param trimester: установленный триместр, целое 1–3
    :param altitude_adjusted: выполнена требуемая коррекция на высоту/контекст измерения;
        на уровне моря True означает, что поправка не требуется
    :return: normal_range, mild, moderate или severe; причину анемии не определяет
    """
    haemoglobin = number(haemoglobin_g_l, "haemoglobin_g_l", 20, 250)
    period = integer(trimester, "trimester", 1, 3)
    adjusted = boolean(altitude_adjusted, "altitude_adjusted")
    if not adjusted:
        return Assessment(None, "adjustment_required", "who_anaemia_2024_v1", ("who_anaemia_2024",))
    normal_threshold = 105 if period == 2 else 110
    mild_threshold = 95 if period == 2 else 100
    category = ("normal_range" if haemoglobin >= normal_threshold else "mild" if haemoglobin >= mild_threshold
                else "moderate" if haemoglobin >= 70 else "severe")
    return Assessment(haemoglobin, category, "who_anaemia_2024_v1", ("who_anaemia_2024",), urgent=category == "severe")
