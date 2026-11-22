"""Предупреждающие признаки гипертензивного осложнения."""

from __future__ import annotations

from collections.abc import Mapping
from src.clinical_rules.clinical.mixed._constants import HYPERTENSIVE_WARNING_FACTORS
from src.clinical_rules.clinical.objective_data._shared import _blood_pressure
from src.clinical_rules.common.results import Assessment
from src.clinical_rules.common.validation import flags, integer, number


def assess_hypertensive_warning(
    systolic_mmhg: float, diastolic_mmhg: float, gestational_age_days: int,
    urine_pcr_mg_mmol: float | None, factors: Mapping[str, bool | None],
) -> Assessment:
    """Выделить признаки, требующие оценки гипертензивного осложнения.

    Это предупреждение по одному измерению, а не диагноз ПЭ. Тяжелое АД ≥160
    или ≥110 и опасные симптомы не требуют ожидания белка мочи для эскалации.
    Для диагноза нужны повторные измерения и полный клинический контекст.

    :param systolic_mmhg: САД, мм рт. ст., 40–300
    :param diastolic_mmhg: ДАД, мм рт. ст., 10–200, меньше САД
    :param gestational_age_days: срок 0–315 дней; после родов используется отдельный осмотр
    :param urine_pcr_mg_mmol: белок/креатинин мочи, 0–100000 мг/ммоль или None
    :param factors: полный словарь HYPERTENSIVE_WARNING_FACTORS, bool/None
    :return: срочность и основания; отсутствие протеинурии не исключает ПЭ
    """
    systolic, diastolic = _blood_pressure(systolic_mmhg, diastolic_mmhg)
    ga = integer(gestational_age_days, "gestational_age_days", 0, 315)
    positive, missing = flags(factors, HYPERTENSIVE_WARNING_FACTORS)
    proteinuria = False
    if urine_pcr_mg_mmol is None:
        missing += ("urine_pcr_mg_mmol",)
    else:
        proteinuria = number(urine_pcr_mg_mmol, "urine_pcr_mg_mmol", 0, 100000) >= 30
    severe = systolic >= 160 or diastolic >= 110
    hypertension = systolic >= 140 or diastolic >= 90
    danger_symptoms = any(name in positive for name in HYPERTENSIVE_WARNING_FACTORS[:5])
    reasons = positive + (("bp_ge_160_or_110",) if severe else ("bp_ge_140_or_90",) if hypertension else ())
    if proteinuria:
        reasons += ("urine_pcr_ge_30_mg_mmol",)
    if severe or danger_symptoms:
        category = "urgent_assessment"
    elif hypertension:
        category = "preeclampsia_assessment" if ga >= 140 and (proteinuria or positive) else "hypertension_assessment"
    elif positive or proteinuria:
        category = "clinical_assessment"
    else:
        category = "insufficient_data" if missing else "no_listed_warning_trigger"
    return Assessment(None, category, "hypertensive_warning_nice_isshp_v1",
                      ("nice_ng133", "isshp_2021"), reasons, missing, severe or danger_symptoms)
