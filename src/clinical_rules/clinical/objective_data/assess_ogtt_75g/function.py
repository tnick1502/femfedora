"""Пороги 75-г ПГТТ WHO 2013 при беременности."""

from __future__ import annotations

from src.clinical_rules.common.results import Assessment
from src.clinical_rules.common.validation import boolean, choice, integer, number


def assess_ogtt_75g(
    fasting_mmol_l: float | None, one_hour_mmol_l: float | None, two_hour_mmol_l: float | None,
    gestational_age_days: int, *, venous_plasma: bool, preparation_valid: bool, protocol: str,
) -> Assessment:
    """Проверить диагностические пороги 75-г ПГТТ по WHO 2013.

    WHO: натощак ≥5,1, через час ≥10,0, через два часа ≥8,5. Натощак ≥7,0
    или через два часа ≥11,1 имеют приоритет как критерии диабета при беременности.
    Расхождение знаков в архивном PDF РФ отражено в аудите; ветвь ru_pdf отключена.

    :param fasting_mmol_l: венозная плазма натощак, ммоль/л, (0, 60] или None
    :param one_hour_mmol_l: результат через час после 75 г глюкозы, (0, 60] или None
    :param two_hour_mmol_l: результат через два часа, (0, 60] или None
    :param gestational_age_days: акушерский срок, целое 0–315 дней
    :param venous_plasma: подтверждение лабораторной венозной плазмы, не глюкометр
    :param preparation_valid: подтверждение подготовки, дозы, времени и переносимости теста
    :param protocol: только who_2013; версия указывается явно
    :return: категория критериев, без автоматического диагноза и назначения лечения
    """
    ga = integer(gestational_age_days, "gestational_age_days", 0, 315)
    selected = choice(protocol, "protocol", ("who_2013",))
    venous = boolean(venous_plasma, "venous_plasma")
    prepared = boolean(preparation_valid, "preparation_valid")
    measurements = {"fasting": fasting_mmol_l, "one_hour": one_hour_mmol_l, "two_hour": two_hour_mmol_l}
    observed = {name: number(value, name + "_mmol_l", 0, 60, positive=True)
                for name, value in measurements.items() if value is not None}
    missing = tuple(name for name, value in measurements.items() if value is None)
    sources = ("who_gdm_2013",)
    if not venous or not prepared:
        return Assessment(None, "not_applicable", selected + "_ogtt_v1", sources,
                          reasons=("Тип образца, подготовка или срок не соответствуют контракту ПГТТ.",), missing=missing)
    diabetes_thresholds = {"fasting": 7.0, "two_hour": 11.1}
    gdm_thresholds = {"fasting": 5.1, "one_hour": 10.0, "two_hour": 8.5}
    diabetes = tuple(name for name, threshold in diabetes_thresholds.items()
                     if name in observed and observed[name] >= threshold)
    gdm = tuple(name for name, threshold in gdm_thresholds.items()
                if name in observed and observed[name] >= threshold)
    category = ("diabetes_in_pregnancy_criteria" if diabetes else
                "gdm_criteria" if gdm else "insufficient_data" if missing else "thresholds_not_met")
    reasons = tuple("diabetes:" + name for name in diabetes) + tuple("gdm:" + name for name in gdm)
    if ga < 168 or ga > 202:
        reasons += ("Вне обычного скринингового окна 24+0–28+6; отрицательный тест не исключает последующий ГСД.",)
    return Assessment(None, category, selected + "_ogtt_v1", sources, reasons, missing)
