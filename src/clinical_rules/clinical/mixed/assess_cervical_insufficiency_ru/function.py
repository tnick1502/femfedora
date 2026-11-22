"""Размерные критерии ИЦН РФ 2024."""

from __future__ import annotations

from src.clinical_rules.common.results import Assessment
from src.clinical_rules.common.validation import boolean, integer, number


def assess_cervical_insufficiency_ru(
    cervical_length_mm: float, canal_dilation_mm: float | None, gestational_age_days: int,
    *, transvaginal: bool, symptoms_of_labour: bool, membranes_intact: bool,
) -> Assessment:
    """Проверить размерные критерии ИЦН по российским КР 2024.

    :param cervical_length_mm: длина шейки по стандартизированной цервикометрии, 0–100 мм
    :param canal_dilation_mm: расширение канала на всем протяжении, 0–100 мм или None
    :param gestational_age_days: срок, целое 0–315 дней, критерии до 37+0
    :param transvaginal: выполнено трансвагинальное измерение
    :param symptoms_of_labour: имеются симптомы выкидыша/преждевременных родов
    :param membranes_intact: целы ли оболочки
    :return: наличие размерного критерия ≤25 мм и/или ≥10 мм; не выбор вмешательства
    """
    length = number(cervical_length_mm, "cervical_length_mm", 0, 100)
    dilation = None if canal_dilation_mm is None else number(canal_dilation_mm, "canal_dilation_mm", 0, 100)
    ga = integer(gestational_age_days, "gestational_age_days", 0, 315)
    tv = boolean(transvaginal, "transvaginal")
    symptoms = boolean(symptoms_of_labour, "symptoms_of_labour")
    intact = boolean(membranes_intact, "membranes_intact")
    missing = ("canal_dilation_mm",) if dilation is None else ()
    if symptoms or not intact:
        return Assessment(None, "symptomatic_obstetric_assessment", "ru_icn_2024_v1", ("ru_icn_2024",),
                          missing=missing, urgent=True)
    if not tv or ga >= 259:
        return Assessment(None, "not_applicable", "ru_icn_2024_v1", ("ru_icn_2024",), missing=missing)
    reasons = (("cervical_length_le_25_mm",) if length <= 25 else ())
    if dilation is not None and dilation >= 10:
        reasons += ("full_canal_dilation_ge_10_mm",)
    return Assessment(None, "size_criterion_met" if reasons else "insufficient_data" if missing else "size_criteria_not_met",
                      "ru_icn_2024_v1", ("ru_icn_2024",), reasons, missing)
