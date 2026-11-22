"""ПДР по уже установленной датировке."""

from __future__ import annotations

from datetime import date, timedelta
from src.clinical_rules.common.validation import ClinicalInputError, integer


def calculate_due_date(reference_date: date, gestational_age_days: int) -> date:
    """Рассчитать ПДР как дату достижения 40+0 по уже установленной датировке.

    Функция не выбирает между последней менструацией, УЗИ и датой переноса эмбриона.

    :param reference_date: календарная дата установленного срока, datetime не принимается
    :param gestational_age_days: акушерский срок в эту дату, целое 0–315 дней
    :return: предполагаемая дата родов, reference_date + 280 − срок
    """
    if type(reference_date) is not date:
        raise TypeError("reference_date: требуется datetime.date без времени")
    ga = integer(gestational_age_days, "gestational_age_days", 0, 315)
    try:
        return reference_date + timedelta(days=280 - ga)
    except OverflowError as error:
        raise ClinicalInputError("ПДР выходит за диапазон календарных дат Python") from error
