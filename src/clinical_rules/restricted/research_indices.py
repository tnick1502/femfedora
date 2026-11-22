"""Исследовательские индексы; не универсальные диагностические тесты."""

from __future__ import annotations

from math import log10

from ..common.validation import ClinicalInputError, boolean, number


def calculate_homa_ir(glucose_mmol_l: float, insulin_miu_l: float, *, fasting: bool) -> float:
    """Рассчитать HOMA1-IR по глюкозе и инсулину натощак, не HOMA2.

    :param glucose_mmol_l: венозная глюкоза натощак, ммоль/л, (0, 60]
    :param insulin_miu_l: инсулин натощак, мМЕ/л = мкМЕ/мл, (0, 10000]
    :param fasting: подтверждение сдачи натощак; требуется True
    :return: безразмерный HOMA1-IR, без универсального диагностического порога
    """
    if not boolean(fasting, "fasting"):
        raise ClinicalInputError("HOMA1-IR требует анализа натощак")
    glucose = number(glucose_mmol_l, "glucose_mmol_l", 0, 60, positive=True)
    insulin = number(insulin_miu_l, "insulin_miu_l", 0, 10000, positive=True)
    return glucose * insulin / 22.5


def calculate_caro_index(glucose_mmol_l: float, insulin_miu_l: float, *, fasting: bool) -> float:
    """Рассчитать отношение глюкозы натощак к инсулину в единицах сайта Fomin.

    :param glucose_mmol_l: глюкоза, ммоль/л, (0, 60]
    :param insulin_miu_l: инсулин, мМЕ/л, (0, 10000]
    :param fasting: подтверждение сдачи натощак, требуется True
    :return: отношение; пороги нельзя переносить между единицами и популяциями
    """
    calculate_homa_ir(glucose_mmol_l, insulin_miu_l, fasting=fasting)
    return number(glucose_mmol_l / insulin_miu_l, "caro_index", 0, float("inf"))


def calculate_quicki(glucose_mmol_l: float, insulin_miu_l: float, *, fasting: bool) -> float:
    """Рассчитать QUICKI по Katz 2000 с десятичными логарифмами.

    Глюкоза переводится в мг/дл. В скрытом компоненте Fomin ошибочно использованы
    натуральный логарифм и глюкоза в ммоль/л; этот дефект не воспроизводится.

    :param glucose_mmol_l: глюкоза натощак, ммоль/л, (0, 60]
    :param insulin_miu_l: инсулин натощак, мМЕ/л, (0, 10000]
    :param fasting: подтверждение сдачи натощак, требуется True
    :return: безразмерный QUICKI; неположительный знаменатель отклоняется
    """
    calculate_homa_ir(glucose_mmol_l, insulin_miu_l, fasting=fasting)
    denominator = log10(insulin_miu_l) + log10(glucose_mmol_l * 18.0182)
    if denominator <= 0:
        raise ClinicalInputError("QUICKI: сумма логарифмов должна быть положительной")
    return 1 / denominator
