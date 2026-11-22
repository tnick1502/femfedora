"""Формулы, требующие привязки к конкретной лабораторной платформе."""

from __future__ import annotations

from math import exp, log

from ..common.validation import choice, number


def calculate_roma_percent(he4_pmol_l: float, ca125_u_ml: float, menopausal_status: str) -> float:
    """Рассчитать опубликованный индекс ROMA в процентном представлении.

    Применены коэффициенты Moore, воспроизводимые в Fomin и FDA K153607.
    Это опубликованная регрессионная формула, новое обучение не производится.
    Число не является универсальной вероятностью рака. Порог должен соответствовать
    реагентам лаборатории; результат Elecsys RCTUEA в FDA выражен по шкале 0–10.

    :param he4_pmol_l: HE4, пмоль/л, (0, 100000]
    :param ca125_u_ml: CA-125, Ед/мл, (0, 1000000]
    :param menopausal_status: premenopausal или postmenopausal
    :return: численный индекс, шкала 0–100, без универсальной категории риска
    """
    he4 = number(he4_pmol_l, "he4_pmol_l", 0, 100000, positive=True)
    ca125 = number(ca125_u_ml, "ca125_u_ml", 0, 1000000, positive=True)
    status = choice(menopausal_status, "menopausal_status", ("premenopausal", "postmenopausal"))
    if status == "premenopausal":
        predictive_index = -12 + 2.38 * log(he4) + 0.0626 * log(ca125)
    else:
        predictive_index = -8.09 + 1.04 * log(he4) + 0.732 * log(ca125)
    if predictive_index >= 0:
        return 100 / (1 + exp(-predictive_index))
    exponent = exp(predictive_index)
    return 100 * exponent / (1 + exponent)
