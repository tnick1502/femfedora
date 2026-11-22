"""ИМТ взрослого человека."""

from __future__ import annotations

from src.clinical_rules.common.validation import number


def calculate_bmi(weight_kg: float, height_cm: float) -> float:
    """Рассчитать индекс массы тела взрослого человека.

    Для акушерских факторов риска нужен добеременный вес или вес при постановке
    на учет согласно выбранному протоколу, а не произвольный текущий вес.

    :param weight_kg: масса тела, кг, программный диапазон 20–500
    :param height_cm: рост, см, программный диапазон 100–250
    :return: ИМТ, кг/м², без округления
    """
    weight = number(weight_kg, "weight_kg", 20, 500)
    height = number(height_cm, "height_cm", 100, 250)
    return weight / (height / 100) ** 2
