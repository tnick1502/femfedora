"""Белок/креатинин мочи."""

from __future__ import annotations

from src.clinical_rules.common.validation import number


def calculate_urine_protein_creatinine_ratio(protein_mg_l: float, creatinine_mmol_l: float) -> float:
    """Рассчитать отношение белок/креатинин мочи в мг/ммоль.

    :param protein_mg_l: белок мочи, мг/л, 0–100000
    :param creatinine_mmol_l: креатинин мочи, ммоль/л, (0, 1000]
    :return: мг/ммоль; не мг/г и не г/сутки
    """
    protein = number(protein_mg_l, "protein_mg_l", 0, 100000)
    creatinine = number(creatinine_mmol_l, "creatinine_mmol_l", 0, 1000, positive=True)
    return number(protein / creatinine, "protein_creatinine_ratio", 0, float("inf"))
