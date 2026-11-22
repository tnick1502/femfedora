"""Индекс свободных андрогенов."""

from __future__ import annotations

from src.clinical_rules.common.validation import number


def calculate_free_androgen_index(testosterone_nmol_l: float, shbg_nmol_l: float) -> float:
    """Рассчитать индекс свободных андрогенов: 100 × тестостерон / ГСПГ.

    Индекс не является измеренной концентрацией свободного тестостерона.
    Порог зависит от лаборатории, популяции и клинического контекста.

    :param testosterone_nmol_l: общий тестостерон, нмоль/л, 0–200
    :param shbg_nmol_l: ГСПГ, нмоль/л, (0, 1000]
    :return: индекс свободных андрогенов, %
    """
    testosterone = number(testosterone_nmol_l, "testosterone_nmol_l", 0, 200)
    shbg = number(shbg_nmol_l, "shbg_nmol_l", 0, 1000, positive=True)
    result = 100 * testosterone / shbg
    return number(result, "free_androgen_index", 0, float("inf"))
