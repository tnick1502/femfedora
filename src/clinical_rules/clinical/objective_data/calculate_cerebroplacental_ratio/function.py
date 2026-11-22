"""Цереброплацентарное отношение."""

from __future__ import annotations

from src.clinical_rules.common.validation import number


def calculate_cerebroplacental_ratio(mca_pulsatility_index: float, ua_pulsatility_index: float) -> float:
    """Рассчитать цереброплацентарное отношение MCA PI / UA PI.

    :param mca_pulsatility_index: PI средней мозговой артерии, (0, 10]
    :param ua_pulsatility_index: PI артерии пуповины, (0, 10]
    :return: безразмерное отношение; центиль требует отдельного стандарта по сроку
    """
    mca = number(mca_pulsatility_index, "mca_pulsatility_index", 0, 10, positive=True)
    ua = number(ua_pulsatility_index, "ua_pulsatility_index", 0, 10, positive=True)
    return number(mca / ua, "cerebroplacental_ratio", 0, float("inf"))
