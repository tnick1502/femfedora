"""ICIQ-UI SF: выраженность недержания мочи."""

from __future__ import annotations

from src.clinical_rules.common.validation import ClinicalInputError, integer


def calculate_iciq_ui_sf(frequency_score: int, amount_score: int, impact_score: int) -> int:
    """Рассчитать ICIQ-UI SF по трем оцениваемым вопросам.

    В архивном PDF Fomin у вопроса о влиянии пропущен вариант 0.
    Используется стандартный диапазон 0–10, позволяющий получить общую сумму 0.

    :param frequency_score: частота утечки, целое 0–5
    :param amount_score: объем утечки, только 0, 2, 4 или 6
    :param impact_score: влияние на жизнь, целое 0–10
    :return: сумма 0–21; описательный вопрос о ситуациях не суммируется
    """
    frequency = integer(frequency_score, "frequency_score", 0, 5)
    amount = integer(amount_score, "amount_score", 0, 6)
    impact = integer(impact_score, "impact_score", 0, 10)
    if amount not in (0, 2, 4, 6):
        raise ClinicalInputError("amount_score: допустимы только 0, 2, 4, 6")
    return frequency + amount + impact
