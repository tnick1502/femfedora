"""UFS-QOL: симптомы миомы и качество жизни."""

from __future__ import annotations

from collections.abc import Sequence
from src.clinical_rules.common.validation import scores


def calculate_ufs_qol(symptom_scores: Sequence[int], quality_of_life_scores: Sequence[int]) -> dict[str, float]:
    """Рассчитать две общие шкалы оригинального UFS-QOL с периодом три месяца.

    Симптомы: (сумма−8)/32×100, больше означает более выраженные симптомы.
    Качество жизни: (145−сумма)/116×100, больше означает лучшее качество жизни.
    Используется полный опросник; обработка пропусков здесь не применяется.

    :param symptom_scores: восемь целых оценок 1–5, вопросы 1–8
    :param quality_of_life_scores: 29 целых оценок 1–5, вопросы 9–37
    :return: symptom_severity, health_related_quality_of_life и шесть подшкал
        качества жизни, каждая 0–100
    """
    symptoms = scores(symptom_scores, "symptom_scores", 8, 1, 5)
    quality = scores(quality_of_life_scores, "quality_of_life_scores", 29, 1, 5)
    result = {"symptom_severity": 100 * (sum(symptoms) - 8) / 32,
              "health_related_quality_of_life": 100 * (145 - sum(quality)) / 116}
    subscales = {
        "concern": (9, 15, 22, 28, 32),
        "activities": (10, 11, 13, 19, 20, 27, 29),
        "energy_mood": (12, 17, 23, 24, 25, 31, 35),
        "control": (14, 16, 26, 30, 34),
        "self_consciousness": (18, 21, 33),
        "sexual_function": (36, 37),
    }
    for name, question_numbers in subscales.items():
        raw_score = sum(quality[index - 9] for index in question_numbers)
        result[name] = 100 * (5 * len(question_numbers) - raw_score) / (4 * len(question_numbers))
    return result
