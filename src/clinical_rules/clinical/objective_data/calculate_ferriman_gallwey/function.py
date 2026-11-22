"""Модифицированная шкала Ферримана–Галлвея."""

from __future__ import annotations

from collections.abc import Sequence
from src.clinical_rules.common.validation import scores


def calculate_ferriman_gallwey(site_scores: Sequence[int]) -> int:
    """Сложить девять оценок модифицированной шкалы Ферримана–Галлвея.

    :param site_scores: верхняя губа, подбородок, грудь, верх/низ живота,
        плечи, бедра, верх/низ спины; девять целых баллов 0–4
    :return: сумма 0–36; этнически универсальный порог не применяется
    """
    return sum(scores(site_scores, "site_scores", 9, 0, 4))
