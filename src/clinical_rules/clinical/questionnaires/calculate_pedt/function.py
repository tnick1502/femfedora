"""PEDT: выраженность признаков преждевременной эякуляции."""

from __future__ import annotations

from collections.abc import Sequence
from src.clinical_rules.common.results import Assessment
from src.clinical_rules.common.validation import scores


def calculate_pedt(item_scores: Sequence[int]) -> Assessment:
    """Рассчитать PEDT по пяти уже закодированным ответам, Symonds 2007.

    :param item_scores: пять целых баллов 0–4, пропуски не разрешены
    :return: сумма 0–20 и скрининговая категория: ≤8, 9–10, ≥11
    """
    total = sum(scores(item_scores, "item_scores", 5, 0, 4))
    category = "screen_negative" if total <= 8 else "possible_pe" if total <= 10 else "screen_positive"
    return Assessment(total, category, "pedt_2007_v1", ("pedt_2007",))
