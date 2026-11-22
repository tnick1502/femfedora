"""SF-MPQ-2: характеристики боли."""

from __future__ import annotations

from collections.abc import Sequence
from src.clinical_rules.common.validation import items, number


def calculate_sf_mpq2(item_scores: Sequence[float]) -> dict[str, float]:
    """Рассчитать средние оценки SF-MPQ-2 по полной анкете из 22 пунктов.

    :param item_scores: 22 конечных числа 0–10 в порядке исходного PDF;
        пропуски не допускаются, период оценки — последняя неделя
    :return: total и четыре средние подшкалы continuous, intermittent, neuropathic,
        affective, каждая 0–10; они не устанавливают причину боли
    """
    values = tuple(number(value, f"item_scores[{index}]", 0, 10)
                   for index, value in enumerate(items(item_scores, "item_scores", 22), 1))
    groups = {"continuous": (1, 5, 6, 8, 9, 10), "intermittent": (2, 3, 4, 11, 16, 18),
              "neuropathic": (7, 17, 19, 20, 21, 22), "affective": (12, 13, 14, 15)}
    result = {"total": sum(values) / 22}
    for name, positions in groups.items():
        result[name] = sum(values[index - 1] for index in positions) / len(positions)
    return result
