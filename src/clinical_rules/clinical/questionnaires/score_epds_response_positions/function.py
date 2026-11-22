"""Кодирование стандартной формы EPDS."""

from __future__ import annotations

from collections.abc import Sequence
from src.clinical_rules.common.validation import scores


def score_epds_response_positions(response_positions: Sequence[int]) -> tuple[int, ...]:
    """Преобразовать позиции вариантов стандартной формы EPDS в баллы.

    :param response_positions: десять позиций 0–3 сверху вниз; форма с четырьмя
        вариантами каждого ответа в исходном порядке, без перестановок
    :return: баллы 0–3; пункты 3, 5–10 кодируются в обратном порядке
    """
    values = scores(response_positions, "response_positions", 10, 0, 3)
    reverse_items = {3, 5, 6, 7, 8, 9, 10}
    return tuple(3 - value if index in reverse_items else value for index, value in enumerate(values, 1))
