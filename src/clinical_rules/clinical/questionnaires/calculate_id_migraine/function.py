"""ID Migraine: скрининг мигрени."""

from __future__ import annotations

from collections.abc import Sequence
from src.clinical_rules.common.results import Assessment
from src.clinical_rules.common.validation import boolean, items


def calculate_id_migraine(answers: Sequence[bool]) -> Assessment:
    """Рассчитать ID Migraine по тошноте, светобоязни и ограничению активности.

    :param answers: три bool: тошнота, светобоязнь, ограничение обычных дел
        на один день или более; период — последние три месяца
    :return: количество положительных пунктов; скрининг положителен при ≥2
    """
    total = sum(boolean(value, f"answers[{index}]")
                for index, value in enumerate(items(answers, "answers", 3), 1))
    return Assessment(total, "screen_positive" if total >= 2 else "screen_negative",
                      "id_migraine_2003_v1", ("id_migraine_2003",))
