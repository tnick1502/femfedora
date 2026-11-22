"""EPDS: скрининг перинатальной депрессии."""

from __future__ import annotations

from collections.abc import Sequence
from src.clinical_rules.common.results import Assessment
from src.clinical_rules.common.validation import choice, integer, items


def calculate_epds(
    item_scores: Sequence[int | None],
    *,
    protocol: str = "cope_2023",
) -> Assessment:
    """Рассчитать EPDS по готовым баллам, сохранив сигнал пункта 10 при пропусках.

    Положительный пункт 10 требует немедленной оценки по COPE независимо от суммы.
    Этот дополнительный сигнал безопасности сохранен и в российском профиле.
    COPE использует порог ≥13, российские КР послеродового периода 2024 — ≥10.
    Версии выбираются явно и не подменяют друг друга.
    Опрос относится к последним семи дням; низкая сумма не исключает депрессию.

    :param item_scores: десять оценок 0–3; None — отсутствующий ответ
    :param protocol: cope_2023 (по умолчанию) или ru_postpartum_2024
    :return: сумма при полноте, иначе None; категория, пропуски и срочность
    """
    selected = choice(protocol, "protocol", ("cope_2023", "ru_postpartum_2024"))
    threshold = 10 if selected == "ru_postpartum_2024" else 13
    values = items(item_scores, "item_scores", 10)
    for index, value in enumerate(values, 1):
        if value is not None:
            integer(value, f"item_scores[{index}]", 0, 3)
    missing = tuple(f"item_{index}" for index, value in enumerate(values, 1) if value is None)
    urgent = values[9] is not None and values[9] > 0
    total = None if missing else sum(values)
    category = ("immediate_assessment" if urgent else "insufficient_data" if missing else
                "further_assessment" if total >= threshold else "below_screening_threshold")
    reasons = ("Пункт 10 положителен: требуется немедленная оценка безопасности.",) if urgent else ()
    source = "ru_postpartum_care_2024" if selected == "ru_postpartum_2024" else "cope_epds"
    sources = (source, "cope_epds") if selected == "ru_postpartum_2024" else (source,)
    return Assessment(total, category, "epds_" + selected + "_v1", sources, reasons, missing, urgent)
