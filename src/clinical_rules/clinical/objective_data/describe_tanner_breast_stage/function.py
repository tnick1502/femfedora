"""Стадия молочных желез Tanner B1–B5."""

from __future__ import annotations

from src.clinical_rules.common.validation import integer


def describe_tanner_breast_stage(observed_stage: int) -> str:
    """Описать установленную при осмотре стадию развития молочных желез.

    :param observed_stage: целое 1–5; возраст не используется как замена осмотру
    :return: краткое описание стадии, без диагноза эндокринного нарушения
    """
    stage = integer(observed_stage, "observed_stage", 1, 5)
    return ("B1: препубертатная стадия.", "B2: формирование железистого бугорка.",
            "B3: дальнейшее увеличение без разделения контуров.",
            "B4: ареола и сосок формируют вторичное возвышение.",
            "B5: зрелый контур молочной железы.")[stage - 1]
