"""Доступ к первичным источникам и их локальным копиям."""

from __future__ import annotations

import json
from pathlib import Path

from .validation import choice


def get_clinical_source(source_id: str) -> dict:
    """Получить первоисточник по идентификатору из Assessment.source_ids.

    :param source_id: точный идентификатор из evidence/sources.json
    :return: название, URL, дата проверки и контрольная сумма локальной копии
    """
    registry = json.loads((Path(__file__).parents[1] / "evidence" / "sources.json").read_text())
    selected = choice(source_id, "source_id", tuple(registry))
    return dict(registry[selected])
