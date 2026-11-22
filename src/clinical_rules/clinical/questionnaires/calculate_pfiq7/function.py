"""PFIQ-7: влияние симптомов тазового дна на жизнь."""

from __future__ import annotations

from collections.abc import Sequence
from src.clinical_rules.clinical.questionnaires._shared import _mean_subscale
from src.clinical_rules.common.results import Assessment


def calculate_pfiq7(urinary: Sequence[int | None], colorectal: Sequence[int | None], prolapse: Sequence[int | None]) -> Assessment:
    """Рассчитать PFIQ-7: три подшкалы, каждая средняя ×100/3.

    :param urinary: семь баллов 0–3 по мочевым симптомам
    :param colorectal: семь баллов 0–3 по кишечным симптомам
    :param prolapse: семь баллов 0–3 по пролапсу; None допустим во всех подшкалах
    :return: сумма 0–300; полностью пустая подшкала отклоняется
    """
    subscales = tuple(_mean_subscale(values, name, 7, 3)
                      for values, name in ((urinary, "urinary"), (colorectal, "colorectal"), (prolapse, "prolapse")))
    missing = tuple(field for _, fields in subscales for field in fields)
    return Assessment(sum(value for value, _ in subscales), "prorated" if missing else "complete",
                      "pfiq7_v1", ("pelvic_short_forms_2005", "fomin_pfiq7"), missing=missing)
