"""PFDI-20: симптомы тазового дна."""

from __future__ import annotations

from collections.abc import Sequence
from src.clinical_rules.clinical.questionnaires._shared import _mean_subscale
from src.clinical_rules.common.results import Assessment


def calculate_pfdi20(popdi6: Sequence[int | None], cradi8: Sequence[int | None], udi6: Sequence[int | None]) -> Assessment:
    """Рассчитать PFDI-20: сумма трех средних, каждое умножено на 25.

    :param popdi6: шесть баллов 0–4 по симптомам пролапса, None допустим
    :param cradi8: восемь баллов 0–4 по кишечным симптомам, None допустим
    :param udi6: шесть баллов 0–4 по мочевым симптомам, None допустим
    :return: сумма 0–300; пропуски отмечены, полностью пустая подшкала отклоняется
    """
    subscales = (_mean_subscale(popdi6, "popdi6", 6, 4),
                 _mean_subscale(cradi8, "cradi8", 8, 4), _mean_subscale(udi6, "udi6", 6, 4))
    missing = tuple(field for _, fields in subscales for field in fields)
    return Assessment(sum(value for value, _ in subscales), "prorated" if missing else "complete",
                      "pfdi20_v1", ("pelvic_short_forms_2005", "fomin_pfdi20"), missing=missing)
