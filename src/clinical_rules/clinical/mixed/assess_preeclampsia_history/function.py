"""Анамнестический порог NICE для обсуждения профилактики ПЭ."""

from __future__ import annotations

from collections.abc import Mapping
from src.clinical_rules.clinical.mixed._constants import PREECLAMPSIA_HIGH_FACTORS, PREECLAMPSIA_HISTORY_FACTORS
from src.clinical_rules.clinical.mixed._shared import _any_known
from src.clinical_rules.common.results import Assessment
from src.clinical_rules.common.validation import choice, flags, number


def assess_preeclampsia_history(
    age_years: float,
    bmi_at_booking: float,
    factors: Mapping[str, bool | None],
    *,
    protocol: str,
) -> Assessment:
    """Проверить анамнестические критерии NICE NG133.

    Возраст ≥40 и ИМТ ≥35 — умеренные факторы; многоплодие — умеренный.
    Любое предыдущее гипертензивное заболевание беременности — высокий фактор.
    Результат определяет порог обсуждения профилактики, а не абсолютный риск ПЭ.

    :param age_years: возраст при оценке, лет, 10–65
    :param bmi_at_booking: ИМТ при постановке на учет, кг/м², 10–100
    :param factors: все ключи PREECLAMPSIA_HISTORY_FACTORS; None — неизвестно
    :param protocol: только nice_ng133; версия указывается явно
    :return: критерии и пропуски, без диагноза и назначения аспирина
    """
    age = number(age_years, "age_years", 10, 65)
    bmi = number(bmi_at_booking, "bmi_at_booking", 10, 100)
    selected = choice(protocol, "protocol", ("nice_ng133",))
    flags(factors, PREECLAMPSIA_HISTORY_FACTORS)
    high = {name: factors[name] for name in PREECLAMPSIA_HIGH_FACTORS}
    moderate = {name: factors[name] for name in ("nulliparity", "family_history_preeclampsia")}
    high.pop("multiple_pregnancy")
    high["previous_hypertensive_pregnancy"] = _any_known(
        factors["previous_preeclampsia"], factors["previous_other_hypertensive_pregnancy"]
    )
    high.pop("previous_preeclampsia")
    moderate.update(
        age_40_or_more=age >= 40,
        bmi_35_or_more=bmi >= 35,
        multiple_pregnancy=factors["multiple_pregnancy"],
        pregnancy_interval_over_10_years=factors["pregnancy_interval_over_10_years"],
    )
    sources = ("nice_ng133",)
    positive_high = tuple(name for name, value in high.items() if value is True)
    positive_moderate = tuple(name for name, value in moderate.items() if value is True)
    missing = tuple(name for name, value in (high | moderate).items() if value is None)
    threshold_met = bool(positive_high) or len(positive_moderate) >= 2
    category = ("screening_criteria_met" if threshold_met else "insufficient_data" if missing else
                "one_moderate_factor" if positive_moderate else "criteria_not_met")
    return Assessment(None, category, selected + "_history_v1", sources,
                      tuple("high:" + name for name in positive_high) +
                      tuple("moderate:" + name for name in positive_moderate), missing)
