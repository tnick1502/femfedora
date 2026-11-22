"""Тяжесть подтвержденного холестаза беременности."""

from __future__ import annotations

from src.clinical_rules.common.results import Assessment
from src.clinical_rules.common.validation import boolean, number


def classify_confirmed_icp_rcog(peak_bile_acids_umol_l: float, *, icp_confirmed: bool) -> Assessment:
    """Классифицировать подтвержденный внутрипеченочный холестаз по RCOG 43.

    Классификация относится к максимальной, а не только последней концентрации.
    Зуд при нормальном первом анализе может требовать повторного обследования.

    :param peak_bile_acids_umol_l: пиковые общие желчные кислоты, мкмоль/л, 0–1000
    :param icp_confirmed: специалист подтвердил клинический контекст и исключил другие причины
    :return: mild при 19–<40, moderate при 40–<100, severe при ≥100; без срока родоразрешения
    """
    bile_acids = number(peak_bile_acids_umol_l, "peak_bile_acids_umol_l", 0, 1000)
    confirmed = boolean(icp_confirmed, "icp_confirmed")
    category = ("clinical_confirmation_required" if not confirmed else "below_rcog_classification_threshold"
                if bile_acids < 19 else "mild" if bile_acids < 40 else "moderate" if bile_acids < 100 else "severe")
    return Assessment(bile_acids, category, "rcog_icp_2022_v1", ("rcog_icp_2022",))
