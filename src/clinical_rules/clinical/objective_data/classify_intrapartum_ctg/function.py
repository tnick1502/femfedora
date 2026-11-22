"""NICE NG229: объединение экспертных категорий КТГ."""

from __future__ import annotations

from src.clinical_rules.common.results import Assessment
from src.clinical_rules.common.validation import ClinicalInputError, boolean, choice


def classify_intrapartum_ctg(
    contractions: str, baseline: str, variability: str, decelerations: str, *, in_labour: bool,
) -> Assessment:
    """Объединить четыре экспертные категории КТГ по NICE NG229.

    Функция не выделяет признаки из сигнала и не заменяет просмотр всей записи.
    Нужны актуальные длительности, форма децелераций и различение пульса матери/плода.

    :param contractions: экспертная категория схваток: только white или amber
    :param baseline: экспертная категория базального ритма: white, amber или red
    :param variability: экспертная категория вариабельности: white, amber или red
    :param decelerations: экспертная категория децелераций: white, amber или red
    :param in_labour: подтверждение интранатального применения, требуется True
    :return: normal, suspicious (1 amber), pathological (≥2 amber или ≥1 red)
    """
    labour = boolean(in_labour, "in_labour")
    values = {"contractions": contractions, "baseline": baseline,
              "variability": variability, "decelerations": decelerations}
    for name, value in values.items():
        choice(value, name, ("white", "amber", "red"))
    if not labour:
        raise ClinicalInputError("NICE NG229 нельзя применять к антенатальной КТГ")
    if contractions == "red":
        raise ClinicalInputError("NICE NG229: схватки имеют категории white/amber; red не определена")
    red = tuple(name for name, value in values.items() if value == "red")
    amber = tuple(name for name, value in values.items() if value == "amber")
    category = "pathological" if red or len(amber) >= 2 else "suspicious" if amber else "normal"
    return Assessment(None, category, "nice_ng229_2026_combiner_v2", ("nice_ng229",),
                      tuple("red:" + name for name in red) + tuple("amber:" + name for name in amber),
                      urgent=category == "pathological")
