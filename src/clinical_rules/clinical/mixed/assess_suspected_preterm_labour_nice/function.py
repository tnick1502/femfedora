"""NICE NG25: диагностическая ветвь при симптомах ПР."""

from __future__ import annotations

from src.clinical_rules.common.results import Assessment
from src.clinical_rules.common.validation import ClinicalInputError, boolean, integer, number


def assess_suspected_preterm_labour_nice(
    gestational_age_days: int, cervical_length_mm: float | None, fetal_fibronectin_ng_ml: float | None,
    *, symptomatic: bool, membranes_intact: bool, test_quality_valid: bool, singleton_pregnancy: bool,
) -> Assessment:
    """Применить ветвь исключающего теста NICE NG25 при подозрении на ПР.

    Ветвь NG25 относится к одноплодной беременности с целыми оболочками.
    До 30+0 NICE не допускает успокоительного исключения ПР этими порогами.
    Длина шейки ≤15 мм или фибронектин >50 нг/мл — положительный критерий.
    Два теста одновременно не комбинируются в самодельную вероятность.

    :param gestational_age_days: срок, целое 0–315 дней
    :param cervical_length_mm: трансвагинальная длина, 0–100 мм или None
    :param fetal_fibronectin_ng_ml: фибронектин, 0–100000 нг/мл или None;
        применяется, когда цервикометрия недоступна или неприемлема
    :param singleton_pregnancy: подтверждена одноплодная беременность
    :param symptomatic: клиническое подозрение на преждевременные роды
    :param membranes_intact: целые оболочки; ПРПО требует другого протокола
    :param test_quality_valid: подтверждены метод измерения/отбор и ограничения теста
    :return: критерии по тесту, недостаточность данных или неприменимость
    """
    ga = integer(gestational_age_days, "gestational_age_days", 0, 315)
    symptoms = boolean(symptomatic, "symptomatic")
    intact = boolean(membranes_intact, "membranes_intact")
    valid = boolean(test_quality_valid, "test_quality_valid")
    singleton = boolean(singleton_pregnancy, "singleton_pregnancy")
    length = None if cervical_length_mm is None else number(cervical_length_mm, "cervical_length_mm", 0, 100)
    ffn = None if fetal_fibronectin_ng_ml is None else number(fetal_fibronectin_ng_ml, "fetal_fibronectin_ng_ml", 0, 100000)
    if length is not None and ffn is not None:
        raise ClinicalInputError("NICE NG25: нельзя комбинировать цервикометрию и фибронектин для этой ветви")
    if not singleton or not symptoms or ga >= 259:
        category = "not_applicable"
    elif not intact:
        category = "ruptured_membranes_assessment"
    elif ga < 210:
        category = "clinical_assessment_without_test_exclusion"
    elif not valid or (length is None and ffn is None):
        category = "insufficient_data"
    elif (length is not None and length <= 15) or (ffn is not None and ffn > 50):
        category = "preterm_labour_test_criterion_met"
    else:
        category = "test_suggests_labour_unlikely"
    return Assessment(None, category, "nice_ng25_symptomatic_v1", ("nice_ng25_pdf",),
                      reasons=("Результат относится к клиническому подозрению и не прогнозирует весь остаток беременности.",),
                      urgent=category in ("ruptured_membranes_assessment", "preterm_labour_test_criterion_met",
                                          "clinical_assessment_without_test_exclusion"))
