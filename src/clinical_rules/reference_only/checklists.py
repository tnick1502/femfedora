"""Архивные и структурированные чек-листы без подтверждения валидности алгоритма."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import json
from pathlib import Path

from ..common.results import Assessment
from ..common.validation import ClinicalInputError, boolean, choice, flags, items


PMDD_SYMPTOMS = ("mood_lability", "irritability", "depressed_mood", "anxiety", "poor_concentration",
                 "appetite_change", "reduced_interest", "fatigue", "overwhelmed", "physical_symptoms", "sleep_change")


def assess_pmdd_symptoms(
    symptoms: Mapping[str, bool | None], *, cyclical_pattern_confirmed: bool | None,
    functional_impairment: bool | None, prospective_two_cycles: bool | None,
    other_causes_excluded: bool | None,
) -> Assessment:
    """Проверить симптомный порог ПМДР с обязательным клиническим контекстом.

    :param symptoms: все PMDD_SYMPTOMS; ≥5, включая ≥1 из первых четырех
    :param cyclical_pattern_confirmed: подтвержден предменструальный характер с ремиссией
    :param functional_impairment: клинически значимое нарушение функционирования
    :param prospective_two_cycles: проспективный дневник минимум двух циклов
    :param other_causes_excluded: исключены другие причины и простое обострение болезни
    :return: критерии для клинического подтверждения, без автоматического диагноза
    """
    positive, symptom_missing = flags(symptoms, PMDD_SYMPTOMS)
    context = {"cyclical_pattern_confirmed": cyclical_pattern_confirmed,
               "functional_impairment": functional_impairment,
               "prospective_two_cycles": prospective_two_cycles, "other_causes_excluded": other_causes_excluded}
    for name, value in context.items():
        if value is not None:
            boolean(value, name)
    missing = symptom_missing + tuple(name for name, value in context.items() if value is None)
    symptom_threshold = len(positive) >= 5 and any(name in positive for name in PMDD_SYMPTOMS[:4])
    category = ("criteria_for_clinical_confirmation" if symptom_threshold and all(value is True for value in context.values())
                else "insufficient_data" if missing else "symptom_threshold_only" if symptom_threshold
                else "symptom_threshold_not_met")
    return Assessment(len(positive) if not symptom_missing else None, category, "pmdd_context_v1",
                      ("fomin", "rcog_pms"), positive, missing)


def screen_heavy_menstrual_bleeding(answers: Sequence[bool | None]) -> Assessment:
    """Применить шестикомпонентную анкету обильных менструаций с сайта Fomin.

    :param answers: шесть bool/None: ночная смена средств, промокание за 2 ч,
        сгустки, анемия/дефицит железа, влияние на планы, беспокойство из-за кровотечения
    :return: повод для оценки при любом положительном ответе; объем не оценивается
    """
    values = items(answers, "answers", 6)
    positive, missing = [], []
    for index, value in enumerate(values, 1):
        if value is None:
            missing.append(f"item_{index}")
        elif boolean(value, f"answers[{index}]"):
            positive.append(f"item_{index}")
    return Assessment(None if missing else len(positive), "clinical_review" if positive else
                      "insufficient_data" if missing else "no_items_endorsed", "fomin_hmb_2026_11_03",
                      ("fomin",), tuple(positive), tuple(missing))


def get_contraception_questions(method: str) -> dict[str, str]:
    """Вернуть исходные вопросы выбранного чек-листа с устойчивыми кодами.

    :param method: combined_hormonal, copper_iud, lng_ius, progestin_implant,
        progestin_pill или progestin_injection
    :return: новый словарь код вопроса → текст; редактирование не меняет реестр
    """
    registry = json.loads(Path(__file__).with_name("contraception_checklists.json").read_text())
    selected = choice(method, "method", tuple(registry))
    return dict(registry[selected])


def screen_contraception_checklist(method: str, answers: Mapping[str, bool | str | None]) -> Assessment:
    """Проверить полноту анкеты перед выбором контрацепции.

    Положительный пункт требует уточнения, но не является универсальным абсолютным
    противопоказанием. Отсутствие пунктов не означает допуск: нужны применимые WHO MEC,
    беременность, лекарственные взаимодействия, осмотр и индивидуальные обстоятельства.

    :param method: идентификатор из get_contraception_questions
    :param answers: все коды вопросов. Обычно bool/None; combined_hormonal q04:
        less_than_one_year, one_year_or_more, never_smoked, либо None при текущем
        курении; q06: yes, no, never_used либо None
    :return: вопросы для разбора и пропуски, без автоматического выбора препарата
    """
    questions = get_contraception_questions(method)
    if not isinstance(answers, Mapping):
        raise TypeError("answers: требуется словарь")
    if set(answers) != set(questions):
        raise ClinicalInputError("answers: набор кодов должен точно соответствовать выбранной анкете")
    positive, missing = [], []
    for code, value in answers.items():
        if method == "combined_hormonal" and code == "q04":
            if answers["q03"] is True:
                if value is not None:
                    raise ClinicalInputError("При текущем курении q04 о сроке отказа должен быть None")
                continue
            if value is not None:
                choice(value, code, ("less_than_one_year", "one_year_or_more", "never_smoked"))
                if value == "less_than_one_year":
                    positive.append(code)
                continue
        elif method == "combined_hormonal" and code == "q06":
            if value is not None:
                choice(value, code, ("yes", "no", "never_used"))
                if value == "yes":
                    positive.append(code)
                continue
        elif value is not None:
            if boolean(value, code):
                positive.append(code)
            continue
        missing.append(code)
    category = "clinical_review" if positive else "insufficient_data" if missing else "completed_requires_mec_review"
    return Assessment(None, category, "fomin_" + method + "_2026_11_03", ("fomin", "who_mec_2025"),
                      tuple(positive), tuple(missing))
