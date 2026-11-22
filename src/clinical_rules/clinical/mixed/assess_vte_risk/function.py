"""Акушерская оценка ВТЭО РФ 2025 / RCOG 2026."""

from __future__ import annotations

from collections.abc import Mapping
from src.clinical_rules.clinical.mixed._constants import POSTPARTUM_VTE_FACTORS, VTE_FACTORS, VTE_FACTOR_WEIGHTS
from src.clinical_rules.common.results import Assessment
from src.clinical_rules.common.validation import ClinicalInputError, choice, flags, integer, number


def assess_vte_risk(
    age_years: float,
    bmi_at_booking: float,
    parity: int,
    previous_vte: str,
    thrombophilia: str,
    delivery_mode: str,
    gestational_age_days: int,
    phase: str,
    postpartum_days: int | None,
    factors: Mapping[str, bool | None],
    *,
    protocol: str,
) -> Assessment:
    """Оценить ВТЭО по российским КР 2025 или обновлению RCOG 2026.

    ИМТ учитывается одним взаимоисключающим диапазоном. Предшествующий ВТЭО
    и вид родоразрешения задаются одним вариантом. Сумма не оценивает вероятность
    ТГВ/ТЭЛА и не исключает уже возникший тромбоз. Дозы НМГ не рассчитываются.
    Положительный госпитальный/анамнестический фактор сохраняет отдельное основание
    для осмотра, даже при небольшой сумме. `active_bleeding` не вычитается из риска.

    :param age_years: возраст, лет, 10–65; порог обеих версий >35
    :param bmi_at_booking: начальный ИМТ, кг/м², 10–100
    :param parity: число родов на момент оценки, целое 0–30;
        после родов включает текущие роды и должно быть ≥1
    :param previous_vte: none, single_major_surgery или other
    :param thrombophilia: none, low или high; low учитывается только без ВТЭО
    :param delivery_mode: undelivered, vaginal, operative_midcavity_or_rotational,
        operative_vaginal_other, caesarean_in_labour или caesarean_before_labour
    :param gestational_age_days: акушерский срок сейчас/при родах, целое 0–315 дней
    :param phase: antenatal или postpartum
    :param postpartum_days: None до родов; после родов целое 0–42
    :param factors: полный словарь VTE_FACTORS, bool/None. other_surgery исключает
        кесарево сечение и ушивание промежности. systemic_infection для RCOG 2026
        означает инфекцию, требующую в/в антибиотиков или госпитализации
    :param protocol: ru_vte_2025 или rcog_2026
    :return: сумма при полных данных, основания, категория пересмотра и пропуски
    """
    age = number(age_years, "age_years", 10, 65)
    bmi = number(bmi_at_booking, "bmi_at_booking", 10, 100)
    births = integer(parity, "parity", 0, 30)
    vte = choice(previous_vte, "previous_vte", ("none", "single_major_surgery", "other"))
    thromb = choice(thrombophilia, "thrombophilia", ("none", "low", "high"))
    delivery = choice(delivery_mode, "delivery_mode", ("undelivered", "vaginal", "operative_midcavity_or_rotational",
                                                       "operative_vaginal_other", "caesarean_in_labour", "caesarean_before_labour"))
    ga = integer(gestational_age_days, "gestational_age_days", 0, 315)
    stage = choice(phase, "phase", ("antenatal", "postpartum"))
    selected = choice(protocol, "protocol", ("ru_vte_2025", "rcog_2026"))
    positive, missing = flags(factors, VTE_FACTORS)
    if stage == "antenatal":
        if delivery != "undelivered" or postpartum_days is not None:
            raise ClinicalInputError("Антенатальный расчет несовместим с состоявшимися родами")
        if any(factors[name] is True for name in POSTPARTUM_VTE_FACTORS):
            raise ClinicalInputError("Исходы текущих родов недопустимы в антенатальном расчете")
    else:
        integer(postpartum_days, "postpartum_days", 0, 42)
        if births == 0:
            raise ClinicalInputError("Послеродовая parity должна включать текущие роды и быть ≥1")
        if delivery == "undelivered":
            raise ClinicalInputError("После родов требуется фактический способ родоразрешения")
        if factors["art_ivf"] is True or factors["ohss"] is True:
            raise ClinicalInputError("Баллы ЭКО и СГЯ относятся только к антенатальному периоду")
        if factors["preterm_birth"] is not None and factors["preterm_birth"] != (ga < 259):
            raise ClinicalInputError("preterm_birth не согласован со сроком при текущих родах")
    if factors["ohss"] is True and ga >= 98:
        raise ClinicalInputError("СГЯ в данной шкале учитывается только в первом триместре (<14 недель)")
    if thromb == "low" and vte != "none":
        raise ClinicalInputError("Пункт тромбофилии низкого риска относится к пациенткам без ВТЭО")
    weights = dict(VTE_FACTOR_WEIGHTS)
    if selected == "rcog_2026":
        weights.update(other_surgery=4, systemic_infection=4, immobility_dehydration=4)
    contributions = {name: weights[name] for name in positive if name in weights}
    if age > 35:
        contributions["age"] = 1
    if bmi >= 30:
        contributions["bmi"] = 4 if selected == "rcog_2026" and bmi >= 50 else 2 if bmi >= 40 else 1
    if births >= 3:
        contributions["parity"] = 1
    if vte != "none":
        contributions["previous_vte"] = 3 if vte == "single_major_surgery" else 4
    if thromb != "none":
        contributions["thrombophilia"] = 3 if thromb == "high" else 1
    if delivery in ("operative_midcavity_or_rotational", "caesarean_before_labour"):
        contributions["delivery_mode"] = 1
    elif delivery == "operative_vaginal_other" and selected != "rcog_2026":
        contributions["delivery_mode"] = 1
    elif delivery == "caesarean_in_labour":
        contributions["delivery_mode"] = 2
    known_score = sum(contributions.values())
    threshold = 2 if stage == "postpartum" else 3 if ga >= 196 else 4
    specialist = vte != "none" or thromb == "high" or factors["hospital_admission"] is True
    category = ("specialist_review" if specialist else "risk_threshold_met" if known_score >= threshold else
                "insufficient_data" if missing else "below_score_threshold")
    if not missing and stage == "antenatal" and ga < 196 and known_score == 3 and not specialist:
        category = "review_from_28_weeks"
    reasons = tuple(f"{name}:+{points}" for name, points in contributions.items())
    if factors["hospital_admission"] is True:
        reasons += ("Госпитализация требует отдельной оценки профилактики.",)
    if factors["active_bleeding"] is not False:
        reasons += ("Безопасность профилактики при кровотечении требует отдельной оценки.",)
    sources = ("ru_vte_2025",) if selected == "ru_vte_2025" else (
        ("rcog_37a_2023", "rcog_position_2026") if selected == "rcog_2026" else ("fomin",))
    score_missing = any(name in VTE_FACTOR_WEIGHTS for name in missing)
    return Assessment(None if score_missing else known_score, category, selected + "_v1", sources, reasons, missing)
