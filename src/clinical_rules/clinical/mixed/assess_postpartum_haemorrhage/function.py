"""Пороговые признаки послеродового кровотечения WHO / РФ 2025."""

from __future__ import annotations

from src.clinical_rules.clinical.objective_data._shared import _blood_pressure
from src.clinical_rules.clinical.objective_data.calculate_obstetric_shock_index.function import calculate_obstetric_shock_index
from src.clinical_rules.common.results import Assessment
from src.clinical_rules.common.validation import boolean, choice, number


def assess_postpartum_haemorrhage(
    measured_blood_loss_ml: float, heart_rate_bpm: float, systolic_mmhg: float,
    diastolic_mmhg: float, hours_after_birth: float, delivery_mode: str,
    *, haemodynamic_instability: bool, protocol: str,
) -> Assessment:
    """Проверить критерии послеродового кровотечения WHO 2025 или РФ 2025.

    WHO: ≥500 мл либо ≥300 мл с ЧСС >100, ШИ >1, САД <100 или ДАД <60
    в первые 24 ч. РФ: ≥500 мл после вагинальных родов, ≥1000 мл после КС
    или клинически значимая кровопотеря с нестабильностью на протяжении 42 дней.

    :param measured_blood_loss_ml: объективно измеренная кровопотеря, 0–20000 мл
    :param heart_rate_bpm: пульс, 20–300 уд/мин
    :param systolic_mmhg: САД, 40–300 мм рт. ст.
    :param diastolic_mmhg: ДАД, 10–200 мм рт. ст., меньше САД
    :param hours_after_birth: время после родов, 0–1008 ч
    :param delivery_mode: vaginal или caesarean
    :param haemodynamic_instability: установленная гемодинамическая нестабильность
    :param protocol: who_2025 или ru_2025; версии не объединяются
    :return: критерии и срочность; при нестабильности сигнал сохраняется вне окна WHO
    """
    loss = number(measured_blood_loss_ml, "measured_blood_loss_ml", 0, 20000)
    systolic, diastolic = _blood_pressure(systolic_mmhg, diastolic_mmhg)
    shock_index = calculate_obstetric_shock_index(heart_rate_bpm, systolic)
    hours = number(hours_after_birth, "hours_after_birth", 0, 1008)
    delivery = choice(delivery_mode, "delivery_mode", ("vaginal", "caesarean"))
    unstable = boolean(haemodynamic_instability, "haemodynamic_instability")
    selected = choice(protocol, "protocol", ("who_2025", "ru_2025"))
    abnormal_sign = heart_rate_bpm > 100 or shock_index > 1 or systolic < 100 or diastolic < 60
    reasons = ("haemodynamic_instability",) if unstable else ()
    if selected == "who_2025":
        applicable = hours <= 24
        threshold_met = loss >= 500 or (loss >= 300 and abnormal_sign)
        source = "who_pph_2025"
    else:
        applicable = True
        threshold_met = loss >= (500 if delivery == "vaginal" else 1000)
        source = "ru_pph_2025"
    if threshold_met:
        reasons += ("blood_loss_threshold_met",)
    urgent = unstable or (applicable and threshold_met)
    category = "urgent_assessment" if urgent else "outside_rule_window" if not applicable else "listed_thresholds_not_met"
    return Assessment(shock_index, category, selected + "_pph_v1", (source,), reasons, urgent=urgent)
