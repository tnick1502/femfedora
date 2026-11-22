"""Отдельные критерии ЗРП РФ 2025."""

from __future__ import annotations

from src.clinical_rules.common.results import Assessment
from src.clinical_rules.common.validation import ClinicalInputError, boolean, number


def assess_fetal_growth_ru(
    efw_centile: float | None, abdominal_circumference_centile: float | None,
    *, reference_standard: str, abnormal_doppler: bool | None, growth_deceleration: bool | None,
) -> Assessment:
    """Проверить признаки ЗРП по таблице 2 российских КР 2025.

    Центиль предоставляется из проверенного стандарта с учетом срока и популяции.
    Масса <2500 г не подменяет центиль или диагноз ЗРП. Замедление роста может
    быть значимым и выше 10-го центиля; одиночное измерение его не устанавливает.

    :param efw_centile: центиль предполагаемой массы плода, 0–100 или None
    :param abdominal_circumference_centile: центиль окружности живота, 0–100 или None
    :param reference_standard: непустое название и версия стандарта расчета центилей
    :param abnormal_doppler: подтвержденные патологические показатели допплерометрии
    :param growth_deceleration: подтвержденное замедление по серии УЗИ; None — неизвестно
    :return: совпадение с критериями/неполнота; самостоятельный диагноз не ставится
    """
    if not isinstance(reference_standard, str) or not reference_standard.strip():
        raise ClinicalInputError("reference_standard: требуется название и версия стандарта")
    values = {"efw_centile": efw_centile, "ac_centile": abdominal_circumference_centile}
    observed = [number(value, name, 0, 100) for name, value in values.items() if value is not None]
    context = {"abnormal_doppler": abnormal_doppler, "growth_deceleration": growth_deceleration}
    for name, value in context.items():
        if value is not None:
            boolean(value, name)
    missing = tuple(name for name, value in (values | context).items() if value is None)
    severe_size = any(value < 3 for value in observed)
    small_size = any(value < 10 for value in observed)
    reasons = ("size_below_3rd_centile",) if severe_size else ()
    if small_size and abnormal_doppler is True:
        reasons += ("size_below_10th_and_abnormal_doppler",)
    if growth_deceleration is True:
        reasons += ("serial_growth_deceleration",)
    category = ("fgr_criterion_met" if reasons else "insufficient_data" if missing else
                "small_for_gestational_age_criteria" if small_size else "no_listed_growth_trigger")
    return Assessment(None, category, "ru_fgr_2025_v1", ("ru_fgr_2025",),
                      reasons + ("reference:" + reference_standard,), missing)
