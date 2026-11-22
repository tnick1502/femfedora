"""RMI I: стратификация придаткового образования."""

from __future__ import annotations

from src.clinical_rules.common.validation import boolean, choice, number


def calculate_rmi_i(
    ca125_u_ml: float,
    menopausal_status: str,
    *,
    multilocular: bool,
    solid_areas: bool,
    bilateral: bool,
    ascites: bool,
    metastases: bool,
) -> float:
    """Рассчитать RMI I: ультразвуковой множитель × менопауза × CA-125.

    УЗ-множитель равен 0 при отсутствии признаков, 1 при одном, 3 при ≥2.
    Менопаузальный множитель: 1 до менопаузы, 3 после. NICE CG122 использует
    порог направления ≥250. Индекс не предназначен для популяционного скрининга.

    :param ca125_u_ml: CA-125, Ед/мл, 0–1000000
    :param menopausal_status: premenopausal или postmenopausal
    :param multilocular: многокамерность по УЗИ
    :param solid_areas: солидные участки
    :param bilateral: двустороннее поражение
    :param ascites: асцит
    :param metastases: признаки метастазов
    :return: безразмерный индекс RMI I
    """
    ca125 = number(ca125_u_ml, "ca125_u_ml", 0, 1000000)
    status = choice(menopausal_status, "menopausal_status", ("premenopausal", "postmenopausal"))
    findings = {"multilocular": multilocular, "solid_areas": solid_areas,
                "bilateral": bilateral, "ascites": ascites, "metastases": metastases}
    count = sum(boolean(value, name) for name, value in findings.items())
    ultrasound_multiplier = 0 if count == 0 else 1 if count == 1 else 3
    menopause_multiplier = 1 if status == "premenopausal" else 3
    return ca125 * ultrasound_multiplier * menopause_multiplier
