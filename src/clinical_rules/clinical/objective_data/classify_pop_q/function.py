"""Стадия POP-Q."""

from __future__ import annotations

from src.clinical_rules.common.results import Assessment
from src.clinical_rules.common.validation import ClinicalInputError, number


def classify_pop_q(
    aa_cm: float, ba_cm: float, c_cm: float, ap_cm: float, bp_cm: float,
    total_vaginal_length_cm: float, d_cm: float | None,
) -> Assessment:
    """Определить стадию POP-Q по измеренным точкам относительно гимена.

    Отрицательные значения находятся выше гимена. Стадия 0 требует проверки
    всех точек, а не только наиболее низкой. Равенство TVL−2 относится к IV.
    Расхождение апикальных критериев C и D для стадии 0 требует ручной проверки:
    противоречивое стадирование не превращается в автоматическую стадию I.
    Программная область: взрослые пациентки с TVL 4–20 см.

    :param aa_cm: точка Aa, см, −3…+3
    :param ba_cm: точка Ba, см, −3…TVL; не выше Aa
    :param c_cm: шейка/купол, см, −TVL…+TVL
    :param ap_cm: точка Ap, см, −3…+3
    :param bp_cm: точка Bp, см, −3…TVL; не выше Ap
    :param total_vaginal_length_cm: TVL при вправленном пролапсе, см, 4–20
    :param d_cm: задний свод, см, −TVL…C; None при отсутствии шейки матки
    :return: стадия 0–4; функция не выбирает лечение
    """
    tvl = number(total_vaginal_length_cm, "total_vaginal_length_cm", 4, 20)
    aa = number(aa_cm, "aa_cm", -3, 3)
    ba = number(ba_cm, "ba_cm", -3, tvl)
    c = number(c_cm, "c_cm", -tvl, tvl)
    ap = number(ap_cm, "ap_cm", -3, 3)
    bp = number(bp_cm, "bp_cm", -3, tvl)
    if d_cm is not None:
        number(d_cm, "d_cm", -tvl, c)
    if ba < aa or bp < ap:
        raise ClinicalInputError("Ba/Bp не могут быть проксимальнее Aa/Ap соответственно")
    walls_at_rest = aa == ba == ap == bp == -3
    if walls_at_rest and d_cm is not None and d_cm <= -(tvl - 2) < c:
        raise ClinicalInputError(
            "Апикальные точки C и D расходятся для критерия стадии 0 POP-Q; "
            "требуется ручное стадирование специалистом, нулевая стадия не присваивается"
        )
    leading_edge = max(aa, ba, c, ap, bp)
    if walls_at_rest and c <= -(tvl - 2):
        stage = 0
    elif leading_edge < -1:
        stage = 1
    elif leading_edge <= 1:
        stage = 2
    elif leading_edge < tvl - 2:
        stage = 3
    else:
        stage = 4
    return Assessment(stage, f"stage_{stage}", "ics_popq_v2", ("ics_popq",))
