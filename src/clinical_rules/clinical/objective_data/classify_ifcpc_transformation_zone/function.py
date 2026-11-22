"""IFCPC: тип зоны трансформации."""

from __future__ import annotations

from src.clinical_rules.common.validation import ClinicalInputError, boolean, choice


def classify_ifcpc_transformation_zone(junction_visibility: str, *, endocervical_component: bool) -> int:
    """Классифицировать зону трансформации по IFCPC 2011.

    :param junction_visibility: fully_visible, partly_visible или not_visible
    :param endocervical_component: наличие эндоцервикального компонента
    :return: тип 1, 2 или 3; не диагноз дисплазии и не оценка инвазии
    """
    visibility = choice(junction_visibility, "junction_visibility", ("fully_visible", "partly_visible", "not_visible"))
    endocervical = boolean(endocervical_component, "endocervical_component")
    if visibility != "fully_visible":
        if not endocervical:
            raise ClinicalInputError("Неполная видимость стыка требует уточнения эндоцервикального компонента")
        return 3
    return 2 if endocervical else 1
