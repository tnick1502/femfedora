"""MUSA 2022: признаки аденомиоза."""

from __future__ import annotations

from collections.abc import Mapping
from src.clinical_rules.clinical.objective_data._constants import MUSA_DIRECT_SIGNS, MUSA_INDIRECT_SIGNS
from src.clinical_rules.common.results import Assessment
from src.clinical_rules.common.validation import flags


def assess_musa_features(signs: Mapping[str, bool | None]) -> Assessment:
    """Отделить прямые и косвенные признаки MUSA 2022.

    :param signs: все ключи MUSA_DIRECT_SIGNS + MUSA_INDIRECT_SIGNS, bool/None
    :return: список находок; «только косвенные» допустимо лишь при оценке всех прямых;
        косвенные признаки сами по себе не подтверждают аденомиоз
    """
    positive, missing = flags(signs, MUSA_DIRECT_SIGNS + MUSA_INDIRECT_SIGNS)
    direct = tuple(name for name in positive if name in MUSA_DIRECT_SIGNS)
    indirect = tuple(name for name in positive if name in MUSA_INDIRECT_SIGNS)
    direct_unassessed = any(signs[name] is None for name in MUSA_DIRECT_SIGNS)
    category = ("direct_features_present" if direct else "insufficient_data" if direct_unassessed else
                "indirect_features_only" if indirect else "insufficient_data" if missing else
                "no_features_endorsed")
    return Assessment(None, category, "musa_2022_v2", ("musa_2022",),
                      tuple("direct:" + name for name in direct) + tuple("indirect:" + name for name in indirect), missing)
