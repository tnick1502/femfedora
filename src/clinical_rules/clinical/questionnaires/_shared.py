"""Общие внутренние проверки; алгоритмы шкал находятся в отдельных папках."""

from __future__ import annotations

from collections.abc import Sequence
from src.clinical_rules.common.validation import ClinicalInputError, integer, items


def _mean_subscale(values: Sequence[int | None], name: str, length: int, maximum: int) -> tuple[float, tuple[str, ...]]:
    """Рассчитать разрешенное инструкцией усреднение внутри одной подшкалы."""
    checked = items(values, name, length)
    observed = [integer(value, f"{name}[{index}]", 0, maximum)
                for index, value in enumerate(checked, 1) if value is not None]
    if not observed:
        raise ClinicalInputError(f"{name}: вся подшкала пропущена, усреднение невозможно")
    missing = tuple(f"{name}[{index}]" for index, value in enumerate(checked, 1) if value is None)
    return 100 * sum(observed) / (maximum * len(observed)), missing
