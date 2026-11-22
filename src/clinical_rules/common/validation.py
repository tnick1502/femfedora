"""Явная проверка типов, единиц, конечности и согласованности входов.

Численные пределы здесь являются границами программного контракта,
а не референсными интервалами и не доказательством нормы.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from math import isfinite
from numbers import Integral, Real


class ClinicalInputError(ValueError):
    """Невозможно надежно рассчитать правило по переданным данным."""


def number(value: float, name: str, minimum: float, maximum: float, *, positive: bool = False) -> float:
    """Принять конечное вещественное число в заданном замкнутом диапазоне."""
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(f"{name}: требуется число, получено {type(value).__name__}")
    try:
        result = float(value)
    except (OverflowError, ValueError) as error:
        raise ClinicalInputError(f"{name}: число не представимо конечным float") from error
    if not isfinite(result) or not minimum <= result <= maximum or (positive and result <= 0):
        interval = f"({minimum}, {maximum}]" if positive and minimum == 0 else f"[{minimum}, {maximum}]"
        raise ClinicalInputError(f"{name}: ожидается конечное значение в {interval}")
    return result


def integer(value: int, name: str, minimum: int, maximum: int) -> int:
    """Проверить целочисленное значение; bool и дробные float не принимаются."""
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise TypeError(f"{name}: требуется целое число")
    if not minimum <= value <= maximum:
        raise ClinicalInputError(f"{name}: ожидается целое в [{minimum}, {maximum}]")
    return int(value)


def boolean(value: bool, name: str) -> bool:
    """Проверить настоящий bool, исключив строки, числа и None."""
    if type(value) is not bool:
        raise TypeError(f"{name}: требуется True или False")
    return value


def choice(value: str, name: str, options: Sequence[str]) -> str:
    """Проверить явно перечисленный вариант без молчаливого исправления строки."""
    if not isinstance(value, str):
        raise TypeError(f"{name}: требуется строка")
    if value not in options:
        raise ClinicalInputError(f"{name}: допустимы {', '.join(options)}")
    return value


def items(values: Sequence, name: str, length: int) -> tuple:
    """Проверить последовательность точной длины без потребления генератора."""
    if isinstance(values, (str, bytes, bytearray, memoryview)) or not isinstance(values, Sequence):
        raise TypeError(f"{name}: требуется список или кортеж")
    if len(values) != length:
        raise ClinicalInputError(f"{name}: требуется ровно {length} элементов, получено {len(values)}")
    return tuple(values)


def scores(values: Sequence[int], name: str, length: int, minimum: int, maximum: int) -> tuple[int, ...]:
    """Проверить каждый пункт шкалы, не заменяя пропуски нулем."""
    return tuple(integer(value, f"{name}[{index}]", minimum, maximum)
                 for index, value in enumerate(items(values, name, length), start=1))


def flags(values: Mapping[str, bool | None], expected: Sequence[str]) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Проверить полный набор факторов: None обозначает известный пропуск."""
    if not isinstance(values, Mapping):
        raise TypeError("factors: требуется словарь")
    if set(values) != set(expected):
        missing, extra = set(expected) - set(values), set(values) - set(expected)
        raise ClinicalInputError(f"factors: отсутствуют ключи {sorted(missing)}; лишние ключи {sorted(extra)}")
    for name, value in values.items():
        if value is not None:
            boolean(value, name)
    return (tuple(name for name in expected if values[name] is True),
            tuple(name for name in expected if values[name] is None))
