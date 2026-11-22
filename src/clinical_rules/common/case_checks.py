"""Проверки переносимых синтетических примеров; не клиническая валидация."""

from __future__ import annotations

from dataclasses import asdict, is_dataclass
from datetime import date
from math import isclose
from typing import Callable

from .validation import ClinicalInputError


def _decode_argument(value: object) -> object:
    """Преобразовать только явную метку даты из файла тестовых случаев."""
    if isinstance(value, dict):
        if set(value) == {"__date__"}:
            return date.fromisoformat(value["__date__"])
        return {key: _decode_argument(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_decode_argument(item) for item in value]
    return value


def _normalise_result(value: object) -> object:
    """Представить результат в формате сохраняемого примера JSON."""
    if is_dataclass(value):
        return _normalise_result(asdict(value))
    if type(value) is date:
        return value.isoformat()
    if isinstance(value, dict):
        return {key: _normalise_result(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_normalise_result(item) for item in value]
    return value


def _assert_expected(actual: object, expected: object) -> None:
    """Сравнить явно заданные поля; числа — с допуском вычислений float."""
    if isinstance(expected, dict):
        assert isinstance(actual, dict), (actual, expected)
        for key, item in expected.items():
            assert key in actual, key
            _assert_expected(actual[key], item)
    elif isinstance(expected, list):
        assert isinstance(actual, list) and len(actual) == len(expected)
        for observed, item in zip(actual, expected):
            _assert_expected(observed, item)
    elif isinstance(expected, bool):
        assert type(actual) is bool and actual is expected, (actual, expected)
    elif isinstance(expected, (int, float)):
        assert isinstance(actual, (int, float)) and not isinstance(actual, bool)
        assert isclose(actual, expected, rel_tol=1e-12, abs_tol=1e-12), (actual, expected)
    else:
        assert actual == expected, (actual, expected)


def _check_case(function: Callable[..., object], case: dict) -> None:
    """Проверить ручной ожидаемый результат или конкретный тип ошибки."""
    arguments = _decode_argument(case["arguments"])
    if "raises" in case:
        expected_error = {"ClinicalInputError": ClinicalInputError, "TypeError": TypeError}[case["raises"]]
        try:
            function(**arguments)
        except expected_error:
            return
        raise AssertionError("Ожидаемая ошибка не возникла: " + case["raises"])
    actual = _normalise_result(function(**arguments))
    _assert_expected(actual, case["expected"])
