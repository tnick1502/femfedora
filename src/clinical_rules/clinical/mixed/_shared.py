"""Общие внутренние проверки; алгоритмы шкал находятся в отдельных папках."""

from __future__ import annotations




def _any_known(*values: bool | None) -> bool | None:
    """Логическое ИЛИ с сохранением неопределенности."""
    return True if any(value is True for value in values) else None if None in values else False
