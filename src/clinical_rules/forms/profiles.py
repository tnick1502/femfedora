"""Продуктовая применимость форм отдельно от проверки формул и клинического допуска."""

from __future__ import annotations

import json
from pathlib import Path

from ..common.validation import ClinicalInputError

_ROOT = Path(__file__).resolve().parent


def load_form_selection() -> dict:
    """Загрузить полное распределение форм, запрещая пропуски и повторения.

    :return: продуктовые профили и решения по всем формам исходного каталога
    """
    selection = json.loads((_ROOT / "selection.json").read_text(encoding="utf-8"))
    rows = json.loads((_ROOT / "index.json").read_text(encoding="utf-8"))
    records = selection["forms"]
    ids = [row["id"] for row in records]
    if len(ids) != len(set(ids)) or set(ids) != {row["id"] for row in rows}:
        raise ClinicalInputError("Продуктовые профили должны покрывать весь каталог ровно один раз")
    if any(row["profile"] not in selection["profiles"] or not row["reason_ru"] for row in records):
        raise ClinicalInputError("У каждой формы нужны известный профиль и причина отбора")
    return selection


def get_form_selection(form_id: str) -> dict:
    """Получить причину включения или отделения конкретной формы.

    :param form_id: точный идентификатор формы
    :return: новая запись с профилем, этапами применения и причиной решения
    """
    record = next((row for row in load_form_selection()["forms"] if row["id"] == form_id), None)
    if record is None:
        raise ClinicalInputError(f"Неизвестная форма: {form_id}")
    return record


def list_profile_forms(*, profile: str = "pregnancy", russian_only: bool = False) -> tuple[dict, ...]:
    """Выбрать продуктовый каталог, сохранив прежний полный библиотечный API.

    :param profile: продуктовая группа или all для проверки всей библиотеки
    :param russian_only: дополнительно ограничить документированными российскими версиями
    :return: отдельные записи исходного индекса с неизменными путями функций и форм
    """
    from .runtime import list_forms

    selection = load_form_selection()
    if profile != "all" and profile not in selection["profiles"]:
        raise ClinicalInputError(f"Неизвестный продуктовый профиль: {profile}")
    selected = {row["id"] for row in selection["forms"] if row["profile"] == profile}
    return tuple(row for row in list_forms(russian_only=russian_only)
                 if profile == "all" or row["id"] in selected)
