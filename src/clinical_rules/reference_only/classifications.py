"""Справочные описания ручных классификаций исходного сайта."""

from __future__ import annotations


from ..common.validation import choice, integer


def describe_baden_walker_stage(observed_stage: int) -> str:
    """Вернуть описание визуально установленной стадии Baden–Walker.

    :param observed_stage: вручную установленная стадия, целое 0–4
    :return: описание; не пересчет из POP-Q и не автоматическое распознавание
    """
    stage = integer(observed_stage, "observed_stage", 0, 4)
    return ("Пролапс отсутствует.", "Опущение до половины расстояния к гимену.",
            "Ведущая точка достигает гимена.", "Выход за гимен до половины длины влагалища.",
            "Полное выпадение.")[stage]


def describe_ludwig_pattern(observed_pattern: str) -> str:
    """Проверить ручной выбор иллюстрации алопеции из архива Fomin.

    На сайте под заголовком Ludwig размещены также расширенные паттерны.

    :param observed_pattern: I-1, I-2, I-3, I-4, II-1, II-2, III, total или frontal
    :return: выбранный паттерн; диагноз и причина выпадения волос не определяются
    """
    return choice(observed_pattern, "observed_pattern", ("I-1", "I-2", "I-3", "I-4", "II-1", "II-2", "III", "total", "frontal"))
