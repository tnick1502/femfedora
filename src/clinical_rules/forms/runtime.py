"""Безопасная загрузка YAML и сборка параметров без eval и пересчета единиц."""

from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
from datetime import date
from importlib import import_module
import inspect
import json
import math
from numbers import Real
from pathlib import Path
import re

from ..common.validation import ClinicalInputError

_BASE = Path(__file__).resolve().parents[1]
_MISSING = object()


def list_forms(*, russian_only: bool = False) -> tuple[dict, ...]:
    """Перечислить готовые формы; российский фильтр относится к версии профиля.

    :param russian_only: True — только документированные российские профили
    :return: новые записи индекса с путями и каноническими функциями
    """
    if type(russian_only) is not bool:
        raise TypeError("russian_only: требуется bool")
    rows = json.loads((_BASE / "forms/index.json").read_text(encoding="utf-8"))
    return tuple(row for row in rows if not russian_only or row["russian_guidelines"])


def get_form(form_id: str) -> dict:
    """Прочитать одну YAML-форму из проверенного индекса пакета.

    :param form_id: точный идентификатор функции из list_forms
    :return: отдельный словарь; для чтения YAML необходим пакет PyYAML
    """
    if not isinstance(form_id, str):
        raise TypeError("form_id: требуется строка")
    record = next((row for row in list_forms() if row["id"] == form_id), None)
    if record is None:
        raise ClinicalInputError(f"Неизвестная форма: {form_id}")
    path = (_BASE / record["path"]).resolve()
    if not path.is_relative_to(_BASE):
        raise ClinicalInputError("Путь формы выходит за пределы пакета")
    try:
        import yaml
    except ImportError as error:
        raise ImportError("Для YAML-форм установите PyYAML; сами калькуляторы используют стандартную библиотеку") from error

    class _UniqueKeyLoader(yaml.SafeLoader):
        """Не допускать неоднозначных повторяющихся ключей в YAML."""

    def construct_mapping(loader, node, deep=False):
        result = {}
        for key_node, value_node in node.value:
            key = loader.construct_object(key_node, deep=deep)
            if key in result:
                raise ClinicalInputError(f"Повторный ключ YAML: {key}")
            result[key] = loader.construct_object(value_node, deep=deep)
        return result

    _UniqueKeyLoader.add_constructor(yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, construct_mapping)
    form = yaml.load(path.read_text(encoding="utf-8"), Loader=_UniqueKeyLoader)
    if form["id"] != form_id or form["function"]["import_path"] != record["function"]:
        raise ClinicalInputError("Форма не соответствует канонической записи индекса")
    return form


def _same_value(first: object, second: object) -> bool:
    """Различать bool, число и строковый код при проверке варианта ответа."""
    if isinstance(first, bool) or isinstance(second, bool):
        return type(first) is type(second) and first == second
    return first == second


def _read_value(field: dict, submitted: object) -> object:
    """Проверить один ответ, сохранив явную неизвестность и единицу лаборатории."""
    identifier = field["id"]
    schema = field["answer"]
    if submitted is None:
        if schema["nullable"]:
            return None
        raise ClinicalInputError(f"{identifier}: неизвестный ответ недопустим")
    value = submitted
    if field.get("submission_format") == "quantity":
        if not isinstance(submitted, Mapping) or set(submitted) != {"value", "unit"}:
            raise ClinicalInputError(f"{identifier}: для анализа нужны value и unit")
        if submitted["unit"] != field["unit"]["code"]:
            raise ClinicalInputError(f"{identifier}: требуется единица {field['unit']['label']}; автоматического перевода нет")
        value = submitted["value"]
        if value is None:
            raise ClinicalInputError(f"{identifier}: отсутствие анализа передается null для всего ответа")
    kind = schema["type"]
    if kind == "boolean":
        if type(value) is not bool:
            raise TypeError(f"{identifier}: требуется Да/Нет, а не строка или число")
    elif kind in ("number", "integer"):
        if isinstance(value, bool) or not isinstance(value, Real):
            raise TypeError(f"{identifier}: требуется число")
        if kind == "integer" and not isinstance(value, int):
            raise TypeError(f"{identifier}: требуется целое число")
        try:
            finite = math.isfinite(value)
        except (OverflowError, ValueError) as error:
            raise ClinicalInputError(f"{identifier}: число не представимо конечным значением") from error
        if not finite:
            raise ClinicalInputError(f"{identifier}: NaN и бесконечности недопустимы")
        for key, comparator in (
            ("minimum", lambda bound: value >= bound),
            ("maximum", lambda bound: value <= bound),
            ("exclusive_minimum", lambda bound: value > bound),
        ):
            if key in schema and not comparator(schema[key]):
                raise ClinicalInputError(f"{identifier}: нарушена граница {key}={schema[key]}")
    elif kind == "string":
        if not isinstance(value, str):
            raise TypeError(f"{identifier}: требуется строка")
        checked = value.strip() if schema.get("strip_for_validation") else value
        if len(checked) < schema.get("min_length", 0):
            raise ClinicalInputError(f"{identifier}: пустой ответ недопустим")
    elif kind == "date":
        if type(value) is not date:
            if not isinstance(value, str) or not re.fullmatch(r"\d{4}-\d{2}-\d{2}", value):
                raise TypeError(f"{identifier}: требуется календарная дата YYYY-MM-DD без времени")
            try:
                value = date.fromisoformat(value)
            except ValueError as error:
                raise ClinicalInputError(f"{identifier}: несуществующая дата") from error
    else:
        raise ClinicalInputError(f"Неизвестный тип поля {identifier}: {kind}")
    if "options" in schema and not any(_same_value(value, option["value"]) for option in schema["options"]):
        raise ClinicalInputError(f"{identifier}: ответ отсутствует среди допустимых вариантов")
    return value


def _evaluate(node: dict, answers: Mapping[str, object]) -> object:
    """Выполнить только перечисленные операции декларативного правила."""
    if "answer" in node:
        return answers.get(node["answer"], _MISSING)
    if "value" in node:
        return node["value"]
    operation = node["op"]
    arguments = node["args"]
    if operation == "all":
        return all(_evaluate(item, answers) is True for item in arguments)
    if operation == "any":
        return any(_evaluate(item, answers) is True for item in arguments)
    if operation == "not":
        return not _evaluate(arguments[0], answers)
    if operation == "implies":
        return not _evaluate(arguments[0], answers) or _evaluate(arguments[1], answers)
    values = [_evaluate(item, answers) for item in arguments]
    if any(value is _MISSING for value in values):
        raise ClinicalInputError("Правило ссылается на отсутствующий ответ")
    if operation == "eq":
        return _same_value(values[0], values[1])
    if operation == "ne":
        return not _same_value(values[0], values[1])
    if any(value is None for value in values):
        return False
    operations = {
        "gt": lambda: values[0] > values[1],
        "gte": lambda: values[0] >= values[1],
        "lt": lambda: values[0] < values[1],
        "lte": lambda: values[0] <= values[1],
        "add": lambda: sum(values),
        "mul": lambda: math.prod(values),
        "sub": lambda: values[0] - values[1],
        "max": lambda: max(values),
    }
    if operation not in operations:
        raise ClinicalInputError(f"Недопустимая операция правила: {operation}")
    return operations[operation]()


def prepare_arguments(form_id: str, answers: Mapping[str, object]) -> dict:
    """Проверить заполнение формы и собрать именованные аргументы Python.

    :param form_id: идентификатор формы
    :param answers: field_id → ответ; анализ — {value: число, unit: код единицы},
        отсутствие анализа — null; нули и False не считаются пропусками
    :return: параметры с массивами в исходном порядке и словарями по точным ключам
    """
    form = get_form(form_id)
    if not isinstance(answers, Mapping):
        raise TypeError("answers: требуется словарь")
    field_ids = {field["id"] for field in form["fields"]}
    if set(answers) - field_ids:
        raise ClinicalInputError("Неизвестные поля ответа: " + repr(set(answers) - field_ids))
    arguments = deepcopy(form["function"]["fixed_arguments"])
    for parameter, container in form["function"]["containers"].items():
        arguments[parameter] = [None] * container["length"] if container["type"] == "array" else {}
    checked = {}
    for field in form["fields"]:
        identifier = field["id"]
        condition = field.get("visible_when")
        visible = condition is None or _same_value(answers.get(condition["answer"], _MISSING), condition["equals"])
        if not visible:
            if identifier in answers:
                raise ClinicalInputError(f"{identifier}: поле не относится к выбранному варианту формы")
            if field.get("inactive_value_required"):
                checked[identifier] = field["inactive_value"]
            else:
                continue
        else:
            if identifier not in answers:
                raise ClinicalInputError(f"{identifier}: требуется явный ответ, в том числе null для неизвестности")
            checked[identifier] = _read_value(field, answers[identifier])
        binding = field["binding"]
        if binding is None:
            continue
        if len(binding) == 1:
            arguments[binding[0]] = checked[identifier]
        else:
            arguments[binding[0]][binding[1]] = checked[identifier]
    for parameter, container in form["function"]["containers"].items():
        if container["type"] != "object":
            continue
        if "keys_by_answer" in container:
            selector = container["keys_by_answer"]
            expected = selector["values"].get(checked.get(selector["field"]), [])
        else:
            expected = container["keys"]
        if set(arguments[parameter]) != set(expected):
            raise ClinicalInputError(f"{parameter}: заполнены не все предусмотренные ключи")
    for rule in form["rules"]:
        if _evaluate(rule["assertion"], checked) is not True:
            raise ClinicalInputError(rule["description_ru"])
    # Binding checks the public function signature before the actual clinical calculation.
    module, name = form["function"]["import_path"].rsplit(".", 1)
    function = getattr(import_module(module), name)
    inspect.signature(function).bind(**arguments)
    return arguments


def calculate_from_form(form_id: str, answers: Mapping[str, object]) -> object:
    """Выполнить каноническую функцию по проверенным ответам YAML-формы.

    :param form_id: идентификатор формы из индекса пакета
    :param answers: ответы в формате prepare_arguments
    :return: неизмененный результат исходного калькулятора или шкалы
    """
    form = get_form(form_id)
    arguments = prepare_arguments(form_id, answers)
    module, name = form["function"]["import_path"].rsplit(".", 1)
    return getattr(import_module(module), name)(**arguments)
