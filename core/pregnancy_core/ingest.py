"""Проверка входящего факта: концепт, единица, тип, диапазон, время. Без БД.

Одинаково для всех источников (приложение, лаборатория, кольцо, врач):
  * концепт должен быть в concepts.yaml; анкету (type: form) проверяет её форма из clinical_rules;
  * если у концепта есть каноничная единица — unit обязателен и приводится к ней (g/dL -> g/L);
  * диапазон проверяется после приведения;
  * observed_at — с часовым поясом и не в будущем;
  * sources у концепта — кто вправе его писать (план ведения — только врач);
  * source_ref обязателен: по нему повтор распознаётся как дубль, а новое значение — как исправление.
"""

from __future__ import annotations

from datetime import date, datetime, timedelta
import math

from .ga import _edd_from
from .timeline_inputs import PAYLOADS, normalize_payload

CLOCK_SKEW = timedelta(minutes=5)


class IngestError(ValueError):
    pass


def normalize(o: dict, kb, now: datetime) -> dict:
    for key in ("concept", "observed_at", "source_ref"):
        if not o.get(key):
            raise IngestError(f"нет поля {key}")
    spec = kb.concepts.get(o["concept"])
    if spec is None or spec.get("internal"):
        raise IngestError(f"неизвестный концепт {o['concept']}")
    source = o.get("source", "app")
    if spec.get("sources") and source not in spec["sources"]:
        raise IngestError(f"{o['concept']} принимается только от {spec['sources']}, пришло от {source!r}")
    try:
        observed = datetime.fromisoformat(o["observed_at"]) if isinstance(o["observed_at"], str) else o["observed_at"]
    except (TypeError, ValueError):
        raise IngestError("observed_at: не ISO-дата") from None
    if not isinstance(observed, datetime):
        raise IngestError("observed_at: требуется datetime или строка ISO")
    if observed.tzinfo is None or observed.utcoffset() is None:
        raise IngestError("observed_at без часового пояса")
    if observed > now + CLOCK_SKEW:
        raise IngestError("observed_at в будущем")
    status = o.get("status", "final")
    if status not in ("final", "entered_in_error"):
        raise IngestError("status: final или entered_in_error")
    expected = o.get("expected_facts_seq")
    if expected is not None and (type(expected) is not int or expected < 0):
        raise IngestError("expected_facts_seq: ожидается неотрицательное целое число")
    value, raw = o.get("value"), None
    metadata = o.get("metadata") or {}
    allowed_metadata = {"lab.hb": {"altitude_adjusted"}, "lab.ogtt": {"venous_plasma", "preparation_valid"}}
    if metadata and (source not in ("doctor", "lab") or not isinstance(metadata, dict)
                     or set(metadata) - allowed_metadata.get(o["concept"], set())
                     or any(type(v) is not bool for v in metadata.values())):
        raise IngestError("недопустимые метаданные лабораторного результата")
    if status == "final":
        value, raw = _convert(value, o.get("unit"), spec)
        if o["concept"] == "form.calculate_epds" and isinstance(value, dict) and "item_scores_10" in value:
            value = {f"item_scores_{i:02}": None for i in range(1, 11)} | value
        check_value(value, spec)
        if o["concept"].startswith("dating."):
            if o["concept"] == "dating.us" and value.get("dating_method") and source not in ("doctor", "lab"):
                raise IngestError("метод клинической датировки подтверждает врач или мединтеграция")
            try:
                _edd_from(o["concept"].split(".", 1)[1], value)
            except (OverflowError, ValueError):
                raise IngestError("недопустимая дата или срок датировки") from None
        if o["concept"] in PAYLOADS:
            if observed > now:
                raise IngestError("событие календаря не может быть зарегистрировано до наступления")
            try:
                value = normalize_payload(o["concept"], value, kb.timeline, source)
                if o["concept"] == "timeline.result" and value["reported_at"]:
                    reported = datetime.fromisoformat(value["reported_at"])
                    if not observed <= reported <= now:
                        raise ValueError("reported_at должен быть между забором и текущим временем")
            except ValueError as error:
                raise IngestError(str(error)) from None
    return {"concept": o["concept"], "value": value, "raw": raw, "observed_at": observed.isoformat(),
            "source": source, "source_ref": str(o["source_ref"]), "status": status, "metadata": metadata,
            "expected_facts_seq": expected}


def _convert(value, unit: str | None, spec: dict):
    canonical = spec.get("unit")
    if canonical is None:
        if unit is not None:
            raise IngestError(f"concept has no unit, got {unit!r}")
        return value, None
    if unit is None:
        raise IngestError(f"unit is required (canonical {canonical!r})")
    if unit == canonical:
        return value, None
    factor = spec.get("convert", {}).get(unit)
    if factor is None:
        raise IngestError(f"unit {unit!r} not accepted; use {canonical!r} or one of {sorted(spec.get('convert', {}))}")
    raw = {"value": value, "unit": unit}
    if isinstance(value, bool) or not isinstance(value, (int, float, dict)):
        raise IngestError("only numeric values can be converted")
    if isinstance(value, dict):
        return {k: round(v * factor, 4) if isinstance(v, (int, float)) and not isinstance(v, bool) else v
                for k, v in value.items()}, raw
    return round(value * factor, 4), raw


def check_value(value, spec: dict) -> None:
    t = spec["type"]
    if t == "tri":
        if type(value) is not bool and value != "unknown":
            raise IngestError("expected true / false / 'unknown'")
    elif t == "bool":
        if not isinstance(value, bool):
            raise IngestError("expected boolean")
    elif t == "number":
        _number(value, spec, "value")
    elif t == "enum":
        if value not in spec["values"]:
            raise IngestError(f"expected one of {spec['values']}")
    elif t == "date":
        try:
            date.fromisoformat(value)
        except (TypeError, ValueError):
            raise IngestError("expected ISO date") from None
    elif t == "object":
        if not isinstance(value, dict):
            raise IngestError("expected object")
        unknown = set(value) - set(spec.get("fields", {}))
        if unknown:
            raise IngestError(f"unknown fields {sorted(unknown)}")
        for name, fs in spec.get("fields", {}).items():
            if name not in value:
                if fs.get("required", True):
                    raise IngestError(f"missing field {name}")
                continue
            ftype = fs.get("type", "number")
            if ftype in ("number", "integer"):
                _number(value[name], fs, name)
                if ftype == "integer" and type(value[name]) is not int:
                    raise IngestError(f"{name}: ожидается целое число")
            elif ftype == "bool" and type(value[name]) is not bool:
                raise IngestError(f"{name}: ожидается true или false")
            elif ftype == "date":
                check_value(value[name], {"type": "date"})
            elif ftype == "str" and not isinstance(value[name], str):
                raise IngestError(f"{name}: expected string")
            elif ftype == "enum" and value[name] not in fs["values"]:
                raise IngestError(f"{name}: expected one of {fs['values']}")
    elif t == "form":                                    # анкета: проверяет сама форма clinical_rules
        from . import clinical
        if not isinstance(value, dict):
            raise IngestError("анкета: ожидается {поле формы: ответ}")
        try:
            clinical.check_answers(spec["form"], value)
        except (TypeError, ValueError) as e:
            raise IngestError(f"анкета {spec['form']}: {e}") from None
    elif t != "any":
        raise IngestError(f"concept type {t} not supported")


def _number(v, spec: dict, name: str) -> None:
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        raise IngestError(f"{name}: expected number")
    try:
        finite = math.isfinite(v)
    except OverflowError:
        finite = False
    if not finite:
        raise IngestError(f"{name}: NaN и бесконечности недопустимы")
    if ("min" in spec and v < spec["min"]) or ("max" in spec and v > spec["max"]):
        raise IngestError(f"{name}={v} outside plausible range {spec.get('min')}–{spec.get('max')}")
