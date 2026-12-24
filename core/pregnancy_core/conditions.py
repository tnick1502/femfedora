"""Маленький язык условий для базы знаний. Логика трёхзначная: True / False / None (неизвестно).

Неизвестное никогда не превращается в «нет»: незаполненный анамнез даёт None,
и вызывающий код решает — INSUFFICIENT_DATA, needs_info или «измерьте давление».

Листья (NAME — имя концепта из concepts.yaml или derived.*):
  {fact: anamnesis.chronic_hypertension, eq: true}          последнее значение
  {fact: bp, field: sys, within_days: 1, gte: 140}           любое измерение за N календарных дней
  {fact: person.rh, known: true}
  {ga: {gte: 20w0d, lt: 37w0d}}
  {symptom: headache, within_days: 2, min_severity: 2}       отмечен в дневнике (не отмечен = False)
  {symptom: regular_contractions, ga_at_report: {lt: 37w0d}, include_undated: true}
  {risk: score.pe_aspirin_factors, category_in: [HIGH]}
Комбинаторы: {all: [...]}, {any: [...]}, {not: {...}}
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .ga import parse_ga

MISSING = object()
OPS = {"eq": lambda a, b: a == b, "ne": lambda a, b: a != b, "gt": lambda a, b: a > b,
       "gte": lambda a, b: a >= b, "lt": lambda a, b: a < b, "lte": lambda a, b: a <= b, "in": lambda a, b: a in b}


@dataclass
class Result:
    value: bool | None
    because: list[str] = field(default_factory=list)   # сработавшие листья
    unknown: list[str] = field(default_factory=list)   # чего не хватило
    evidence: list[int] = field(default_factory=list)  # id фактов


def usable(v) -> bool:
    return v is not MISSING and v is not None and v != "unknown"


def _cmp(value, leaf: dict) -> bool | None:
    ops = [k for k in OPS if k in leaf]
    if not ops:
        raise ValueError(f"нет оператора сравнения в {leaf}")
    try:
        return all(OPS[k](value, leaf[k]) for k in ops)
    except TypeError:
        return None


def _desc(leaf: dict) -> str:
    return ", ".join(f"{k}={v}" for k, v in leaf.items())


def _merge(parts, attr):
    return list(dict.fromkeys(x for p in parts for x in getattr(p, attr)))


def evaluate(cond: dict | None, ctx, *, trigger_at=None) -> Result:
    if cond is None:
        return Result(True)
    if "all" in cond:
        parts = [evaluate(c, ctx, trigger_at=trigger_at) for c in cond["all"]]
        if any(p.value is False for p in parts):
            return Result(False)
        if any(p.value is None for p in parts):
            return Result(None, unknown=_merge(parts, "unknown"))
        return Result(True, _merge(parts, "because"), evidence=_merge(parts, "evidence"))
    if "any" in cond:
        parts = [evaluate(c, ctx, trigger_at=trigger_at) for c in cond["any"]]
        true = [p for p in parts if p.value is True]
        if true:
            return Result(True, _merge(true, "because"), evidence=_merge(true, "evidence"))
        if any(p.value is None for p in parts):
            return Result(None, unknown=_merge(parts, "unknown"))
        return Result(False)
    if "not" in cond:
        inner = evaluate(cond["not"], ctx, trigger_at=trigger_at)
        if inner.value is None:
            return inner
        return Result(not inner.value, [] if inner.value else [f"not({_desc(cond['not'])})"],
                      evidence=inner.evidence)
    return _leaf(cond, ctx, trigger_at)


def _row_ids(rows):
    return list(dict.fromkeys(i for row in rows for i in row.get("evidence_ids", [row["id"]])))


def _leaf(leaf: dict, ctx, trigger_at=None) -> Result:
    d = _desc(leaf)
    if "fact" in leaf:
        name, fld = leaf["fact"], leaf.get("field")
        if "within_days" in leaf or "within_hours" in leaf:
            if "within_hours" in leaf:
                n = leaf["within_hours"]
                obs, label = ctx.recent_hours(name, n), f"за {n} ч."
            else:
                n = leaf["within_days"]
                obs, label = ctx.recent(name, n), "сегодня" if n == 0 else f"за {n} дн."
            if leaf.get("after_trigger") and trigger_at is not None:
                obs = [o for o in obs if o["observed_at"] >= trigger_at]
                label = "после начала симптома"
            if not obs:
                return Result(None, unknown=[f"{name}: {label}"])
            evaluated = []
            for o in obs:
                value = o["value"].get(fld, MISSING) if fld and isinstance(o["value"], dict) else o["value"]
                evaluated.append((o, _cmp(value, leaf) if usable(value) else None))
            hits = [o for o, ok in evaluated if ok is True]
            checked_pair = leaf.get("after_trigger") and name == "bp" and any(
                isinstance(o["value"], dict) and {"sys", "dia"} <= o["value"].keys() for o in obs)
            if not hits and not checked_pair and any(ok is None for _, ok in evaluated):
                return Result(None, unknown=[name])
            return Result(bool(hits), [d] if hits else [],
                          evidence=_row_ids(hits or obs))
        value = ctx.value(name)
        if fld and isinstance(value, dict):
            value = value.get(fld, MISSING)
        if "known" in leaf:
            ok = usable(value) == leaf["known"]
            return Result(ok, [d] if ok else [], evidence=[o["id"] for o in ctx.facts(name)[-1:]])
        if not usable(value):
            return Result(None, unknown=[name])
        ok = _cmp(value, leaf)
        return Result(ok, [d] if ok else [], [] if ok is not None else [name],
                      evidence=[o["id"] for o in ctx.facts(name)[-1:]])
    if "ga" in leaf:
        if ctx.ga_days is None:
            return Result(None, unknown=["dating"])
        ok = _cmp(ctx.ga_days, {k: parse_ga(v) for k, v in leaf["ga"].items()})
        return Result(ok, [d] if ok else [])
    if "symptom" in leaf:
        concept = f"symptom.{leaf['symptom']}"
        reports = (ctx.recent_hours(concept, leaf["within_hours"]) if "within_hours" in leaf
                   else ctx.recent(concept, leaf.get("within_days", 3)))
        if "ga_at_report" in leaf:
            bounds = {k: parse_ga(v) for k, v in leaf["ga_at_report"].items()}
            reports = [r for r in reports if (leaf.get("include_undated", False) if r.get("ga_days") is None
                                              else _cmp(r["ga_days"], bounds))]
        if "min_severity" in leaf:
            reports = [r for r in reports if (r["value"] or {}).get("severity", 0) >= leaf["min_severity"]]
        if "field" in leaf:
            reports = [r for r in reports if _cmp(r["value"].get(leaf["field"], MISSING), leaf) is True]
        return Result(bool(reports), [d] if reports else [], evidence=_row_ids(reports))
    if "risk" in leaf:
        r = ctx.risk(leaf["risk"])
        if r is None or r.get("category") is None:
            return Result(None, unknown=[leaf["risk"]])
        ok = r["category"] in leaf["category_in"]
        return Result(ok, [d] if ok else [])
    raise ValueError(f"неизвестный лист условия: {leaf}")


def leaves(cond, kind: str) -> list[dict]:
    """Все листья одного вида — для проверки ссылок при загрузке базы знаний."""
    out: list[dict] = []
    if isinstance(cond, dict):
        if kind in cond and isinstance(cond[kind], str):
            out.append(cond)
        for v in cond.values():
            out += leaves(v, kind)
    elif isinstance(cond, list):
        for v in cond:
            out += leaves(v, kind)
    return out
