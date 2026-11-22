"""Временной модуль: неделя -> активные периоды -> что должно быть, что есть, чего нет.

Шаблон «когда что» хранится один раз в timeline.yaml. Для беременности всё вычисляется:
хранятся только факты (результаты, отказы/переносы, задачи врача).
"""

from __future__ import annotations

import re

from .conditions import evaluate, usable


def period_days(p: dict) -> tuple[int, int]:
    a, b = p["weeks"]
    return a * 7, b * 7 + 6


def label(p: dict) -> str:
    a, b = p["weeks"]
    return f"{a}" if a == b else f"{a}–{b}"


def active_periods(kb, week: int | None) -> list[dict]:
    if week is None:
        return []
    return [p for p in kb.timeline["periods"] if p["weeks"][0] <= week <= p["weeks"][1]]


def trimester(kb, week: int) -> int:
    return next(int(n) for n, (a, b) in kb.timeline["trimesters"].items() if a <= week <= b)


def active_risks(kb, week: int | None) -> dict[str, str]:
    """component_id -> период, к которому он прикреплён сейчас (первый подходящий)."""
    out: dict[str, str] = {}
    for p in active_periods(kb, week):
        for r in p["risks"]:
            out.setdefault(r, label(p))
    return out


def expectations(kb, ctx) -> list[dict]:
    week = None if ctx.ga_days is None else ctx.ga_days // 7
    pol = kb.policy["timeline"]
    tol, horizon = pol["accept_tolerance_days"], pol["upcoming_weeks"]
    actions = {o["value"]["item"]: o for o in ctx.facts("careplan.action")}
    attachments = [(kb.checks[c], p) for p in kb.timeline["periods"] for c in p["expect"]]
    attachments += [(_custom_check(o), _custom_period(o)) for o in ctx.facts("careplan.custom")]
    assigned, late = _assign_window_evidence(attachments, ctx, tol)
    rows = []
    for check, p in attachments:
        lo, hi = period_days(p)
        when = "future" if week is None or week < p["weeks"][0] else "past" if week > p["weeks"][1] else "now"
        fresh = str(check.get("fresh", "window"))
        if fresh != "window" and when != "now":
            continue                      # «давление за неделю» имеет смысл только в текущем периоде
        row = {"id": f"{check['id']}@{p['id']}", "check_id": check["id"], "kind": check["kind"],
               "title": check["title"], "period": label(p), "when": when}
        evidence, missing = _evidence(check, fresh, assigned.get(row["id"], []), ctx)
        applies = evaluate(check.get("applies_if"), ctx)
        action = actions.get(row["id"]) or actions.get(check["id"])
        if not missing:
            row.update(status="present", evidence=evidence)
            if row["id"] in late:
                row["late"] = True                              # сдано, но позже окна
        elif applies.value is False:
            row.update(status="not_applicable")
        elif applies.value is None:
            row.update(status="needs_info", missing_facts=applies.unknown)
        elif action and action["value"]["action"] == "declined":
            row.update(status="declined", reason=action["value"].get("reason"), evidence=[action["id"]])
        elif action and action["value"]["action"] == "deferred" and action["value"].get("until", "") > ctx.today.isoformat():
            row.update(status="deferred", reason=action["value"].get("reason"), until=action["value"]["until"],
                       evidence=[action["id"]])            # перенос до даты; после неё — снова обычный статус
        elif week is None:
            row.update(status="needs_info", missing_facts=["dating"])
        elif when == "future":
            row.update(status="planned", missing_facts=missing)
        elif when == "now":
            row.update(status="missing", missing_facts=missing, evidence=evidence)
            if fresh == "window":
                row["weeks_left"] = p["weeks"][1] - week
        else:
            row.update(status="overdue", missing_facts=missing)
        if when == "future" and week is not None and p["weeks"][0] - week <= horizon:
            row["starts_in_weeks"] = p["weeks"][0] - week       # «скоро»
        rows.append(row)
    order = {"overdue": 0, "missing": 1, "needs_info": 2, "present": 3, "planned": 4, "deferred": 5,
             "declined": 6, "not_applicable": 7}
    return sorted(rows, key=lambda r: ({"now": 0, "past": 1, "future": 2}[r["when"]], order[r["status"]], r["id"]))


def _evidence(check: dict, fresh: str, window_facts: list[dict], ctx) -> tuple[list[int], list[str]]:
    """Какие факты закрывают проверку и каких концептов не хватает."""
    found: dict[str, list[int]] = {}
    for concept in check["facts"]:
        if fresh == "window":
            facts = [f for f in window_facts if f["concept"] == concept]
        elif fresh == "once":
            facts = ctx.facts(concept)
        else:
            facts = ctx.recent(concept, int(re.match(r"\d+", fresh).group()))
        facts = [f for f in facts if usable(f["value"])]
        if facts:
            found[concept] = [f["id"] for f in facts]
    missing = [c for c in check["facts"] if c not in found]
    if check.get("need", "any") == "any" and found:
        missing = []
    return sorted(i for ids in found.values() for i in ids), missing


def _assign_window_evidence(attachments, ctx, tol: int) -> tuple[dict[str, list[dict]], set[str]]:
    """Каждый факт закрывает не больше одного прикрепления той же проверки:
    1) то, в чьё окно он попал (или ближайшее в пределах допуска);
    2) иначе — последнее уже прошедшее незакрытое окно («сдано с опозданием»).
    Факт раньше всех окон (вне допуска) не засчитывается."""
    by_check: dict[str, list] = {}
    for check, p in attachments:
        if str(check.get("fresh", "window")) == "window":
            by_check.setdefault(check["id"], []).append((check, p))
    out: dict[str, list[dict]] = {}
    late: set[str] = set()
    for cid, items in by_check.items():
        leftovers = []
        for concept in items[0][0]["facts"]:
            for f in ctx.facts(concept):
                if f["ga_days"] is None or not usable(f["value"]):
                    continue
                best, dist = None, None
                for check, p in items:
                    lo, hi = period_days(p)
                    d = 0 if lo <= f["ga_days"] <= hi else min(abs(f["ga_days"] - lo), abs(f["ga_days"] - hi))
                    if d <= tol and (dist is None or d < dist):
                        best, dist = f"{cid}@{p['id']}", d
                if best:
                    out.setdefault(best, []).append(f)
                else:
                    leftovers.append(f)
        for f in sorted(leftovers, key=lambda f: f["ga_days"]):
            past = [f"{cid}@{p['id']}" for check, p in items if period_days(p)[1] < f["ga_days"]]
            open_ = [k for k in past if k not in out]
            if open_:
                key = open_[-1] if len(open_) == 1 else max(open_, key=lambda k: _end(items, k))
                out[key] = [f]
                late.add(key)
    return out, late


def _end(items, key: str) -> int:
    return next(period_days(p)[1] for check, p in items if f"{check['id']}@{p['id']}" == key)


def _custom_check(o: dict) -> dict:
    v = o["value"]
    return {"id": v["id"], "kind": "clinician", "title": v["title"], "facts": [v["satisfied_by"]], "fresh": "window"}


def _custom_period(o: dict) -> dict:
    v = o["value"]
    return {"id": "custom", "weeks": [int(v["from"]), int(v["to"])], "expect": [], "risks": [], "know": [], "typical": {}}


def typical_symptoms(kb, week: int | None) -> dict[str, str]:
    out: dict[str, str] = {}
    for p in active_periods(kb, week):
        out.update(p["typical"])
    return out
