"""«Что сделать» — единый реестр задач недели из трёх источников:

  1. флаги, которые просят измерить (давление при головной боли)        -> приоритет 0
  2. таймлайн: просрочено / нет на этой неделе / скоро                  -> 1, 2, 4
  3. риски и условия, которым не хватает данных                         -> 3
     (вход -> концепт -> проверка из checks.yaml, которая его собирает)

Задача = проверка из checks.yaml, поэтому один и тот же анализ или анкета не дублируются:
«Анамнез» один, а в why перечислено, кому он нужен.
"""

from __future__ import annotations

import re

TIMELINE_PRIORITY = {"overdue": 1, "missing": 2}


def _why(e: dict, check: dict) -> str:
    if e["status"] == "overdue":
        return f"просрочено ({e['period']} нед.)"
    fresh = str(check.get("fresh", "window"))
    if fresh == "once":
        return "ещё нет данных"
    if fresh != "window":
        days = re.match(r"\d+", fresh).group()
        return f"нет за последние {days} дн."
    return f"нужно до конца {e['period']} нед."


def build(kb, s: dict, risk_titles: dict[str, str]) -> list[dict]:
    tasks: dict[str, dict] = {}
    latest = s["latest"]

    def add(tid, title, kind, priority, why, concepts=(), text=None):
        t = tasks.setdefault(tid, {"id": tid, "title": title, "kind": kind, "priority": priority, "why": [],
                                   "concepts": [], "text": text})
        t["priority"] = min(t["priority"], priority)
        t["why"] += [w for w in why if w not in t["why"]]
        t["concepts"] += [c for c in concepts if c not in t["concepts"]]

    def add_check(check_id, priority, why, concepts=(), row=None):
        c = kb.checks.get(check_id) or row                    # row — пункт врача (careplan.custom), его нет в KB
        add(check_id, c["title"], c["kind"], priority, why, concepts, c.get("patient_text"))

    def need(names, priority, why):
        """Входы, которых не хватает -> проверки, которые их собирают."""
        for name in names:
            for concept, checks in kb.collected_by(name):
                if concept == "dating.lmp" and (s["week"] is not None or s["dating"]["unresolved"]):
                    continue
                if checks and concept not in latest:
                    add_check(checks[0], priority, why, [kb.concepts[concept]["label"]])

    if s["week"] is None and not s["antenatal_closed"]:
        if s["dating"]["unresolved"]:
            add("dating.review", "Уточнить датировку у врача", "review", 0, ["нужно согласовать имеющиеся данные"])
        elif "dating" in kb.checks:
            add_check("dating", 0, ["без срока не считается неделя"])
    hb = latest.get("lab.hb")
    needs_hb_context = any(r["component_id"] == "calc.anaemia_who" and r["status"] == "INSUFFICIENT_DATA"
                           and "lab.hb" in r["missing"] for r in s["risks"])
    if hb and needs_hb_context:
        add("review.hb_metadata", "Уточнить методику результата гемоглобина", "review", 3,
            ["для оценки диапазона нужна информация о лабораторной поправке"])
    for p in s["pending_checks"]:
        add(f"alert:{p['rule_id']}", p["text"], "measurement", 0, ["красный флаг ждёт измерения"])
    for e in s["timeline"]:
        if e["status"] in TIMELINE_PRIORITY:
            check = kb.checks.get(e["check_id"], {})
            labels = [kb.concepts[c]["label"] for c in e.get("missing_facts", []) if c in kb.concepts]
            add_check(e["check_id"], TIMELINE_PRIORITY[e["status"]], [_why(e, check)],
                      labels if check.get("need") == "all" else [], row=e)
        elif e["status"] == "needs_info":
            need(e.get("missing_facts", []), 3, [f"условие: {e['title']}"])
        elif e.get("starts_in_weeks") is not None and e["status"] == "planned":
            add_check(e["check_id"], 4, [f"скоро ({e['period']} нед.)"], row=e)
    for r in s["risks"]:
        if r["status"] == "INSUFFICIENT_DATA" and r["mode"] != "SHADOW":   # теневые модели не тревожат пациентку
            need(r["missing"], 3, [f"нужно для: {risk_titles.get(r['component_id'], r['title'])}"])
    return sorted(tasks.values(), key=lambda t: (t["priority"], t["title"]))
