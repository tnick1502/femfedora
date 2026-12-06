"""build_state(факты, kb, компоненты, сегодня) -> PregnancyState. Один конвейер, без БД и часов.

Порядок шагов и есть зависимости между движками:
  1. датировка -> неделя и активные периоды таймлайна
  2. последние значения + derived
  3. противоречия в анамнезе
  4. риски, прикреплённые к активным периодам (+ запрошенные)
  5. что есть / чего нет по таймлайну (условия могут смотреть на категории рисков)
  6. красные флаги, просьбы измерить, оценка симптомов с учётом типичного для периода
  7. знания недели и единый список «что сделать»
"""

from __future__ import annotations

from collections import defaultdict
from datetime import date, timedelta

from . import rules, timeline, todo
from .conditions import MISSING, usable
from .ga import fmt_ga, ga_on, local_date, resolve_dating
from .model import PregnancyState
from .risk import evaluate_all

NOT_LATEST = ("symptom.", "careplan.", "dating.")


class Ctx:
    """Что видят правила, таймлайн и риски, пока собирается состояние."""

    def __init__(self, facts, state: dict, today: date, tz: str):
        self.state, self.today, self.tz = state, today, tz
        self._by = defaultdict(list)
        for f in facts:
            self._by[f["concept"]].append(f)

    @property
    def ga_days(self):
        return (self.state.get("week") or {}).get("ga_days")

    def value(self, name: str):
        if name.startswith("derived."):
            return self.state["derived"].get(name, MISSING)
        if name.startswith("ga."):
            week = self.state.get("week")
            return MISSING if week is None else {"ga.days": week["ga_days"], "ga.week": week["week"],
                                                 "ga.trimester": week["trimester"]}[name]
        latest = self.state["latest"].get(name)
        return latest["value"] if latest else MISSING

    def facts(self, concept: str) -> list[dict]:
        return self._by.get(concept, [])

    def facts_prefix(self, prefix: str) -> list[dict]:
        return sorted((f for c, fs in self._by.items() if c.startswith(prefix) for f in fs),
                      key=lambda f: (f["observed_at"], f["id"]))

    def within(self, fact: dict, days: int) -> bool:
        # календарные дни в поясе пациентки: состояние зависит от даты, а не от часа
        return local_date(fact["observed_at"], self.tz) >= self.today - timedelta(days=days)

    def recent(self, concept: str, days: int) -> list[dict]:
        return [f for f in self.facts(concept) if self.within(f, days)]

    def risk(self, component_id: str):
        return next((r for r in self.state.get("risks", []) if r["component_id"] == component_id
                     and r.get("mode") != "SHADOW" and r.get("status") == "OK"), None)


def _years(born: str, on: str) -> int:
    b, e = date.fromisoformat(born), date.fromisoformat(on)
    return e.year - b.year - ((e.month, e.day) < (b.month, b.day))


def derive(latest: dict, dating: dict) -> dict:
    v = lambda c: latest[c]["value"] if c in latest else None
    out = {}
    if dating["edd"] and usable(v("person.birth_date")):
        out["derived.age_at_edd"] = _years(v("person.birth_date"), dating["edd"])
    if usable(v("person.height_cm")) and usable(v("pregnancy.weight_pre_kg")):
        out["derived.bmi_pre"] = round(v("pregnancy.weight_pre_kg") / (v("person.height_cm") / 100) ** 2, 1)
    if dating["confidence"]:
        out["derived.dating_confidence"] = dating["confidence"]
    return out


def build_state(facts: list[dict], kb, components, *, today: date, tz: str, meta: dict | None = None,
                on_demand: tuple[str, ...] = ()) -> PregnancyState:
    facts = sorted((dict(f) for f in facts if f.get("status", "final") == "final"),
                   key=lambda f: (f["observed_at"], f["id"]))
    s: dict = {"meta": {**(meta or {}), "as_of_date": today.isoformat(), "kb_version": kb.version}}

    # 1. датировка -> неделя
    dating = resolve_dating([f for f in facts if f["concept"].startswith("dating.")], kb.policy["dating"])
    s["dating"] = dating
    edd = date.fromisoformat(dating["edd"]) if dating["edd"] else None
    for f in facts:
        f["ga_days"] = ga_on(edd, local_date(f["observed_at"], tz)) if edd else None
    ga = ga_on(edd, today) if edd else None
    week = None if ga is None else min(max(ga // 7, kb.timeline["weeks"][0]), kb.timeline["weeks"][1])
    s["week"] = None if ga is None else {
        "ga_days": ga, "label": fmt_ga(ga), "week": week, "trimester": timeline.trimester(kb, week),
        "periods": [p["id"] for p in timeline.active_periods(kb, week)]}

    # 2. последние значения
    s["latest"] = {f["concept"]: {"value": f["value"], "observed_at": f["observed_at"].isoformat(),
                                  "ga": fmt_ga(f["ga_days"]), "obs_id": f["id"], "source": f["source"]}
                   for f in facts if not f["concept"].startswith(NOT_LATEST)}
    s["derived"] = derive(s["latest"], dating)
    pol = kb.policy
    s["series"] = {c: [{"value": f["value"], "ga": fmt_ga(f["ga_days"]), "obs_id": f["id"]}
                       for f in facts if f["concept"] == c][-pol["series_max_points"]:] for c in pol["series_concepts"]}
    ctx = Ctx(facts, s, today, tz)

    # 3–4. противоречия, затем риски этой недели
    s["conflicts"] = rules.consistency(kb, ctx) + [
        {"rule_id": "dq.dating_conflict", "names": ["derived.dating_confidence"],
         "text": f"расхождение датировки {c['method']}: {c['diff_days']} дн."} for c in dating["conflicts"]]
    active = timeline.active_risks(kb, week)
    active.update({cid: "по запросу" for cid in on_demand if cid not in active})
    s["risks"] = evaluate_all(components, ctx, s["conflicts"], active)

    # 5–7. что есть / чего нет, флаги, симптомы, знания
    s["timeline"] = timeline.expectations(kb, ctx)
    s["alerts"], s["pending_checks"] = rules.alerts(kb, ctx)
    s["alerts"] += [{"rule_id": r["component_id"], "version": int(r["version"]) if r["version"].isdigit() else 1,
                     "level": "urgent", "because": r["reasons"], "evidence": [], "source_refs": [],
                     "text": next((c.urgent_text for c in components if c.id == r["component_id"] and c.urgent_text),
                                  "Результат требует срочной оценки специалистом. Свяжитесь с врачом сегодня.")}
                    for r in s["risks"] if r.get("urgent") and r["mode"] != "SHADOW"]   # «срочно» от калькулятора
    s["symptoms"] = rules.assess_symptoms(kb, ctx, s["alerts"], timeline.typical_symptoms(kb, week))
    s["knowledge"] = select_knowledge(kb, s, week)
    s["todo"] = todo.build(kb, s, {c.id: c.title for c in components})
    return PregnancyState.model_validate(s)


def select_knowledge(kb, s: dict, week: int | None) -> list[dict]:
    """Знания выбираются по состоянию — детерминированно, без векторного поиска."""
    refs = [(k, f"неделя {week}") for p in timeline.active_periods(kb, week) for k in p["know"]]
    refs += [(x["guide_id"], f"симптом {x['code']}") for x in s["symptoms"] if x.get("guide_id")]
    refs += [(a["rule_id"], "сработал красный флаг") for a in s["alerts"]]
    status_ru = {"missing": "нет на этой неделе", "overdue": "просрочено", "needs_info": "нужны данные", "planned": "скоро"}
    refs += [(e["check_id"], f"{status_ru[e['status']]} ({e['period']})") for e in s["timeline"]
             if e["status"] in ("missing", "overdue", "needs_info") or e.get("starts_in_weeks") is not None
             if e["status"] in status_ru and (kb.checks.get(e["check_id"], {}).get("clinician_text")
                                               or kb.checks.get(e["check_id"], {}).get("patient_text"))]
    refs += [(r["component_id"], "риск недели") for r in s["risks"] if r["mode"] != "SHADOW"]
    seen, out = set(), []
    for item_id, why in refs:
        if item_id in kb.items and item_id not in seen:
            seen.add(item_id)
            out.append({"item_id": item_id, "version": kb.items[item_id]["version"], "why": why})
    return out
