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
import logging
from datetime import date, datetime, timedelta

from . import rules, timeline, todo
from .conditions import MISSING, leaves, usable
from .ga import fmt_ga, ga_on, local_date, resolve_dating
from .model import PregnancyState
from .risk import evaluate_all
from .timeline_v11 import build_weekly_timeline, recorded_transition, result_is_confirmed

log = logging.getLogger(__name__)

NOT_LATEST = ("symptom.", "careplan.", "dating.", "timeline.", "safety.")
VERIFIED_SOURCES = {"doctor", "lab"}


class Ctx:
    """Что видят правила, таймлайн и риски, пока собирается состояние."""

    def __init__(self, facts, state: dict, today: date, tz: str, as_of: datetime | None = None):
        self.state, self.today, self.tz, self.as_of = state, today, tz, as_of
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
        if name.startswith("safety."):
            facts = self.facts(name)
            return facts[-1]["value"] if facts else MISSING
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

    def recent_hours(self, concept: str, hours: int) -> list[dict]:
        if self.as_of is None:
            return self.recent(concept, (hours - 1) // 24)
        return [f for f in self.facts(concept) if self.as_of - timedelta(hours=hours) < f["observed_at"] <= self.as_of]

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
        out["derived.bmi_pre"] = v("pregnancy.weight_pre_kg") / (v("person.height_cm") / 100) ** 2
    if dating["confidence"]:
        out["derived.dating_confidence"] = dating["confidence"]
    return out


def _episode_timeline_facts(facts, subject_id, episode_id):
    return [f for f in facts if f["concept"].startswith("timeline.")
            and (f["value"]["subject_id"], f["value"]["episode_id"]) == (subject_id, episode_id)]


def _timeline_measurements(facts, kb):
    fields = {"vital.bp_systolic": "sys", "vital.bp_diastolic": "dia", "vital.pulse_bpm": "pulse"}
    groups = defaultdict(list)
    result_ids = defaultdict(list)
    for fact in facts:
        if fact["concept"] == "timeline.result":
            result_ids[fact["value"]["result_id"]].append(fact)
    for entries in result_ids.values():
        fact = entries[0]
        if any((r["value"], r["observed_at"]) != (fact["value"], fact["observed_at"]) for r in entries):
            continue
        row = fact["value"]
        if row.get("fetus_id") is not None or not result_is_confirmed(row):
            continue
        code = row["code"]
        if code in ("lab.hemoglobin", "lab.rh_d"):
            alias = {"lab.hemoglobin": "lab.hb", "lab.rh_d": "person.rh"}[code]
            if code == "lab.hemoglobin" and (row.get("unit") != "g/L" or type(row["value"]) not in (int, float)):
                continue
            yield {**fact, "concept": alias, "value": row["value"], "metadata": row.get("metadata", {})}
        elif code in fields and row.get("unit") == ("/min" if fields[code] == "pulse" else "mm[Hg]"):
            field = fields[code]
            limits = kb.concepts["bp"]["fields"][field]
            if type(row["value"]) in (int, float) and limits["min"] <= row["value"] <= limits["max"]:
                measurement_id = row["metadata"].get("measurement_id")
                if not isinstance(measurement_id, str) or not measurement_id:
                    measurement_id = None
                time_key = None if measurement_id else fact["observed_at"]
                groups[fact["source"], row.get("visit_id"), measurement_id, time_key].append((field, fact))
    for group in groups.values():
        newest = max((f for _, f in group), key=lambda f: (f["observed_at"], f["id"]))
        values = {key: f["value"]["value"] for key, f in group}
        if len(values) != len(group):
            for key, f in group:
                if key != "pulse":
                    yield {**f, "concept": "bp", "value": {key: f["value"]["value"]}}
        elif set(values) & {"sys", "dia"}:
            yield {**newest, "concept": "bp", "value": values,
                   "evidence_ids": sorted(f["id"] for _, f in group)}


def _verified_ogtt_method(fact):
    metadata = fact.get("metadata", {})
    return metadata.get("venous_plasma") is True and metadata.get("preparation_valid") is True


def _validated_ogtt(facts, calendar):
    if calendar is None:
        return
    approved_results = {eid: p.order_id for p in calendar.positions if p.item_id == "kr288.ogtt"
                        and p.fulfillment in ("satisfied", "performed") for eid in p.evidence_ids}
    for observation in facts:
        if observation["concept"] != "timeline.result":
            continue
        row = observation["value"]
        if row["code"] == "lab.ogtt_75g" and row["result_id"] in approved_results:
            yield {**observation, "concept": "lab.ogtt", "value": row["value"],
                   "metadata": {"venous_plasma": True, "preparation_valid": True,
                                "late_order_id": approved_results[row["result_id"]]}}


def _safety_context_facts(facts, timeline_facts, ga, today):
    for f in facts:
        if f["concept"] == "form.calculate_epds":
            value = f["value"].get("item_scores_10")
            if type(value) is int:
                yield {**f, "concept": "safety.epds_q10", "value": value}
    perception = [f for f in timeline_facts if f["concept"] == "timeline.fact"
                  and f["value"]["code"] == "fact.movement_perception_established"
                  and not f["value"]["fetus_id"]]
    if perception:
        f = perception[-1]
        until = f["value"]["valid_until"]
        if not until or today.isoformat() <= until:
            yield {**f, "concept": "safety.movement_perception_established", "value": f["value"]["value"]}
    reports = [f for f in facts if f["concept"] == "symptom.reduced_fetal_movements"]
    if ga is None and reports and not (perception and perception[-1]["value"]["value"] is True) and not any(
            report["value"].get("after_established") is True for report in reports):
        yield {**reports[-1], "concept": "safety.movement_context_unknown", "value": True}


def _safety_invalidation(kb, ctx, future):
    if ctx.as_of is None:
        return None
    deadlines = list(future)
    for rule in kb.alerts:
        for key in ("trigger", "when"):
            for kind in ("fact", "symptom"):
                for leaf in leaves(rule.get(key), kind):
                    if "within_hours" in leaf:
                        concept = leaf[kind] if kind == "fact" else f"symptom.{leaf[kind]}"
                        span = timedelta(hours=leaf["within_hours"])
                        deadlines.extend(f["observed_at"] + span for f in ctx.recent_hours(concept, leaf["within_hours"]))
    return min(deadlines, default=None)


def build_state(facts: list[dict], kb, components, *, today: date, tz: str, meta: dict | None = None,
                subject_id: str | None = None, as_of: datetime | None = None, ended_at: datetime | None = None,
                episode_ended: bool = False, previous_safety=(), on_demand: tuple[str, ...] = (), unresolved_alerts: list[rules.UnresolvedAlert] | None = None) -> PregnancyState:
    journal = sorted((dict(f) for f in facts if f.get("status", "final") == "final"),
                     key=lambda f: (f["observed_at"], f["id"]))
    facts = [f for f in journal if as_of is None or f["observed_at"] <= as_of]
    s: dict = {"meta": {**(meta or {}), "as_of_date": today.isoformat(), "kb_version": kb.version}}
    episode_id = s["meta"].get("pregnancy_id")
    timeline_facts = _episode_timeline_facts(facts, subject_id, episode_id)
    phase_ended = episode_ended or recorded_transition(timeline_facts, subject_id, episode_id) is not None
    s["antenatal_closed"] = phase_ended

    # 1. датировка -> неделя
    dating = resolve_dating([f for f in facts if f["concept"].startswith("dating.")], kb.policy["dating"])
    s["dating"] = dating
    edd = date.fromisoformat(dating["edd"]) if dating["edd"] else None
    if subject_id is not None and episode_id and as_of and kb.timeline.get("schema_version") == "pregnancy-timeline/1.1":
        try:
            s["timeline_v1_1"] = build_weekly_timeline(journal, kb, subject_id=subject_id, episode_id=episode_id,
                                                       as_of=as_of, tz=tz, episode_ended=episode_ended, ended_at=ended_at)
        except Exception as error:
            log.error("weekly calendar computation failed (%s)", type(error).__name__)
            s["meta"]["timeline_retry_at"] = as_of + timedelta(minutes=5)
    bridge = [*_timeline_measurements(timeline_facts, kb), *_validated_ogtt(timeline_facts, s.get("timeline_v1_1"))]
    for f in [*facts, *bridge]:
        f["ga_days"] = ga_on(edd, local_date(f["observed_at"], tz)) if edd else None
    ga = ga_on(edd, today) if edd else None
    raw_week = ga // 7 if ga is not None else None
    in_calendar = raw_week is not None and kb.timeline["weeks"][0] <= raw_week <= kb.timeline["weeks"][1]
    week = raw_week if in_calendar and not phase_ended and not dating["unresolved"] else None
    s["week"] = None if ga is None or dating["unresolved"] else {
        "ga_days": ga, "label": fmt_ga(ga), "week": raw_week, "trimester": timeline.trimester(kb, raw_week) if in_calendar else None,
        "periods": [p["id"] for p in timeline.active_periods(kb, week)]}

    # 2. latest and calculator inputs use the same source precedence.
    merged = sorted([*facts, *bridge], key=lambda f: (f["observed_at"], f["id"]))
    verified_hb = any(f["concept"] == "lab.hb" and f["source"] in VERIFIED_SOURCES for f in merged)
    verified_rh = any(f["concept"] == "person.rh" and f["source"] in VERIFIED_SOURCES
                      and f["value"] != "unknown" for f in merged)
    verified_ogtt = any(f["concept"] == "lab.ogtt" and _verified_ogtt_method(f) for f in merged)
    clinical = [f for f in merged if (f["concept"] != "lab.hb" or not verified_hb or f["source"] in VERIFIED_SOURCES)
                and (f["concept"] != "person.rh" or not verified_rh or f["source"] in VERIFIED_SOURCES)
                and (f["concept"] != "lab.ogtt" or not verified_ogtt or _verified_ogtt_method(f))]
    s["latest"] = {f["concept"]: {"value": f["value"], "observed_at": f["observed_at"].isoformat(),
                                  "ga": fmt_ga(f["ga_days"]), "obs_id": f["id"], "source": f["source"]}
                   for f in clinical if not f["concept"].startswith(NOT_LATEST)
                   and (f["concept"] != "bp" or {"sys", "dia"} <= f["value"].keys())}
    s["derived"] = derive(s["latest"], dating)
    pol = kb.policy
    s["series"] = {c: [{"value": f["value"], "ga": fmt_ga(f["ga_days"]), "obs_id": f["id"],
                        "observed_at": f["observed_at"].isoformat()}
                       for f in clinical if f["concept"] == c and (c != "bp" or {"sys", "dia"} <= f["value"].keys())]
                       [-pol["series_max_points"]:] for c in pol["series_concepts"]}
    ctx = Ctx(clinical, s, today, tz, as_of)

    # 3–4. противоречия, затем риски этой недели
    s["conflicts"] = rules.consistency(kb, ctx) + [
        {"rule_id": "dq.dating_conflict", "names": ["derived.dating_confidence"],
         "text": f"расхождение датировки {c['method']}: {c['diff_days']} дн."} for c in dating["conflicts"]]
    active = timeline.active_risks(kb, week)
    if not phase_ended:
        if ctx.facts("lab.ogtt"):
            active.setdefault("calc.ogtt_who", "по зарегистрированному результату")
        if ctx.facts("lab.hb"):
            active.setdefault("calc.anaemia_who", "по зарегистрированному результату")
        if week is not None and week > 28 and any(f["concept"].startswith("anamnesis.") for f in clinical):
            active.setdefault("calc.preeclampsia_history", "анамнез эпизода")
    if ctx.facts("form.calculate_epds"):
        active.setdefault("calc.epds", "по зарегистрированному результату")
    active.update({cid: "по запросу" for cid in on_demand if cid not in active})
    s["risks"] = evaluate_all(components, ctx, s["conflicts"], active)

    # 5–7. что есть / чего нет, флаги, симптомы, знания
    s["timeline"] = timeline.expectations(kb, ctx) if not phase_ended and (ga is None or in_calendar) else []
    antenatal_only = {"symptom.reduced_fetal_movements", "symptom.fluid_leak"}
    maternal_facts = [f for f in facts if not phase_ended or f["concept"] not in antenatal_only]
    if phase_ended:
        fetal_rules = {"rf.reduced_fetal_movements", "rf.fetal_movements_context"}
        fetal_ids = {f["id"] for f in facts if f["concept"] in antenatal_only}
        previous_safety = [a for a in previous_safety if a.rule_id not in fetal_rules
                           and not (a.evidence and set(a.evidence) <= fetal_ids)]
    safety_ctx = Ctx([*maternal_facts, *bridge, *_safety_context_facts(maternal_facts, timeline_facts,
                                                                    ga if not dating["unresolved"] else None, today)],
                     s, today, tz, as_of)
    s["safety_coverage"] = ("unavailable" if not kb.alerts else "available" if all(r["status"] == "reviewed" for r in kb.alerts)
                            else "baseline_only")
    s["alerts"], s["pending_checks"] = rules.alerts(kb, safety_ctx, unresolved=unresolved_alerts)
    s["meta"]["next_safety_check_at"] = _safety_invalidation(
        kb, safety_ctx, (f["observed_at"] for f in journal if as_of is not None and f["observed_at"] > as_of))
    if as_of is not None:
        s["alerts"], s["safety_followups"] = rules.track_safety(s["alerts"], previous_safety, facts)
    s["symptoms"] = rules.assess_symptoms(kb, safety_ctx, s["alerts"], timeline.typical_symptoms(kb, week),
                                         pending=s["pending_checks"])
    s["knowledge"] = select_knowledge(kb, s, week)
    s["todo"] = todo.build(kb, s, {c.id: c.title for c in components})
    if phase_ended or (ga is not None and not in_calendar):
        s["todo"] = [t for t in s["todo"] if t["id"].startswith("alert:")]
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
