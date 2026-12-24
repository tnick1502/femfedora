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

import logging
from collections import defaultdict
from datetime import date, datetime, timedelta

from . import rules, timeline, todo
from .conditions import MISSING, leaves, usable
from .ga import fmt_ga, ga_on, local_date, resolve_dating
from .ingest import BP_FIELDS, MEASUREMENT_ALIASES, IngestError, normalize_hb_result
from .model import PregnancyState
from .risk import evaluate_all
from .timeline_inputs import clinical_history
from .timeline_spec import available_at, ogtt_method_valid, result_is_confirmed, trimester_at
from .timeline_v11 import build_weekly_timeline, recorded_transition

log = logging.getLogger(__name__)

NOT_LATEST = ("symptom.", "careplan.", "dating.", "timeline.", "safety.")
VERIFIED_SOURCES = {"doctor", "lab"}
ANTENATAL_ONLY = {"symptom.reduced_fetal_movements", "symptom.fluid_leak", "symptom.regular_contractions"}
SYMPTOM_FIELDS = {
    "fever": ("temperature_c",),
    "reduced_fetal_movements": ("after_established",),
    "vomiting": ("episodes_last_24h", "cannot_keep_fluids"),
    "recent_weight_loss": ("kg_lost_in_last_10_days",),
}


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


def derive(latest: dict, dating: dict, today: date) -> dict:
    v = lambda c: latest[c]["value"] if c in latest else None
    out = {}
    if usable(v("person.birth_date")):
        out["derived.age_at_assessment"] = _years(v("person.birth_date"), today.isoformat())
        if dating["edd"] and not dating["unresolved"]:
            out["derived.age_at_edd"] = _years(v("person.birth_date"), dating["edd"])
    if usable(v("person.height_cm")) and usable(v("pregnancy.weight_pre_kg")):
        out["derived.bmi_pre"] = v("pregnancy.weight_pre_kg") / (v("person.height_cm") / 100) ** 2
    if dating["confidence"]:
        out["derived.dating_confidence"] = dating["confidence"]
    return out


def _episode_timeline_facts(facts, subject_id, episode_id):
    return [f for f in facts if f["concept"].startswith("timeline.")
            and (f["value"]["subject_id"], f["value"]["episode_id"]) == (subject_id, episode_id)]


def _timeline_measurements(facts, kb, calendar, conflicts):
    """Keep clinical observations even if a routine window is missing or already filled."""
    late_orders = {eid: p.order_id for p in (calendar.positions if calendar else ())
                   if p.item_id == "kr288.ogtt" and p.order_id and p.fulfillment in ("satisfied", "performed")
                   for eid in p.evidence_ids}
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
        if (code == "lab.glucose_fasting_venous" and row.get("unit") == "mmol/L"
                and type(row["value"]) in (int, float) and row["value"] > 0
                and row["metadata"].get("fasting_confirmed") is True
                and row["metadata"].get("specimen_type") == "venous_plasma"):
            yield {**fact, "concept": "safety.fasting_glucose", "value": row["value"]}
        elif code in MEASUREMENT_ALIASES:
            alias = MEASUREMENT_ALIASES[code]
            if code == "lab.hemoglobin":
                try:
                    row, _ = normalize_hb_result(row, kb)
                except IngestError:
                    if not any(c["rule_id"] == "dq.invalid_hemoglobin" for c in conflicts):
                        conflicts.append({"rule_id": "dq.invalid_hemoglobin", "names": ["timeline.result"],
                                          "text": "Результат гемоглобина исключён. Проверьте значение и единицу измерения."})
                    continue
            spec = kb.concepts[alias]
            if spec.get("unit") and (row.get("unit") != spec["unit"] or type(row["value"]) not in (int, float)
                                     or not spec["min"] <= row["value"] <= spec["max"]):
                continue
            yield {**fact, "concept": alias, "value": row["value"], "metadata": row.get("metadata", {}),
                   "reported_at": row.get("reported_at"), "visit_id": row.get("visit_id")}
        elif code == "lab.ogtt_75g" and ogtt_method_valid(row, require_complete=False):
            yield {**fact, "concept": "lab.ogtt", "reported_at": row.get("reported_at"),
                   "value": {k: row["value"].get(k) for k in ("g0", "g60", "g120")},
                   "metadata": {**row["metadata"], "venous_plasma": True, "preparation_valid": True,
                                "late_order_id": late_orders.get(row["result_id"])}}
        elif code in BP_FIELDS and row.get("unit") == ("/min" if BP_FIELDS[code] == "pulse" else "mm[Hg]"):
            field = BP_FIELDS[code]
            limits = kb.concepts["bp"]["fields"][field]
            if type(row["value"]) in (int, float) and limits["min"] <= row["value"] <= limits["max"]:
                measurement_id = row["metadata"].get("measurement_id")
                if not isinstance(measurement_id, str) or not measurement_id:
                    measurement_id = None
                # Device IDs can be reused. Pair only components measured at the very same instant.
                groups[fact["source"], row.get("visit_id"), measurement_id, fact["observed_at"]].append((field, fact))
    for group in groups.values():
        values = {key: f["value"]["value"] for key, f in group}
        if len(values) != len(group):
            for key, f in group:
                if key != "pulse":
                    yield {**f, "concept": "bp", "value": {key: f["value"]["value"]}}
        elif set(values) & {"sys", "dia"}:
            newest = max((f for key, f in group if key != "pulse"), key=lambda f: (f["observed_at"], f["id"]))
            yield {**newest, "concept": "bp", "value": values,
                   "evidence_ids": sorted(f["id"] for key, f in group if key != "pulse")}


def _verified_ogtt_method(fact):
    metadata = fact.get("metadata", {})
    return metadata.get("venous_plasma") is True and metadata.get("preparation_valid") is True


def _gbs_pending(timeline_facts, calendar, confirmed):
    """Only flag a current maternal preliminary report. Never expose its value or give credit."""
    if not calendar or calendar.scope != "antenatal":
        return False
    sample = next((f for f in reversed(timeline_facts) if f["concept"] == "timeline.result"
                   and f["value"]["code"] == "lab.gbs" and f["value"].get("fetus_id") is None), None)
    if not sample or sample["source"] not in VERIFIED_SOURCES or sample["ga_days"] is None:
        return False
    if confirmed and datetime.fromisoformat(confirmed["observed_at"]) >= sample["observed_at"]:
        return False
    row = sample["value"]
    return (row["confirmation"] == "candidate" and row["status"] == "active" and row["performed"] is True
            and row["quality"] == "valid" and row["value"] in ("positive", "negative")
            and not any(c.result_id == row["result_id"] for c in calendar.result_conflicts)
            and any(p.item_id == "kr288.gbs" and p.timing == "due" and p.fulfillment == "not_done"
                    and p.start_day <= sample["ga_days"] <= p.end_day for p in calendar.positions))


def _lab_review(ctx, kb):
    """Limited routing for recorded values. No draft calculator or diagnosis in the baseline profile."""
    routes = {}
    policy = kb.policy.get("lab_review")
    if not policy:
        return routes
    if hbs := ctx.facts("lab.hb"):
        hb = hbs[-1]
        tri = trimester_at(hb["ga_days"])
        meta = hb.get("metadata", {})
        if (tri is None or hb["source"] not in VERIFIED_SOURCES or meta.get("altitude_adjusted") is not True
                or meta.get("abnormal") or meta.get("critical")):
            status = "verify"
        elif hb["value"] < policy["hb_min_g_l"][tri - 1]:
            status = "low"
        elif hb["value"] >= policy["hb_upper_guard_g_l"]:
            status = "scope"
        else:
            status = "no_trigger"
        routes["lab.hb"] = status
    if curves := ctx.facts("lab.ogtt"):
        schedule = next((i["schedule"] for i in kb.timeline.get("items", []) if i["id"] == "kr288.ogtt"), None)
        limits = policy["ogtt_upper_mmol_l"]
        statuses = []
        for sample in curves:
            ga, values, meta = sample["ga_days"], sample["value"], sample.get("metadata", {})
            measured = [k for k in limits if values.get(k) is not None]
            if (sample["source"] not in VERIFIED_SOURCES or not _verified_ogtt_method(sample)
                    or ga is None or ga < 0 or not schedule or meta.get("abnormal") or meta.get("critical")):
                status = "verify"
            elif any(values[k] < policy["glucose_lower_guard_mmol_l"] for k in measured):
                status = "low"
            elif any(values[k] >= limits[k] for k in measured):
                status = "high"
            elif (len(measured) != len(limits) or not (schedule["start_day"] <= ga <= schedule["end_day"]
                                                      or meta.get("late_order_id"))):
                status = "verify"
            else:
                status = "no_trigger"
            statuses.append(status)
        routes["lab.ogtt"] = ("prior" if statuses[-1] == "no_trigger" and {"low", "high"} & set(statuses[:-1])
                              else statuses[-1])
    return routes


def _booking_bmi(timeline_facts, bridge, tz):
    """Use only the pair attributed to the booking visit, at full precision for NICE."""
    visits = [f for f in timeline_facts if f["concept"] == "timeline.visit"]
    booking = [f for f in visits if f["value"]["booking"] and f["value"]["fetus_id"] is None]
    if len(booking) != 1 or booking[0]["ga_days"] is None or not 0 <= booking[0]["ga_days"] <= 293:
        return None
    visit = booking[0]
    key = visit["value"]["visit_id"]
    if sum(f["value"]["visit_id"] == key for f in visits) != 1:
        return None
    pair = defaultdict(set)
    for f in bridge:
        if (f["concept"] in ("weight", "person.height_cm") and f.get("visit_id") == key
                and local_date(f["observed_at"], tz) == local_date(visit["observed_at"], tz)):
            pair[f["concept"]].add(f["value"])
    if len(pair["weight"]) == len(pair["person.height_cm"]) == 1:
        return next(iter(pair["weight"])) * 10000 / next(iter(pair["person.height_cm"])) ** 2
    return None


def _maternal_observation(fact):
    concept = fact["concept"]
    if concept.startswith("symptom."):
        return concept not in ANTENATAL_ONLY
    if concept in ("form.calculate_epds", "wellbeing.checkin"):
        return any(usable(answer) for answer in fact["value"].values())
    return concept in ("bp", "lab.hb", "weight")


def _safety_context_facts(facts, timeline_facts, ga, today, as_of):
    for f in timeline_facts:
        row = f["value"]
        if (f["concept"] == "timeline.result" and row["code"].startswith("lab.") and row["fetus_id"] is None
                and row["metadata"].get("critical") is True and result_is_confirmed(row)):
            at = datetime.fromisoformat(row["reported_at"]) if row.get("reported_at") else f["observed_at"]
            yield {**f, "concept": "safety.lab_critical", "observed_at": at, "value": True}
    for f in facts:
        if f["concept"] == "form.calculate_epds":
            value = f["value"].get("item_scores_10")
            if type(value) is int:
                yield {**f, "concept": "safety.epds_q10", "value": value}
    perception = [f for f in timeline_facts if f["concept"] == "timeline.fact"
                  and f["value"]["code"] == "fact.movement_perception_established"
                  and not f["value"]["fetus_id"]]
    established = False
    if perception:
        f = perception[-1]
        until = f["value"]["valid_until"]
        if not until or today.isoformat() <= until:
            established = f["value"]["value"] is True
            yield {**f, "concept": "safety.movement_perception_established", "value": f["value"]["value"]}
    reports = [f for f in facts if f["concept"] == "symptom.reduced_fetal_movements"
               and (as_of is None or f["observed_at"] > as_of - timedelta(hours=24))]
    if reports:
        unknown = ga is None and not established and not any(
            report["value"].get("after_established") is True for report in reports)
        yield {**reports[-1], "concept": "safety.movement_context_unknown", "value": unknown}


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
    facts = [f for f in journal if (available_at(f) <= as_of if as_of is not None
                                    else local_date(available_at(f), tz) <= today)]
    s: dict = {"meta": {**(meta or {}), "as_of_date": today.isoformat(), "kb_version": kb.version}}
    episode_id = s["meta"].get("pregnancy_id")
    timeline_facts = _episode_timeline_facts(facts, subject_id, episode_id)
    delivery = recorded_transition(timeline_facts, subject_id, episode_id)
    phase_ended = episode_ended or delivery is not None
    stop_at = min((t for t in (ended_at, delivery["observed_at"] if delivery else None) if t), default=None)
    s["antenatal_closed"] = phase_ended
    s["ended_on"] = local_date(stop_at, tz).isoformat() if phase_ended and stop_at else None
    s["ended_at"] = stop_at if phase_ended else None
    birth_at = delivery["observed_at"] if delivery and delivery["value"].get("kind") == "delivery" else None

    # 1. датировка -> неделя
    dating = resolve_dating([f for f in facts if f["concept"].startswith("dating.")
                             and (not stop_at or f["observed_at"] <= stop_at)], kb.policy["dating"])
    s["dating"] = dating
    edd = date.fromisoformat(dating["edd"]) if dating["edd"] and not dating["unresolved"] else None
    if edd and dating["method"] in {"ivf", "established"} and not phase_ended:
        # A late measurement describes size at the exam, never a new dating anchor.
        scans = [f for f in facts if f["concept"] == "dating.us" and f["source"] == "doctor"
                 and f["value"]["ga_days"] >= 98 and f["value"]["exam_date"] <= today.isoformat()]
        if scans:
            scan = max(scans, key=lambda f: (f["value"]["exam_date"], f["id"]))["value"]
            day = date.fromisoformat(scan["exam_date"])
            term = ga_on(edd, day)
            if term >= 98 and term != scan["ga_days"] and 0 <= (today - day).days < 7:
                dating["biometry_note"] = (f"На УЗИ {day} размеры соответствовали сроку {fmt_ga(scan['ga_days'])}, "
                                           f"а расчётный срок на эту дату — {fmt_ga(term)}. ПДР сохранена.")
    if subject_id is not None and episode_id and as_of and kb.timeline.get("schema_version") == "pregnancy-timeline/1.1":
        try:
            s["timeline_v1_1"] = build_weekly_timeline(journal, kb, subject_id=subject_id, episode_id=episode_id,
                                                       as_of=as_of, tz=tz, episode_ended=episode_ended, ended_at=ended_at)
        except Exception as error:
            log.error("weekly calendar computation failed (%s)", type(error).__name__)
            s["meta"]["timeline_retry_at"] = as_of + timedelta(minutes=5)
    calendar = s.get("timeline_v1_1")
    invalid_measurements = []
    bridge = list(_timeline_measurements(timeline_facts, kb, calendar, invalid_measurements))
    for f in [*facts, *bridge]:
        antenatal = edd and (not stop_at or f["observed_at"] <= stop_at)
        f["ga_days"] = ga_on(edd, local_date(f["observed_at"], tz)) if antenatal else None
        if f["concept"] == "form.calculate_epds":
            f["postpartum"] = birth_at is not None and f["observed_at"] >= birth_at
    ga = ga_on(edd, today) if edd else None
    raw_week = ga // 7 if ga is not None else None
    in_calendar = raw_week is not None and kb.timeline["weeks"][0] <= raw_week <= kb.timeline["weeks"][1]
    week = raw_week if in_calendar and not phase_ended and not dating["unresolved"] else None
    s["week"] = None if ga is None or phase_ended else {
        "ga_days": ga, "label": fmt_ga(ga), "week": raw_week, "trimester": timeline.trimester(kb, raw_week) if in_calendar else None,
        "periods": [p["id"] for p in timeline.active_periods(kb, week)]}

    # 2. latest and calculator inputs use the same source precedence.
    merged = sorted([*facts, *bridge], key=lambda f: (f["observed_at"], f["id"]))
    # Момент получения дородовой пробы и поздний ввод анамнеза не равны осмотру после родов.
    s["has_postnatal_observations"] = birth_at is not None and any(
        f["observed_at"] > birth_at and _maternal_observation(f) for f in merged)
    verified_hb = any(f["concept"] == "lab.hb" and f["source"] in VERIFIED_SOURCES for f in merged)
    verified_rh = any(f["concept"] == "person.rh" and f["source"] in VERIFIED_SOURCES
                      and f["value"] != "unknown" for f in merged)
    verified_ogtt = any(f["concept"] == "lab.ogtt" and _verified_ogtt_method(f) for f in merged)
    clinical = [f for f in clinical_history(merged, edd=edd, tz=tz)
                if (f["concept"] != "lab.hb" or not verified_hb or f["source"] in VERIFIED_SOURCES)
                and (f["concept"] != "person.rh" or not verified_rh
                     or (f["source"] in VERIFIED_SOURCES and f["value"] != "unknown"))
                and (f["concept"] != "lab.ogtt" or not verified_ogtt or _verified_ogtt_method(f))]
    s["latest"] = {}
    for f in clinical:
        if f["concept"].startswith(NOT_LATEST):
            continue
        row = {"value": f["value"], "observed_at": f["observed_at"].isoformat(),
               "ga": fmt_ga(f["ga_days"]), "ga_days": f["ga_days"], "obs_id": f["id"], "source": f["source"],
               "reported_at": f.get("reported_at"), "corrected": bool(f.get("corrected"))}
        if f["concept"] == "bp" and not {"sys", "dia"} <= f["value"].keys():
            pressure = {k: v for k, v in f["value"].items() if k in ("sys", "dia")}
            if pressure:
                s["last_partial_bp"] = {**row, "value": pressure}
        else:
            s["latest"][f["concept"]] = row
    s["derived"] = derive(s["latest"], dating, today)
    if not phase_ended and (bmi := _booking_bmi(timeline_facts, bridge, tz)) is not None:
        s["derived"]["derived.bmi_at_booking"] = bmi
    pol = kb.policy
    s["series"] = {c: [{"value": f["value"], "ga": fmt_ga(f["ga_days"]), "obs_id": f["id"],
                        "observed_at": f["observed_at"].isoformat()}
                       for f in clinical if f["concept"] == c and (c != "bp" or {"sys", "dia"} <= f["value"].keys())]
                       [-pol["series_max_points"]:] for c in (*pol["series_concepts"], "lab.hb", "lab.rh_antibodies")}
    ctx = Ctx(clinical, s, today, tz, as_of)
    if not phase_ended:
        s["gbs_pending"] = _gbs_pending(timeline_facts, calendar, s["latest"].get("lab.gbs"))
        s["lab_review"] = _lab_review(ctx, kb)
        # A newer self-report cannot replace an authenticated sample, but a
        # discrepancy must still be checked before giving a reassuring answer.
        for code in s["lab_review"]:
            selected = s["latest"][code]
            newer = next((f for f in reversed(merged) if f["concept"] == code), None)
            if newer and newer["id"] != selected["obs_id"] and newer["value"] != selected["value"]:
                s.setdefault("lab_discrepancies", {})[code] = newer["id"]
        fasting = [f for f in ctx.facts("safety.fasting_glucose") if f["ga_days"] is None or f["ga_days"] >= 0]
        if fasting:
            peak = max(fasting, key=lambda f: (f["value"], f["observed_at"]))
            s["fasting_glucose"] = {"value": peak["value"], "observed_at": peak["observed_at"].isoformat(),
                                    "ga": fmt_ga(peak["ga_days"]), "ga_days": peak["ga_days"],
                                    "obs_id": peak["id"], "source": peak["source"]}

    # 3–4. противоречия, затем риски этой недели
    s["conflicts"] = rules.consistency(kb, ctx) + invalid_measurements
    if dating["method"] != "established":
        s["conflicts"].extend(
            {"rule_id": "dq.dating_conflict", "names": ["derived.dating_confidence"],
             "text": f"расхождение датировки {c['method']}: {c['diff_days']} дн."} for c in dating["conflicts"])
    if calendar and "review_conflicting_delivery_identity" in calendar.required_action_ids:
        s["conflicts"].append({"rule_id": "dq.conflicting_delivery_identity", "names": ["timeline.delivery"],
                               "text": "В записях об исходе беременности есть расхождения. Нужна проверка врача."})
    active = timeline.active_risks(kb, week)
    if not phase_ended:
        if ctx.facts("lab.ogtt"):
            active.setdefault("calc.ogtt_who", "по зарегистрированному результату")
        if ctx.facts("lab.hb"):
            active.setdefault("calc.anaemia_who", "по зарегистрированному результату")
        if any(f["concept"].startswith("anamnesis.") for f in clinical):
            active.setdefault("calc.preeclampsia_history", "анамнез эпизода")
    if ctx.facts("form.calculate_epds"):
        active.setdefault("calc.epds", "по зарегистрированному результату")
    active.update({cid: "по запросу" for cid in on_demand if cid not in active})
    s["risks"] = evaluate_all([c for c in components if c.kind != "ml"], ctx, s["conflicts"], active)

    # 5–7. что есть / чего нет, флаги, симптомы, знания
    s["timeline"] = timeline.expectations(kb, ctx) if not phase_ended and (ga is None or in_calendar) else []
    maternal_facts = [f for f in facts if not phase_ended or f["concept"] not in ANTENATAL_ONLY]
    if phase_ended:
        fetal_rules = {"rf.reduced_fetal_movements", "rf.fetal_movements_context",
                       "rf.contractions_before_term", "rf.contractions_at_term"}
        fetal_ids = {f["id"] for f in facts if f["concept"] in ANTENATAL_ONLY}
        previous_safety = [a for a in previous_safety if a.rule_id not in fetal_rules
                           and not (a.evidence and set(a.evidence) <= fetal_ids)]
    # A critical Hb result may only become known days after collection. The trimester
    # remains the one at sampling, but the safety window starts at release.
    safety_bridge = [{**f, "observed_at": datetime.fromisoformat(f["reported_at"])}
                     if f["concept"] == "lab.hb" and f.get("reported_at") else f for f in bridge]
    safety_facts = [*maternal_facts, *safety_bridge,
                    *_safety_context_facts(maternal_facts, timeline_facts, ga, today, as_of)]
    safety_ctx = Ctx(sorted(safety_facts, key=lambda f: (f["observed_at"], f["id"])), s, today, tz, as_of)
    s["safety_coverage"] = ("unavailable" if not kb.alerts else "available" if all(r["status"] == "reviewed" for r in kb.alerts)
                            else "baseline_only")
    s["alerts"], s["pending_checks"] = rules.alerts(kb, safety_ctx, unresolved=unresolved_alerts)
    s["meta"]["next_safety_check_at"] = _safety_invalidation(
        kb, safety_ctx, (available_at(f) for f in journal if as_of is not None and available_at(f) > as_of))
    if as_of is not None:
        s["alerts"], s["safety_followups"] = rules.track_safety(s["alerts"], previous_safety, facts, kb=kb)
    s["symptoms"] = rules.assess_symptoms(kb, safety_ctx, s["alerts"], timeline.typical_symptoms(kb, week),
                                         pending=s["pending_checks"])
    # Match the exact report used for assessment. Never copy free text or arbitrary event metadata.
    reported = {f["id"]: f["value"] for f in maternal_facts if f["concept"].startswith("symptom.")}
    for symptom in s["symptoms"]:
        values = reported[symptom["obs_id"]] or {}
        symptom["measurements"] = {k: values[k] for k in SYMPTOM_FIELDS.get(symptom["code"], ())
                                   if type(values.get(k)) in (int, float, bool)}
    s["knowledge"] = select_knowledge(kb, s, week)
    s["todo"] = todo.build(kb, s, {c.id: c.title for c in components})
    if phase_ended or (ga is not None and not in_calendar):
        s["todo"] = [t for t in s["todo"] if t["id"].startswith("alert:")]
    # Snapshot rebuilds run under the episode lock. Scheduled models are
    # attached only to a research read, after the clinical transaction ends.
    if on_demand:
        requested = [c for c in components if c.kind == "ml" and c.id in on_demand]
        s["risks"].extend(evaluate_all(requested, ctx, s["conflicts"], active))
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
