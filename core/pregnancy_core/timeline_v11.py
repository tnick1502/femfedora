"""Calculate the complete v1.1 calendar as a weekly view over exact-day occurrences."""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import date, datetime, time, timedelta
from hashlib import sha256
from urllib.parse import quote
from zoneinfo import ZoneInfo

from .ga import ga_on, local_date, resolve_dating
from .timeline_inputs import RHD_CODES
from .timeline_models import TimelinePosition, WeeklyTimeline
from .timeline_spec import (COMPARISONS, derive_rhd_control, evaluate_applicability, evidence_matches,
                            finite_number, preview_windows, trimester_at)

ORDER_KINDS = {"by_order", "on_indication", "individual_repeat"}
SPECIMEN_ITEMS = {"kr288.biochem", "local.biochemistry.t3"}
STUDY_ITEMS = {"kr288.us_t1", "kr288.us_t2"}
ROW_ID = {"timeline.result": "result_id", "timeline.visit": "visit_id", "timeline.order": "order_id"}


def _scope(ga, ended, maximum):
    if ended:
        return "ended"
    if ga is None:
        return "needs_dating"
    return "antenatal" if 0 <= ga <= maximum else "outside_supported_ga"


def result_is_confirmed(row):
    return (row["confirmation"] == "confirmed" and row["quality"] == "valid"
            and row["status"] == "active" and row["performed"] is True
            and row["value"] not in (None, "", "unknown", {}, []))


def _named_inputs(node):
    if COMPARISONS.intersection(node):
        return {node["fact"]}
    if "not" in node:
        return _named_inputs(node["not"])
    return {name for clause in node.get("all", node.get("any", ())) for name in _named_inputs(clause)}


def _escaped(value):
    return quote(value, safe="")


DISPOSITION_ALIASES = {
    "ogtt": ("kr288.ogtt", "w24-28"),
    "t1_screening": ("ru.t1_combined.completed", "w11-13"),
    "t2_ultrasound": ("kr288.us_t2", "w18-20"),
    "gbs": ("kr288.gbs", "w35-37"),
}


def recorded_transition(facts, subject_id, episode_id):
    """Use the first recorded clinical transition to stop antenatal planning."""
    return min((f for f in facts if f["concept"] == "timeline.delivery" and not f["value"].get("fetus_id")
                and (f["value"]["subject_id"], f["value"]["episode_id"]) == (subject_id, episode_id)),
               key=lambda f: (f["observed_at"], f["id"]), default=None)


def _events(facts, subject_id, episode_id, tz):
    """Use one unambiguous record per external ID. Corrections replace the existing source_ref."""
    events = defaultdict(list)
    by_id = defaultdict(list)
    for fact in facts:
        concept = fact["concept"]
        if not concept.startswith("timeline."):
            continue
        row = fact["value"]
        if (row["subject_id"], row["episode_id"]) != (subject_id, episode_id):
            continue
        row = {**row, "at": fact["observed_at"], "today": local_date(fact["observed_at"], tz),
               "obs_id": fact["id"], "received_at": fact.get("received_at")}
        if concept in ROW_ID:
            by_id[concept, row[ROW_ID[concept]]].append(row)
        else:
            events[concept].append(row)
    for (concept, external_id), rows in by_id.items():
        identity = lambda r: {k: v for k, v in r.items() if k not in ("obs_id", "received_at")}
        if all(identity(r) == identity(rows[0]) for r in rows):
            events[concept].append(rows[0])
        elif concept == "timeline.result":
            events["conflicts"].append({"at": rows[-1]["at"], "result_id": external_id,
                                        "codes": sorted({r["code"] for r in rows}),
                                        "fetus_ids": {r.get("fetus_id") for r in rows}})
    for rows in events.values():
        rows.sort(key=lambda r: r["at"])
    return events


def _results(visible, explicit, spec, concepts, dating, edd, subject_id, episode_id, tz):
    rows = list(explicit)
    by_code_and_time = defaultdict(list)
    for result in explicit:
        by_code_and_time[result["code"], result["at"]].append(result)
    aliases = spec["legacy_aliases"] | {"lab.rh_antibodies": "lab.anti_rh_antibodies",
                                       "lab.gbs": "lab.gbs", "person.height_cm": "person.height_cm"}
    for f in visible:
        concept, source = f["concept"], f["source"]
        if source not in ("lab", "doctor"):
            continue
        components = {}
        if concept in aliases:
            components[aliases[concept]] = (f["value"], concepts[concept].get("unit"))
        if concept == "bp" and source == "doctor":
            components.update({code: (f["value"][key], unit)
                               for key, code, unit in (("sys", "vital.bp_systolic", "mm[Hg]"),
                                                        ("dia", "vital.bp_diastolic", "mm[Hg]"),
                                                        ("pulse", "vital.pulse_bpm", "/min")) if key in f["value"]})
        if f["id"] == dating["obs_id"] and source == "doctor":
            components["dating.method"] = (dating["method"], None)
        for code, (value, unit) in components.items():
            if any(r["value"] == value and r["unit"] == unit for r in by_code_and_time[code, f["observed_at"]]):
                continue
            rows.append({"result_id": f"legacy:{f['id']}:{code}", "code": code, "value": value,
                         "unit": unit, "status": "active", "performed": True, "confirmation": "confirmed",
                         "quality": "valid", "subject_id": subject_id, "episode_id": episode_id,
                         "at": f["observed_at"], "today": local_date(f["observed_at"], tz), "metadata": {},
                         "obs_id": f["id"], "reported_at": None, "received_at": f.get("received_at")})
    return [{**r, "observed_at": r["at"].isoformat(), "ga_days_at_observation": ga_on(edd, r["today"]) if edd else None}
            for r in sorted(rows, key=lambda x: (x["at"], x["result_id"]))]


def _condition_values(facts, results, today):
    values = {}
    for fact in facts:
        code = fact["code"]
        values[code] = (fact["value"] if not fact["valid_until"] or today <= date.fromisoformat(fact["valid_until"])
                        else "unknown")
    known = defaultdict(list)
    for row in results:
        if not result_is_confirmed(row):
            continue
        metadata = row["metadata"]
        if row["code"] == "lab.fetal_rhd" and metadata.get("assay_validated") is not True:
            continue
        if row["code"] == "lab.glucose_fasting_venous" and not (
                metadata.get("fasting_confirmed") is True and metadata.get("specimen_type") == "venous_plasma"):
            continue
        known[row["code"]].append(row)
    for code in ("lab.rh_d", "lab.fetal_rhd", "lab.anti_rh_antibodies", "lab.glucose_fasting_venous"):
        if known[code]:
            values[code] = known[code][-1]["value"]
    values["quality.fetal_rhd_valid"] = bool(known["lab.fetal_rhd"])
    rhd_values = {code: {r["value"] for r in known[code] if r["value"] in ("positive", "negative")}
                  for code in RHD_CODES}
    rhd_values["partner.rh_d"].update(f["value"] for f in facts if f["code"] == "partner.rh_d"
                                     and f["value"] in ("positive", "negative")
                                     and (not f["valid_until"] or today <= date.fromisoformat(f["valid_until"])))
    conflict = any(len(r) > 1 for r in rhd_values.values())
    if values.get("lab.rh_d") == "negative":
        conflict |= values.get("partner.rh_d") == "negative" and values.get("lab.fetal_rhd") == "positive"
    values["derived.rh_control_required"] = None if conflict else derive_rhd_control(values)
    excluded = any(values.get(k) is True for k in ("dx.carb_metabolism_disorder", "indication.ogtt_contraindication"))
    fasting = [r for r in known["lab.glucose_fasting_venous"]
               if r["ga_days_at_observation"] is not None and r["ga_days_at_observation"] >= 0]
    high_fasting = any(r["value"] >= 5.1 for r in fasting)
    cleared = fasting and all(values.get(k) is False for k in ("dx.carb_metabolism_disorder",
                                                              "indication.ogtt_contraindication"))
    explicit = values.get("pathway.ogtt_eligible")
    values["derived.ogtt_eligible"] = (False if excluded or explicit is False else None if high_fasting
                                      else True if explicit is True or cleared else None)
    return values, conflict, known


@dataclass
class Occurrence:
    item: dict
    id: str | None = None
    start: int | None = None
    end: int | None = None
    visit_id: str | None = None
    order: dict | None = None
    reason: str | None = None
    timing_reason: str | None = None
    applicability: str = "applicable"
    timing: str = "unscheduled"
    unresolved: list[str] = field(default_factory=list)
    evidence: list[dict] = field(default_factory=list)
    fulfillment: str = "not_done"

    @property
    def kind(self):
        return self.item["schedule"]["kind"]

    @property
    def late_allowed(self):
        return self.item["schedule"].get("late_policy") == "overdue_review" or self.item["id"] == "kr288.anti_d"


def _occurrences(item, episode_id, booking, visits, orders, *, late_booking=False):
    kind = item["schedule"]["kind"]
    base = f"{episode_id}:{item['id']}"
    if kind == "first_visit":
        limit = 293 if late_booking else item["schedule"].get("booking_latest_day", 293)
        if not booking or booking["day"] > limit:
            return []
        day = booking["day"]
        end = min(day + item["schedule"]["operational_due_after_days"], limit)
        return [Occurrence(item, f"{base}:booking:{_escaped(booking['visit_id'])}", day, end,
                           reason="rhd_late_booking" if late_booking else None)]
    if kind == "each_visit":
        start = item["schedule"]["start_day"]
        if "start_range_days" in item["schedule"]:
            if not orders:
                return []
            start = orders[-1]["schedule"]["start_day"]
        return [Occurrence(item, f"{base}:visit:{_escaped(v['visit_id'])}", v["day"], v["day"], visit_id=v["visit_id"],
                           order=orders[-1] if "start_range_days" in item["schedule"] else None)
                for v in visits if start <= v["day"] and ("start_range_days" not in item["schedule"]
                                                          or v["day"] <= orders[-1]["schedule"]["end_day"])]
    if kind in ORDER_KINDS:
        if kind == "individual_repeat":
            if not orders:
                return []
            order = orders[-1]
            spans = preview_windows(item, episode_id=episode_id, clinician_plan=order["schedule"])
            return [Occurrence(item, f"{base}:order:{_escaped(order['order_id'])}:{span['start_day']}",
                               span["start_day"], span["end_day"], order=order) for span in spans]
        return [Occurrence(item, f"{base}:order:{_escaped(order['order_id'])}", order["schedule"]["start_day"],
                           order["schedule"]["end_day"], order=order) for order in orders]
    spans = preview_windows(item, episode_id=episode_id)
    expanded = [Occurrence(item, span["occurrence_id"], span["start_day"], span["end_day"]) for span in spans]
    if "clinician_late_order_days" in item["schedule"]:
        for order in orders:
            if order["schedule"]["start_day"] >= item["schedule"]["clinician_late_order_days"][0]:
                expanded.append(Occurrence(item, f"{base}:late-order:{_escaped(order['order_id'])}",
                                           order["schedule"]["start_day"], order["schedule"]["end_day"], order=order))
    return expanded


def _specialist_occurrences(templates, orders):
    result = []
    for order in orders:
        for occ in templates:
            start = max(occ.start, order["schedule"]["start_day"])
            end = min(occ.end, order["schedule"]["end_day"])
            if start <= end:
                result.append(Occurrence(occ.item, f"{occ.id}:specialist:{_escaped(order['order_id'])}",
                                         start, end, visit_id=occ.visit_id, order=order))
    return result


def _evaluate(occ, *, standard_profile, profile_missing, values, rhd_conflict, ga, scope, stop_day, stale_order):
    item = occ.item
    condition = item["applies_if"]
    dependencies = _named_inputs(condition)
    condition_value = evaluate_applicability(condition, values)
    if rhd_conflict and "derived.rh_control_required" in dependencies:
        occ.applicability, occ.reason = "manual_review", "conflicting_rhd"
    elif ("lab.anti_rh_antibodies" in dependencies and values.get("derived.rh_control_required") is True
          and values.get("lab.anti_rh_antibodies") == "detected"):
        occ.applicability, occ.reason = "manual_review", "antibodies_detected"
    elif condition_value is False:
        occ.applicability, occ.reason = "not_applicable", "condition_false"
    elif not standard_profile and occ.order is None and not profile_missing:
        occ.applicability, occ.reason = "manual_review", "specialist_profile_required"
    elif not standard_profile and occ.order is None:
        occ.applicability, occ.reason = "needs_info", "episode_profile_unknown"
        occ.unresolved.append("episode.profile")
    elif condition_value is None:
        occ.applicability, occ.reason = "needs_info", "condition_unknown"
    if condition_value is None:
        occ.unresolved.extend(sorted(k for k in dependencies if values.get(k) in (None, "unknown")))
    if "derived.rh_control_required" in occ.unresolved and not rhd_conflict:
        occ.unresolved.remove("derived.rh_control_required")
        occ.unresolved.append("lab.rh_d")
    stopped = scope == "ended" and (stop_day is None or occ.start is None or occ.start > stop_day)
    if stopped:
        occ.timing, occ.timing_reason = "closed", "episode_ended"
        return
    if occ.reason == "booking_outside_source_window":
        occ.applicability = "not_applicable"
        return
    if occ.start is None:
        required = {"first_visit": "antenatal.booking.completed", "each_visit": "antenatal.visit.completed",
                    "by_order": "clinician_order", "on_indication": "clinician_order",
                    "individual_repeat": "clinician_plan"}.get(occ.kind)
        if "start_range_days" in item["schedule"]:
            required = "clinician_plan"
        if occ.applicability not in ("not_applicable", "manual_review"):
            if required and ga is not None:
                occ.unresolved.append(required)
                occ.reason = "dating_revision_changed" if stale_order else (occ.reason or "schedule_input_missing")
            if ga is None:
                occ.unresolved.append("dating")
                occ.reason = occ.reason or "needs_dating"
        return
    if scope == "dating_review":
        occ.applicability, occ.reason = "manual_review", "dating_review"
        return
    if ga is None:
        occ.unresolved.append("dating")
        occ.reason = occ.reason or "needs_dating"
        return
    if scope == "outside_supported_ga":
        occ.timing, occ.timing_reason = "closed", "outside_supported_ga"
    elif scope == "ended":
        occ.timing, occ.timing_reason = "closed", "episode_ended"
    elif ga < occ.start:
        occ.timing = "future"
    elif ga <= occ.end:
        occ.timing = "due"
    elif item["schedule"].get("late_policy") == "missed_window_review" and occ.order is None:
        occ.timing, occ.timing_reason = "missed_window", "missed_window_review"
    elif item["category"] in {"optional", "local_order"} or occ.kind == "ongoing":
        occ.timing, occ.timing_reason = "closed", "window_ended"
    else:
        occ.timing, occ.timing_reason = "overdue", item["schedule"].get("late_policy", "window_ended")


def _pick_bundle(occ, rows, demand):
    groups = defaultdict(dict)
    for row in rows:
        key = None
        if occ.item["id"] in SPECIMEN_ITEMS:
            key = row.get("specimen_id")
            if key is None:
                continue
        elif occ.item["id"] in STUDY_ITEMS:
            key = row.get("study_id")
            if key is None:
                continue
        candidates = groups[key]
        code = row["code"]
        if code not in candidates or demand[row["result_id"]] < demand[candidates[code]["result_id"]]:
            candidates[code] = row
    if not groups:
        return []
    chosen = min(groups.values(), key=lambda g: (-len(g), sum(demand[r["result_id"]] for r in g.values())))
    return [chosen[c] for c in occ.item["evidence"]["codes"] if c in chosen]


def _can_use(occ, row):
    if occ.visit_id and row.get("visit_id") != occ.visit_id:
        return False
    if row["code"] == "lab.fetal_rhd" and row["metadata"].get("assay_validated") is not True:
        return False
    if occ.order is not None:
        return (row.get("order_id") == occ.order["order_id"] and row.get("method") == occ.order["expected_method"]
                and row["at"] >= occ.order["at"])
    return row.get("order_id") is None or (
        occ.item["id"] == "kr288.anti_d" and row["order_id"] == row["metadata"].get("clinician_order_id"))


def _anti_d_valid(row, negatives, orders):
    metadata = row["metadata"]
    sample_id = metadata.get("anti_rh_result_id")
    if (not isinstance(metadata.get("clinician_order_id"), str)
            or metadata.get("prophylaxis_kind") != "scheduled_antenatal"):
        return False
    order = orders.get(metadata["clinician_order_id"])
    if order is None or row["at"] < order["at"] or row.get("method") != order["expected_method"]:
        return False
    if not order["schedule"]["start_day"] <= row["ga_days_at_observation"] <= order["schedule"]["end_day"]:
        return False
    candidates = [s for s in negatives if s["at"] < row["at"] and s["ga_days_at_observation"] >= 196
                  and not (s.get("fetus_id") and row.get("fetus_id") and s["fetus_id"] != row["fetus_id"])]
    if not candidates or any(s["value"] == "detected" and s["metadata"].get("confirmed_passive_anti_d") is not True
                             for s in candidates):
        return False
    sample = candidates[-1]
    return (sample["result_id"] == sample_id and sample["value"] == "not_detected" and sample.get("reported_at")
            and datetime.fromisoformat(sample["reported_at"]) <= row["at"])


def _pre_prophylaxis_late_sample(row, orders, administrations, as_of):
    if (row["value"] != "not_detected" or not row.get("reported_at")
            or row["metadata"].get("confirmed_passive_anti_d") is True):
        return False
    reference = row["metadata"].get("clinician_order_id")
    if not isinstance(reference, str) or reference not in orders:
        return False
    plan = orders[reference]
    report_at = datetime.fromisoformat(row["reported_at"])
    day = row["ga_days_at_observation"]
    given = [r["at"] for r in administrations if result_is_confirmed(r) and
             r["metadata"].get("clinician_order_id") == reference]
    return (plan["at"] <= row["at"] <= report_at <= min([as_of, *given])
            and (not given or row["at"] < min(given)) and day <= plan["schedule"]["end_day"])


def _allocate(occurrences, results, known, spec, subject_id, episode_id, as_of, stop_day, anti_d_orders):
    """Use complete in-window results first, then eligible late results, then partial evidence."""
    index = defaultdict(list)
    for row in results:
        index[row["code"]].append(row)
    group = spec["completion_contract"]["composite_reuse_group"]["t1_combined"]
    parent, children = group[0], set(group[1:])
    special = None
    candidates, late_candidates, used = {}, {}, set()
    eligible = [o for o in occurrences if o.start is not None and o.timing not in ("future", "unscheduled")
                and (stop_day is None or o.start <= stop_day)
                and (o.timing_reason != "episode_ended" or stop_day is not None)]
    eligible.sort(key=lambda o: (o.applicability != "applicable", not bool(o.visit_id or o.order),
                                  o.end - o.start, o.end, o.id))
    for occ in eligible:
        if occ.item["id"] == parent:
            special = occ
            continue
        end = occ.end if stop_day is None else min(occ.end, stop_day)
        candidates[occ.id], late_candidates[occ.id] = [], []
        for code in occ.item["evidence"]["codes"]:
            for row in index[code]:
                if not _can_use(occ, row):
                    continue
                if occ.item["id"] == "kr288.anti_d" and not _anti_d_valid(row, known["lab.anti_rh_antibodies"], anti_d_orders):
                    continue
                first = occ.start
                if occ.item["evidence"].get("allow_confirmed_preconception_report") and (
                        row["metadata"].get("carried_forward_preconception") is True
                        and row["ga_days_at_observation"] < 0):
                    first = row["ga_days_at_observation"]
                if evidence_matches(occ.item, row, subject_id=subject_id, episode_id=episode_id,
                                    start_day=first, end_day=end, as_of=as_of):
                    candidates[occ.id].append(row)
                elif (occ.late_allowed or (occ.item["id"] == "kr288.anti_rh.3"
                                           and _pre_prophylaxis_late_sample(row, anti_d_orders,
                                                                            known["proc.anti_d_given"], as_of))) and evidence_matches(occ.item, row, subject_id=subject_id, episode_id=episode_id,
                                                           start_day=end + 1, end_day=stop_day if stop_day is not None else spec["time"]["supported_days"][1],
                                                           as_of=as_of):
                    late_candidates[occ.id].append(row)
    demand = Counter(r["result_id"] for rows in candidates.values() for r in rows)
    _reserve_report_components(special, eligible, children, index["screen.t1.risk_report"], candidates, demand, used,
                               subject_id, episode_id, as_of)
    # A repeat's result goes to its exact occurrence before it can count for an earlier window.
    for occ in eligible:
        if occ is special or occ.fulfillment in ("satisfied", "performed"):
            continue
        rows = [r for r in candidates[occ.id] if r["result_id"] not in used]
        bundle = _pick_bundle(occ, rows, demand)
        if len(bundle) == len(occ.item["evidence"]["codes"]):
            occ.evidence = bundle
            occ.fulfillment = "satisfied" if occ.applicability == "applicable" else "performed"
            used.update(r["result_id"] for r in bundle)
    if special:
        _complete_combined(special, eligible, children, index, used, subject_id, episode_id, as_of)
    pending = [o for o in sorted(eligible, key=lambda o: (o.end, o.start, o.id), reverse=True)
               if o is not special and o.fulfillment == "not_done"]
    for occ in pending:
        if occ.applicability != "applicable":
            continue
        rows = [r for r in candidates[occ.id] if r["result_id"] not in used]
        late = [r for r in late_candidates[occ.id] if r["result_id"] not in used and not demand[r["result_id"]]]
        bundle = _pick_bundle(occ, rows + late, demand)
        if late and len(bundle) == len(occ.item["evidence"]["codes"]):
            occ.evidence, occ.fulfillment = bundle, "performed_late"
            used.update(r["result_id"] for r in bundle)
    for occ in pending:
        if occ.fulfillment == "not_done":
            bundle = _pick_bundle(occ, [r for r in candidates[occ.id] if r["result_id"] not in used], demand)
            if bundle:
                occ.evidence, occ.fulfillment = bundle, "partial"
                used.update(r["result_id"] for r in bundle)


def _reserve_report_components(parent, occurrences, children, reports, candidates, demand, used,
                               subject_id, episode_id, as_of):
    """Prefer the complete examination set explicitly linked by its final report."""
    if parent is None:
        return
    for report in reports:
        if not _can_use(parent, report) or not evidence_matches(
            parent.item, report, subject_id=subject_id, episode_id=episode_id,
            start_day=parent.start, end_day=parent.end, as_of=as_of,
        ):
            continue
        refs = report["metadata"].get("component_result_ids")
        if not isinstance(refs, list) or not all(isinstance(ref, str) for ref in refs):
            continue
        linked = set(refs)
        bundles = {}
        for occ in occurrences:
            if occ.item["id"] not in children or occ.item["id"] in bundles:
                continue
            rows = [r for r in candidates[occ.id] if r["result_id"] in linked
                    and r["result_id"] not in used and r["at"] <= report["at"]]
            bundle = _pick_bundle(occ, rows, demand)
            if len(bundle) == len(occ.item["evidence"]["codes"]):
                bundles[occ.item["id"]] = (occ, bundle)
        if set(bundles) != children or {r["result_id"] for _, rows in bundles.values() for r in rows} != linked:
            continue
        for occ, rows in bundles.values():
            occ.evidence = rows
            occ.fulfillment = "satisfied" if occ.applicability == "applicable" else "performed"
        used.update(linked)
        return


def _complete_combined(occ, eligible, children, index, used, subject_id, episode_id, as_of):
    components = [o for o in eligible if o.item["id"] in children and o.fulfillment in ("satisfied", "performed")]
    required = set(occ.item["evidence"]["codes"])
    shared = [r for o in components for r in o.evidence if r["code"] in required]
    occ.evidence = shared
    if shared:
        occ.fulfillment = "partial"
    if len(components) != len(children):
        return
    after = max(r["at"] for o in components for r in o.evidence)
    required_refs = {r["result_id"] for o in components for r in o.evidence}
    for r in index["screen.t1.risk_report"]:
        refs = r["metadata"].get("component_result_ids")
        if (not isinstance(refs, list) or not all(isinstance(ref, str) for ref in refs)
                or set(refs) != required_refs):
            continue
        if r["result_id"] not in used and r["at"] >= after and _can_use(occ, r) and evidence_matches(
            occ.item, r, subject_id=subject_id, episode_id=episode_id,
            start_day=occ.start, end_day=occ.end, as_of=as_of,
        ):
            occ.evidence = [*shared, r]
            occ.fulfillment = "satisfied" if occ.applicability == "applicable" else "performed"
            used.add(r["result_id"])
            return


def _position(occ, disposition, today, scope):
    reason, deferred_until = occ.reason, None
    if occ.fulfillment in ("satisfied", "performed") and occ.timing in ("overdue", "missed_window"):
        occ.timing, occ.timing_reason = "closed", "window_ended"
    if occ.fulfillment == "performed_late" and occ.timing == "overdue":
        occ.timing, occ.timing_reason = "closed", "performed_after_deadline"
    if (occ.timing in {"due", "overdue", "missed_window"} and disposition
            and occ.fulfillment not in ("satisfied", "performed_late")):
        if disposition["action"] == "declined":
            occ.fulfillment = "declined"
        elif today <= date.fromisoformat(disposition["until"]):
            occ.fulfillment, deferred_until = "deferred", disposition["until"]
    actions = []
    if scope in {"antenatal", "needs_dating"} and occ.timing != "future" and occ.fulfillment not in ("satisfied", "performed_late"):
        if occ.applicability == "manual_review":
            actions = [] if occ.reason == "specialist_profile_required" else ["clinician_review"]
        elif occ.applicability == "applicable" and occ.timing == "missed_window":
            actions = ["review_missed_window"]
        elif (occ.fulfillment not in ("declined", "deferred", "performed")
              and occ.item["category"] not in ("optional", "local_order")):
            if occ.applicability == "needs_info":
                actions = [] if occ.reason == "episode_profile_unknown" else ["resolve_applicability"]
            elif occ.applicability != "applicable":
                actions = []
            elif occ.timing == "overdue":
                actions = ["review_before_anti_d" if occ.timing_reason == "review_before_anti_d" else "review_overdue"]
            elif occ.timing == "due":
                actions = ["clinician_review" if occ.item["category"] == "clinician_review" else "review_due"]
            elif set(occ.unresolved) - {"antenatal.booking.completed", "antenatal.visit.completed"}:
                actions = ["resolve_schedule"]
    if occ.fulfillment == "performed_late":
        reason = "performed_after_deadline"
    if occ.item["id"] == "kr288.gbs" and any(r["value"] == "positive" for r in occ.evidence):
        actions.append("review_gbs_for_delivery")
    evidence = {r["code"] for r in occ.evidence}
    return TimelinePosition(item_id=occ.item["id"], occurrence_id=occ.id, title=occ.item["title"],
                            category=occ.item["category"], schedule_kind=occ.kind, applicability=occ.applicability,
                            timing=occ.timing, fulfillment=occ.fulfillment, start_day=occ.start, end_day=occ.end,
                            deadline_is_clinical=occ.start is not None and occ.kind not in ("first_visit", "each_visit"),
                            reason=reason, timing_reason=occ.timing_reason, evidence_ids=[r["result_id"] for r in occ.evidence],
                            missing_evidence_codes=[c for c in occ.item["evidence"]["codes"] if c not in evidence],
                            unresolved_inputs=occ.unresolved, required_action_ids=actions, source_refs=occ.item["source_refs"],
                            visit_id=occ.visit_id, order_id=occ.order["order_id"] if occ.order else None,
                            deferred_until=deferred_until)


def _weekly_view(ga, maximum, positions):
    week = ga // 7
    first, last = week * 7, min(week * 7 + 6, maximum)
    windows = [{"occurrence_id": p.occurrence_id, "start_day": max(first, p.start_day),
                "end_day": min(last, p.end_day)} for p in positions if p.start_day is not None and p.applicability == "applicable"
               and p.start_day <= last and first <= p.end_day]
    carryover = [p.occurrence_id for p in positions if p.timing in ("overdue", "missed_window")
                 and p.end_day < first and p.required_action_ids]
    return {"week": week, "start_day": first, "end_day": last, "windows": windows, "carryover_ids": carryover}


def _bmi(known):
    codes = ("anthro.weight_kg", "person.height_cm")
    if all(known[c] and finite_number(known[c][-1]["value"]) and known[c][-1]["value"] > 0 for c in codes):
        weight, height = (known[c][-1] for c in codes)
        try:
            value = weight["value"] / (height["value"] / 100) ** 2
        except (OverflowError, ZeroDivisionError):
            return None
        if finite_number(value):
            return {"value": round(value, 1), "evidence_ids": [weight["result_id"], height["result_id"]],
                    "measured_at": weight["at"]}
    return None


def build_weekly_timeline(facts, kb, *, subject_id, episode_id, as_of, tz, episode_ended=False, ended_at=None):
    """Build the internal preview from the same observation journal and snapshot cutoff as the core."""
    if as_of.utcoffset() is None:
        raise ValueError("Timeline cutoff must have a timezone")
    spec = kb.timeline
    today = local_date(as_of, tz)
    visible = [f for f in facts if f["observed_at"] <= as_of and f.get("status", "final") == "final"]
    events = _events(visible, subject_id, episode_id, tz)
    maximum = spec["time"]["supported_days"][1]
    delivery = recorded_transition(visible, subject_id, episode_id)
    stop_at = min((at for at in (ended_at, delivery["observed_at"] if delivery else None) if at is not None), default=None)
    until = min(as_of, stop_at) if stop_at else as_of
    visible = [f for f in visible if f["observed_at"] <= until]
    dating = resolve_dating([f for f in visible if f["concept"].startswith("dating.")], kb.policy["dating"])
    edd = date.fromisoformat(dating["edd"]) if dating["edd"] else None
    revision = sha256(f"{dating['obs_id']}:{dating['method']}:{edd}".encode()).hexdigest()[:20] if edd else None
    ga = ga_on(edd, local_date(until, tz)) if edd else None
    stop_day = ga if stop_at else None
    scope = _scope(ga, episode_ended or delivery is not None, maximum)
    if scope == "antenatal" and dating["unresolved"]:
        scope = "dating_review"
    clinical_facts = [r for r in events["timeline.fact"] if r["at"] <= until and r["fetus_id"] is None]
    population_day = local_date(until, tz)
    fetus_id = next((r["value"] for r in reversed(clinical_facts) if r["code"] == "episode.fetus_id"
                     and (not r["valid_until"] or population_day <= date.fromisoformat(r["valid_until"]))), None)
    results = _results(visible, [r for r in events["timeline.result"] if r["at"] <= until
                                 and r["fetus_id"] in (None, fetus_id)], spec, kb.concepts,
                       dating, edd, subject_id, episode_id, tz)
    values, rhd_conflict, known = _condition_values(clinical_facts, results, population_day)
    antibodies = known["lab.anti_rh_antibodies"]
    clinical_antibodies = [r for r in antibodies if r["metadata"].get("confirmed_passive_anti_d") is not True]
    detected_antibodies = [r for r in clinical_antibodies if r["value"] == "detected"]
    plurality = next((f["value"] for f in reversed(visible) if f["concept"] == "pregnancy.plurality"), None)
    profile = values.get("episode.profile")
    standard = profile == "normal_singleton" and plurality in (None, 1)
    profile_missing = profile in (None, "unknown") and plurality in (None, 1)
    visits = [{**v, "day": ga_on(edd, v["today"])} for v in events["timeline.visit"]
              if edd and v["at"] <= until and v["fetus_id"] is None and 0 <= ga_on(edd, v["today"]) <= maximum]
    booking = next((v for v in visits if v["booking"]), None)
    by_item = defaultdict(list)
    stale = set()
    for order in events["timeline.order"]:
        if order["status"] == "active" and order["at"] <= until and order["fetus_id"] in (None, fetus_id):
            if order["dating_revision"] == revision:
                by_item[order["item_id"]].append(order)
            else:
                stale.add(order["item_id"])
    dispositions = {r["occurrence_id"]: r for r in events["timeline.disposition"] if r["at"] <= until
                    and r["fetus_id"] in (None, fetus_id)}
    occurrences = []
    for item in spec["items"]:
        orders = by_item[item["id"]]
        single_plan = item["schedule"]["kind"] == "individual_repeat" or "start_range_days" in item["schedule"]
        if single_plan and len(orders) > 1 and scope != "ended":
            occurrences.append(Occurrence(item, applicability="manual_review", reason="conflicting_clinician_plans",
                                          unresolved=["clinician_plan"]))
            continue
        late_booking = bool(booking and item["schedule"].get("late_booking_rhd_profile")
                            and booking["day"] > item["schedule"]["booking_latest_day"]
                            and not any(0 <= r["ga_days_at_observation"] < booking["day"] for r in clinical_antibodies))
        expanded = _occurrences(item, episode_id, booking, visits, orders, late_booking=late_booking)
        if not (standard or profile_missing) and item["schedule"]["kind"] not in ORDER_KINDS:
            expanded = [o for o in expanded if o.order] + _specialist_occurrences([o for o in expanded if not o.order], orders)
        if scope == "ended":
            expanded = [o for o in expanded if stop_day is not None and o.start <= stop_day]
        no_booking_window = booking and item["schedule"]["kind"] == "first_visit" and (
            booking["day"] > item["schedule"].get("booking_latest_day", maximum))
        for occ in expanded or [Occurrence(item, reason="booking_outside_source_window" if no_booking_window else None)]:
            conditions = values
            if occ.start is not None and item["id"] in {"kr288.anti_rh.2", "kr288.anti_rh.3", "kr288.anti_d"}:
                prior = [r for r in clinical_antibodies if r["ga_days_at_observation"] < occ.start]
                # The sample in a repeat window cannot supply that repeat's indication.
                # A confirmed positive later in the episode still requires specialist review.
                if item["id"] == "kr288.anti_d":
                    prior = [r for r in clinical_antibodies if 196 <= r["ga_days_at_observation"] <= ga]
                conditions = values | {"lab.anti_rh_antibodies":
                    "detected" if detected_antibodies else prior[-1]["value"] if prior else None}
            _evaluate(occ, standard_profile=standard, profile_missing=profile_missing, values=conditions,
                      rhd_conflict=rhd_conflict, ga=ga, scope=scope, stop_day=stop_day, stale_order=item["id"] in stale)
            occurrences.append(occ)
    if ga is not None and ga >= 0 and scope != "dating_review":
        _allocate(occurrences, results, known, spec, subject_id, episode_id, until,
                  min(stop_day, maximum) if stop_day is not None else maximum if ga > maximum else None,
                  {o["order_id"]: o for o in by_item["kr288.anti_d"]})
    legacy_dispositions = {}
    for f in visible:
        if f["concept"] != "careplan.action" or f["source"] != "doctor":
            continue
        item_id, sep, period = f["value"]["item"].partition("@")
        target, legacy_period = DISPOSITION_ALIASES.get(item_id, (None, None))
        if target and (not sep or period == legacy_period):
            legacy_dispositions[target] = {**f["value"], "at": f["observed_at"], "item_id": target}
    positions = []
    for occ in occurrences:
        explicit = dispositions.get(occ.id)
        legacy = legacy_dispositions.get(occ.item["id"]) if occ.order is None else None
        if legacy and legacy["action"] == "deferred" and legacy.get("until", "") <= today.isoformat():
            legacy = None
        options = [d for d in (explicit, legacy) if d and d["item_id"] == occ.item["id"]]
        disposition = max(options, key=lambda r: r["at"], default=None)
        positions.append(_position(occ, disposition, today, scope))
    actions = {"outside_supported_ga": ["review_outside_supported_ga"], "needs_dating": ["resolve_dating"],
               "dating_review": ["review_dating"]}.get(scope, [])
    if profile_missing and scope == "antenatal":
        actions.append("resolve_episode_profile")
    if standard and not booking and scope == "antenatal":
        actions.append("record_first_clinical_visit")
    if not (standard or profile_missing) and scope == "antenatal":
        actions.append("review_specialist_profile")
    result_conflicts = [{"result_id": c["result_id"], "codes": c["codes"]} for c in events["conflicts"]
                        if c["fetus_ids"] & {None, fetus_id}]
    if result_conflicts:
        actions.append("review_conflicting_result_identity")
    if known["lab.rh_d"] and booking and booking["day"] >= 140 and values["derived.rh_control_required"] is True:
        if not any(r["ga_days_at_observation"] >= 0 for r in clinical_antibodies):
            actions.append("review_rhd_at_late_booking")
    if scope == "antenatal" and any(r["value"] >= 5.1 for r in known["lab.glucose_fasting_venous"]):
        actions.append("review_elevated_fasting_glucose")
    if detected_antibodies and values.get("lab.rh_d") == "negative":
        actions.append("review_detected_rh_antibodies")
    if values.get("derived.rh_control_required") is True and not detected_antibodies:
        sensitizing_events = {f["id"] for f in visible if f["concept"] == "symptom.bleeding"
                              and (edd is None or ga_on(edd, local_date(f["observed_at"], tz)) >= 0)}
        if delivery and delivery["value"].get("kind") == "pregnancy_loss":
            sensitizing_events.add(delivery["id"])
        addressed = {r["metadata"]["sensitizing_event_observation_id"] for r in events["timeline.result"]
                     if r["code"] == "proc.anti_d_given" and r["fetus_id"] is None and result_is_confirmed(r)
                     and r["metadata"].get("prophylaxis_kind") == "sensitizing_event"
                     and type(r["metadata"].get("sensitizing_event_observation_id")) is int
                     and any(f["id"] == r["metadata"]["sensitizing_event_observation_id"] and f["observed_at"] <= r["at"]
                             for f in visible)}
        if sensitizing_events - addressed:
            actions.append("review_rh_sensitizing_event")
    supplemental = [p for p in positions if p.item_id == "kr288.ogtt" and p.order_id
                    and p.fulfillment in ("satisfied", "performed")]
    if supplemental:
        for p in positions:
            if p.item_id == "kr288.ogtt" and p.order_id is None and p.timing == "missed_window":
                p.required_action_ids = []
                p.reason = "addressed_by_late_ogtt_order"
    midnight = datetime.combine(today + timedelta(days=1), time.min, tzinfo=ZoneInfo(tz))
    future = [f["observed_at"] for f in facts if f["observed_at"] > as_of]
    return WeeklyTimeline(package_id=spec["id"], package_version=spec["version"], subject_id=subject_id, episode_id=episode_id,
                          fetus_id=fetus_id, as_of=as_of, knowledge_cutoff=as_of, ga_days=ga, dating_revision=revision, scope=scope,
                          required_action_ids=actions, phase=(delivery["value"].get("kind", "delivery") if delivery else "closed" if episode_ended
                                                               else "antenatal"),
                          next_invalidation_at=None if scope == "ended" else min([midnight, *future]),
                          trimester=trimester_at(ga),
                          week=_weekly_view(ga, maximum, positions) if scope == "antenatal" else None,
                          positions=positions, bmi_current=_bmi(known), result_conflicts=result_conflicts)
