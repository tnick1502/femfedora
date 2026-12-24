"""Public and reasoning views over the same day-precise calendar."""

from __future__ import annotations

from datetime import date, timedelta

from .ga import fmt_ga
from .model import Task

DONE = {"satisfied", "performed", "performed_late"}
TIMING_STATUS = {"due": "missing", "future": "planned", "overdue": "overdue", "missed_window": "missed_window"}


def displayed_positions(state, kb, *, clinician=False):
    calendar = state.timeline_v1_1
    if not calendar or state.antenatal_closed:
        return []
    items = {item["id"]: item for item in kb.timeline["items"]}
    ga = calendar.ga_days
    origin = (date.fromisoformat(state.meta.as_of_date) - timedelta(days=ga)
              if calendar.scope == "antenatal" else None)
    rows = []
    for position in calendar.positions:
        item = items[position.item_id]
        if not clinician and (not item.get("patient_title") or position.category in ("local_order", "clinician_review")):
            continue
        if not position.occurrence_id or position.applicability == "not_applicable":
            continue
        if not clinician and position.applicability != "applicable" and position.fulfillment not in DONE:
            continue
        if not clinician and position.reason == "addressed_by_late_ogtt_order":
            continue
        if not clinician and position.timing_reason == "before_first_visit":
            continue
        if position.fulfillment in DONE:
            status = "present"
        elif position.fulfillment in ("declined", "deferred"):
            status = position.fulfillment
        elif position.applicability in ("needs_info", "manual_review"):
            status = "needs_info"
        else:
            status = TIMING_STATUS.get(position.timing, "unscheduled")
        if (not clinician and position.item_id == "kr288.ogtt" and status in {"missing", "planned"}
                and "review_glucose_method" in calendar.required_action_ids):
            continue
        if status == "unscheduled":
            continue
        start, end = position.start_day, position.end_day
        period = fmt_ga(start)
        if end != start:
            period = f"{period}–{fmt_ga(end)}"
        when = "future" if ga is None or ga < start else "past" if ga > end else "now"
        rows.append({"id": position.occurrence_id, "check_id": position.item_id,
                     "title": item["title"] if clinician else item["patient_title"], "kind": item["kind"],
                     "category": position.category,
                     "period": period, "when": when, "status": status, "preview": True,
                     "start_day": start, "end_day": end, "reason": position.timing_reason or position.reason,
                     "start_date": (origin + timedelta(days=start)).isoformat() if origin else None,
                     "end_date": (origin + timedelta(days=end)).isoformat() if origin else None,
                     "days_until_start": start - ga if origin else None, "days_until_end": end - ga if origin else None,
                     "deadline_is_clinical": position.deadline_is_clinical, "fulfillment": position.fulfillment,
                     "evidence_ids": position.evidence_ids if clinician else [],
                     "missing_evidence_codes": position.missing_evidence_codes if clinician else [],
                     "late": position.fulfillment == "performed_late", "until": position.deferred_until,
                     "missing_facts": position.unresolved_inputs, "evidence": [],
                     "clinician_actions": position.required_action_ids if clinician else []})
    return sorted(rows, key=lambda row: (row["start_day"], row["end_day"], row["id"]))


def public_tasks(state, kb):
    """Draft examinations may be displayed as calendar facts. Safety checks remain actionable."""
    tasks = [t for t in state.todo if t.id.startswith("alert:") or t.id in ("dating", "dating.review", "review.hb_metadata")
             or (t.id == "anamnesis" and any(reason.startswith("нужно для:") for reason in t.why))]
    return [Task(id="urgent:" + a.rule_id, title=a.text, text=a.text, kind="urgent",
                 priority=0, why=[a.rule_id]) for a in state.urgent()] + tasks


def safety_summary(state):
    if state is None:
        return {"coverage": "unavailable", "assessment_status": "unavailable", "scope": "recorded_facts_only"}
    status = ("unavailable" if state.safety_coverage == "unavailable"
              else "incomplete" if state.safety_coverage == "baseline_only" or state.pending_checks
              else "assessed")
    return {"coverage": state.safety_coverage, "assessment_status": status, "scope": "recorded_facts_only"}
