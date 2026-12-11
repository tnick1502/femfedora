"""Public and reasoning views over the same day-precise calendar."""

from __future__ import annotations

from .ga import fmt_ga

DONE = {"satisfied", "performed", "performed_late"}
TIMING_STATUS = {"due": "missing", "future": "planned", "overdue": "overdue", "missed_window": "missed_window"}


def displayed_positions(state, kb, *, clinician=False):
    calendar = state.timeline_v1_1
    if not calendar or state.antenatal_closed:
        return []
    items = {item["id"]: item for item in kb.timeline["items"]}
    rows = []
    for position in calendar.positions:
        item = items[position.item_id]
        if not clinician and (not item.get("patient_title") or position.category in ("local_order", "clinician_review")):
            continue
        if not position.occurrence_id or position.applicability == "not_applicable":
            continue
        if not clinician and position.applicability != "applicable" and position.fulfillment not in DONE:
            continue
        if position.fulfillment in DONE:
            status = "present"
        elif position.fulfillment in ("declined", "deferred"):
            status = position.fulfillment
        elif position.applicability in ("needs_info", "manual_review"):
            status = "needs_info"
        else:
            status = TIMING_STATUS.get(position.timing, "unscheduled")
        if status == "unscheduled":
            continue
        start, end = position.start_day, position.end_day
        period = fmt_ga(start)
        if end != start:
            period = f"{period}–{fmt_ga(end)}"
        ga = calendar.ga_days
        when = "future" if ga is None or ga < start else "past" if ga > end else "now"
        rows.append({"id": position.occurrence_id, "check_id": position.item_id,
                     "title": item["title"] if clinician else item["patient_title"], "kind": item["kind"],
                     "period": period, "when": when, "status": status, "preview": True,
                     "start_day": start, "end_day": end, "reason": position.timing_reason or position.reason,
                     "late": position.fulfillment == "performed_late", "until": position.deferred_until,
                     "missing_facts": position.unresolved_inputs, "evidence": [],
                     "clinician_actions": position.required_action_ids if clinician else []})
    return rows


def public_tasks(state, kb):
    """Draft examinations may be displayed as calendar facts. Safety checks remain actionable."""
    tasks = [t for t in state.todo if t.id.startswith("alert:") or t.id in ("dating", "dating.review", "review.hb_metadata")
             or (t.id == "anamnesis" and any(reason.startswith("нужно для:") for reason in t.why))]
    return tasks


def safety_summary(state):
    if state is None:
        return {"coverage": "unavailable", "assessment_status": "unavailable", "scope": "recorded_facts_only"}
    status = ("unavailable" if state.safety_coverage == "unavailable"
              else "incomplete" if state.safety_coverage == "baseline_only" or state.pending_checks
              else "assessed")
    return {"coverage": state.safety_coverage, "assessment_status": status, "scope": "recorded_facts_only"}
