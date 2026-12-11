"""Public state contract for the development calendar projection."""

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict


class TimelineModel(BaseModel):
    model_config = ConfigDict(extra="forbid")

Applicability = Literal["applicable", "not_applicable", "needs_info", "manual_review"]
Timing = Literal["unscheduled", "future", "due", "overdue", "missed_window", "closed"]
Fulfillment = Literal["not_done", "partial", "performed", "performed_late", "satisfied", "declined", "deferred"]


class TimelineSource(TimelineModel):
    source: str
    section: str


class TimelinePosition(TimelineModel):
    item_id: str
    occurrence_id: str | None
    title: str
    category: Literal["routine", "indicated", "optional", "local_order", "clinician_review"]
    schedule_kind: str
    applicability: Applicability
    timing: Timing
    fulfillment: Fulfillment
    start_day: int | None
    end_day: int | None
    deadline_is_clinical: bool
    reason: str | None
    timing_reason: str | None
    evidence_ids: list[str]
    missing_evidence_codes: list[str]
    unresolved_inputs: list[str]
    required_action_ids: list[str]
    source_refs: list[TimelineSource]
    visit_id: str | None = None
    order_id: str | None = None
    deferred_until: str | None = None


class WeekSlice(TimelineModel):
    occurrence_id: str
    start_day: int
    end_day: int


class TimelineWeek(TimelineModel):
    week: int
    start_day: int
    end_day: int
    windows: list[WeekSlice]
    carryover_ids: list[str]


class TimelineBmi(TimelineModel):
    value: float
    unit: Literal["kg/m2"] = "kg/m2"
    evidence_ids: list[str]
    measured_at: datetime


class TimelineResultConflict(TimelineModel):
    result_id: str
    codes: list[str]


class WeeklyTimeline(TimelineModel):
    preview: Literal[True] = True
    clinical_activation_approved: Literal[False] = False
    package_id: str
    package_version: str
    subject_id: str
    episode_id: str
    fetus_id: str | None
    as_of: datetime
    knowledge_cutoff: datetime
    ga_days: int | None
    trimester: Literal[1, 2, 3] | None
    dating_revision: str | None
    scope: Literal["antenatal", "needs_dating", "dating_review", "outside_supported_ga", "ended"]
    phase: Literal["antenatal", "delivery", "pregnancy_loss", "closed"] = "antenatal"
    required_action_ids: list[str]
    next_invalidation_at: datetime | None
    week: TimelineWeek | None
    positions: list[TimelinePosition]
    result_conflicts: list[TimelineResultConflict] = []
    bmi_current: TimelineBmi | None = None
