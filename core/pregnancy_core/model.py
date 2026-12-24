"""PregnancyState — типизированный документ состояния. Только данные и вопросы к ним, без расчётов.

Собирает его state.build_state (один конвейер), хранится он как JSON в snapshot,
читается обратно в тот же класс. Лишнее или пропущенное поле — ошибка сразу, а не тихий KeyError в приложении.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict

from .timeline_models import WeeklyTimeline


class Model(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Meta(Model):
    pregnancy_id: str | None = None
    facts_seq: int = 0
    engine_version: str = ""
    kb_version: str
    as_of_date: str
    next_safety_check_at: datetime | None = None
    timeline_retry_at: datetime | None = None


class Dating(Model):
    status: Literal["OK", "MISSING"]
    method: str | None
    edd: str | None
    anchor: str | None = None
    confidence: Literal["high", "low"] | None
    conflicts: list[dict]
    obs_id: int | None
    unresolved: list[str] = []
    biometry_note: str | None = None


class Week(Model):
    ga_days: int
    label: str                    # "23+4"
    week: int                     # полные недели
    trimester: Literal[1, 2, 3] | None
    periods: list[str]            # активные периоды таймлайна


class Fact(Model):
    value: Any
    observed_at: str
    ga: str | None
    ga_days: int | None = None
    obs_id: int
    source: str
    reported_at: str | None = None
    corrected: bool = False


Status = Literal["present", "missing", "overdue", "missed_window", "planned", "not_applicable",
                 "needs_info", "declined", "deferred", "unscheduled"]


class Expectation(Model):
    """Одно прикрепление проверки к периоду: «гемоглобин в 18–20 нед.»."""
    id: str                       # "hb@w18-20"
    check_id: str
    kind: str
    title: str
    period: str                   # "18–20"
    when: Literal["past", "now", "future"]
    status: Status
    evidence: list[int] = []
    missing_facts: list[str] = []
    reason: str | None = None
    until: str | None = None
    late: bool = False            # закрыто фактом позже окна
    weeks_left: int | None = None
    starts_in_weeks: int | None = None
    preview: bool | None = None
    start_day: int | None = None
    end_day: int | None = None
    start_date: str | None = None
    end_date: str | None = None
    days_until_start: int | None = None
    days_until_end: int | None = None
    deadline_is_clinical: bool = False
    category: str | None = None
    fulfillment: str | None = None
    evidence_ids: list[str] = []
    missing_evidence_codes: list[str] = []
    clinician_actions: list[str] = []


class RiskCard(Model):
    component_id: str
    version: str
    title: str
    kind: Literal["calculator", "ml"]
    mode: Literal["RULE_ONLY", "SHADOW", "ASSIST"]
    attached: str                 # период таймлайна или "по запросу"
    status: Literal["OK", "INSUFFICIENT_DATA", "MANUAL_REVIEW", "NOT_APPLICABLE", "MODEL_UNAVAILABLE",
                    "MODEL_ERROR", "COMPONENT_ERROR"]
    category: str | None
    category_floor: str | None = None
    value: float | int | None
    missing: list[str]
    reasons: list[str]
    urgent: bool = False          # функция калькулятора сказала «срочно» -> есть и в alerts
    details: dict | None = None


class Alert(Model):
    rule_id: str
    version: int
    level: Literal["emergency", "urgent", "contact_doctor"]
    text: str
    because: list[str]
    evidence: list[int]
    source_refs: list[dict]
    incident_id: str | None = None
    evidence_revisions: dict[int, str] = {}
    life_status: Literal["current", "needs_followup"] = "current"


class PendingCheck(Model):
    rule_id: str
    version: int
    action: str
    text: str
    missing: list[str]
    evidence: list[int]


class Symptom(Model):
    code: str
    obs_id: int
    reported_at: str
    severity: int | None
    measurements: dict[str, int | float | bool] = {}
    assessment: Literal["typical_for_term", "discuss_with_doctor", "red_flag", "no_guide"]
    guide_id: str | None = None
    alerts: list[str] | None = None
    note: str | None = None


class Conflict(Model):
    rule_id: str
    names: list[str]
    text: str


class KnowledgeRef(Model):
    item_id: str
    version: int
    why: str


class Task(Model):
    """Одна строка «что сделать»: проверка из checks.yaml (или просьба от флага), с причинами."""
    id: str                       # id проверки или "alert:<rule_id>"
    title: str
    kind: str
    priority: int                 # 0 срочно · 1 просрочено · 2 на этой неделе · 3 нужно для расчёта · 4 скоро
    why: list[str]                # "просрочено (4–12)", "нужно для: ПГТТ 75 г", "условие: Антирезусные антитела"
    concepts: list[str] = []      # какие именно данные внести
    text: str | None = None       # что сказать пациентке (из базы знаний)


class PregnancyState(Model):
    meta: Meta
    dating: Dating
    week: Week | None
    latest: dict[str, Fact]
    last_partial_bp: Fact | None = None  # отдельное САД или ДАД, не входящее в пару
    derived: dict[str, Any]
    series: dict[str, list[dict]]
    conflicts: list[Conflict]
    timeline: list[Expectation]
    timeline_v1_1: WeeklyTimeline | None = None
    antenatal_closed: bool = False
    ended_on: str | None = None         # местная дата завершения эпизода
    ended_at: datetime | None = None
    has_postnatal_observations: bool = False
    risks: list[RiskCard]
    lab_review: dict[str, Literal["no_trigger", "verify", "low", "high", "prior", "scope"]] = {}
    lab_discrepancies: dict[str, int] = {}
    fasting_glucose: Fact | None = None
    gbs_pending: bool = False
    alerts: list[Alert]
    safety_followups: list[Alert] = []
    safety_coverage: Literal["available", "baseline_only", "unavailable"] = "unavailable"
    pending_checks: list[PendingCheck]
    symptoms: list[Symptom]
    knowledge: list[KnowledgeRef]
    todo: list[Task]              # единый список «что сделать»: таймлайн + входы рисков + просьбы флагов

    # ---- вопросы к состоянию: «что есть на этой неделе и чего нет»
    def now(self) -> list[Expectation]:
        return [e for e in self.timeline if e.when == "now"]

    def have(self) -> list[Expectation]:
        return [e for e in self.now() if e.status == "present"]

    def missing(self) -> list[Expectation]:
        return [e for e in self.now() if e.status in ("missing", "needs_info")]

    def overdue(self) -> list[Expectation]:
        return [e for e in self.timeline if e.status in ("overdue", "missed_window")]

    def upcoming(self) -> list[Expectation]:
        return [e for e in self.timeline if e.when == "future" and e.starts_in_weeks is not None]

    def risk(self, component_id: str) -> RiskCard | None:
        return next((r for r in self.risks if r.component_id == component_id), None)

    def urgent(self) -> list[Alert]:
        return [a for a in self.alerts if a.level in ("emergency", "urgent")]

    def visible_risks(self) -> list[RiskCard]:
        return [r for r in self.risks if r.mode != "SHADOW"]

    def value(self, concept: str):
        f = self.latest.get(concept)
        return f.value if f else self.derived.get(concept)
