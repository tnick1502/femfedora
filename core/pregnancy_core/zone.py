"""Зона внимания поверх клинических правил, снимка и анализа текущей реплики."""

from __future__ import annotations

from typing import Literal

from pydantic import Field, ValidationError

from .calendar_view import displayed_positions
from .conditions import usable
from .kb import KB
from .model import Model, PregnancyState
from .reasoning import (ALERT_PRIORITY, PROFESSIONAL_MESSAGE_TEXT, URGENT_MESSAGE_TEXT, MessageSafety,
                        ReasoningSignals, message_safety_route)
from .rules import UnresolvedAlert

Color = Literal["green", "yellow", "red"]
Priority = Literal["emergency", "urgent", "contact_professional", "measurement_required",
                   "review", "insufficient_data", "none"]
ClinicalScope = Literal["recorded_facts_only", "safety_only", "unavailable"]
ClinicalCoverage = Literal["evaluated", "limited", "unavailable"]


class ZoneDetail(Model):
    code: str
    text: str
    ref: str | None = None
    ref_version: str | None = None
    status: str | None = None
    evidence: list[int] = Field(default_factory=list)
    missing: list[str] = Field(default_factory=list)
    because: list[str] = Field(default_factory=list)
    source_refs: list[dict] = Field(default_factory=list)


class ZoneReason(ZoneDetail):
    color: Color
    priority: Priority


class ZoneSnapshot(Model):
    facts_seq: int
    kb_version: str
    engine_version: str
    kb_review: Literal["includes_draft", "reviewed", "unknown"]
    episode_status: Literal["active", "ended"] | None = None


class ZoneAssessment(Model):
    version: Literal["zone-v2"] = "zone-v2"
    color: Color
    priority: Priority
    clinical_scope: ClinicalScope
    clinical_coverage: ClinicalCoverage
    has_message: bool = False
    message_safety: MessageSafety = "not_assessed"
    as_of_date: str | None = None
    snapshot: ZoneSnapshot | None = None
    reasons: list[ZoneReason] = Field(min_length=1)
    notes: list[ZoneDetail] = Field(default_factory=list)


PRIORITY_COLOR: dict[Priority, Color] = {
    "emergency": "red", "urgent": "red", "contact_professional": "yellow",
    "measurement_required": "yellow", "review": "yellow", "insufficient_data": "yellow", "none": "green",
}
PRIORITY_ORDER = {priority: index for index, priority in enumerate(PRIORITY_COLOR)}
SAFETY_REASON_CODES = {"clinical_alert", "pending_check", "safety_followup"}
MESSAGE_CODES = {"message_urgent", "message_professional", "message_not_assessed"}

# Категории берутся из действующих калькуляторов. Срочные результаты уже входят в alerts.
CALCULATOR_FOLLOWUP = {
    "calc.anaemia_who": ({"mild", "moderate"}, "Гемоглобин ниже диапазона калькулятора."),
    "calc.ogtt_who": ({"gdm_criteria", "diabetes_in_pregnancy_criteria"}, "Результат ПГТТ достиг порога калькулятора."),
    "calc.preeclampsia_history": ({"screening_criteria_met"}, "В анамнезе отмечены факторы риска для обсуждения с врачом."),
    "calc.epds": ({"further_assessment"}, "Результат EPDS требует дальнейшей оценки."),
}
CALCULATOR_ISSUES = {
    "MANUAL_REVIEW": "Входные данные требуют проверки",
    "MODEL_UNAVAILABLE": "Оценка недоступна",
    "MODEL_ERROR": "Оценка недоступна",
    "COMPONENT_ERROR": "Оценка недоступна",
}
CALENDAR_REVIEW = {
    "review_detected_rh_antibodies": "Обнаружены резус-антитела. Результат требует оценки врача.",
    "review_elevated_fasting_glucose": "Лабораторная глюкоза натощак достигла порога. Результат требует оценки врача.",
    "review_conflicting_result_identity": "Получены противоречивые версии лабораторного результата.",
    "review_specialist_profile": "Для этой беременности календарь наблюдения определяет специалист.",
}


def _reason(priority: Priority, code: str, text: str, **detail) -> ZoneReason:
    return ZoneReason(priority=priority, color=PRIORITY_COLOR[priority], code=code, text=text, **detail)


def _assessment(reasons: list[ZoneReason], clinical_scope: ClinicalScope, *,
                as_of_date: str | None = None, snapshot: ZoneSnapshot | None = None,
                notes: list[ZoneDetail] | None = None, has_message: bool = False,
                message_safety: MessageSafety = "not_assessed") -> ZoneAssessment:
    notes = notes or []
    ordered = sorted(reasons, key=lambda reason: PRIORITY_ORDER[reason.priority])
    if not ordered:
        ordered = [_reason("none", "no_attention_signals",
                           "Среди проверенных записей и доступных результатов сигналы для внепланового внимания не выявлены.")]
    coverage: ClinicalCoverage = "evaluated"
    if clinical_scope == "unavailable":
        coverage = "unavailable"
    elif (clinical_scope == "safety_only"
          or any(r.code not in MESSAGE_CODES and r.priority in ("insufficient_data", "measurement_required") for r in ordered)
          or any(note.code in {"assessment_gap", "baseline_safety_coverage", "optional_observation_gap"} for note in notes)):
        coverage = "limited"
    return ZoneAssessment(color=ordered[0].color, priority=ordered[0].priority, clinical_scope=clinical_scope,
                          clinical_coverage=coverage, has_message=has_message, message_safety=message_safety,
                          as_of_date=as_of_date, snapshot=snapshot, reasons=ordered, notes=notes)


def _safety_reasons(safety: dict) -> list[ZoneReason]:
    alerts = sorted(safety.get("alerts", []), key=lambda row: ALERT_PRIORITY[row["level"]])
    return [
        _reason("contact_professional" if alert["level"] == "contact_doctor" else alert["level"],
                "clinical_alert", alert["text"], ref=alert["rule_id"], status=alert["level"],
                ref_version=str(alert["version"]) if "version" in alert else None,
                evidence=alert.get("evidence", []), because=alert.get("because", []),
                source_refs=alert.get("source_refs", []))
        for alert in alerts
    ] + [
        _reason("measurement_required", "pending_check", check["text"], ref=check["rule_id"],
                ref_version=str(check["version"]) if "version" in check else None, status=check.get("action"),
                evidence=check.get("evidence", []), missing=check.get("missing", []))
        for check in safety.get("pending_checks", [])
    ] + [
        _reason("review", "safety_followup", "Исход прежнего сигнала ещё не подтверждён специалистом.",
                ref=row["rule_id"], status="needs_followup", evidence=row.get("evidence", []))
        for row in safety.get("followups", [])
    ]


def _recorded_reasons(state: PregnancyState, safety: dict, kb: KB | None,
                      unresolved_alerts: list[UnresolvedAlert] | None) -> list[ZoneReason]:
    reasons = _safety_reasons(safety)
    covered_symptoms = {observation for reason in reasons for observation in reason.evidence}
    if state.week is None and not state.antenatal_closed:
        reasons.append(_reason("insufficient_data", "dating_missing", "Для оценки правил по сроку нужны данные датировки.",
                               ref="dating", missing=["dating"]))
    elif kb is not None and state.week is not None and not kb.timeline["weeks"][0] <= state.week.ga_days // 7 <= kb.timeline["weeks"][1]:
        reasons.append(_reason("insufficient_data", "dating_outside_timeline",
                               "Расчётный срок выходит за пределы календаря ядра.", ref="dating",
                               evidence=[state.dating.obs_id] if state.dating.obs_id is not None else []))
    elif not state.symptoms and not any(usable(fact.value) for fact in state.latest.values()):
        reasons.append(_reason("insufficient_data", "clinical_data_missing",
                               "После датировки ядро ожидает наблюдения для оценки."))
    if unresolved_alerts is None or (kb is not None and not kb.alerts):
        reasons.append(_reason("insufficient_data", "safety_coverage_unavailable",
                               "Сведения о полноте проверки правил безопасности недоступны."))
    else:
        reasons.extend(_reason("insufficient_data", "alert_data_missing", "Для проверки правила безопасности нужны данные.",
                               ref=gap.rule_id, ref_version=str(gap.version), status=gap.phase,
                               evidence=gap.evidence, missing=gap.missing) for gap in unresolved_alerts if gap.evidence)
    reasons.extend(_reason("insufficient_data", "data_conflict", conflict.text,
                           ref=conflict.rule_id, because=conflict.names) for conflict in state.conflicts)
    if state.meta.timeline_retry_at:
        reasons.append(_reason("insufficient_data", "timeline_unavailable", "Расчёт календаря временно недоступен."))
    if calendar := state.timeline_v1_1:
        reasons.extend(_reason("review", "calendar_followup", CALENDAR_REVIEW[action], ref=action)
                       for action in calendar.required_action_ids if action in CALENDAR_REVIEW)
        reasons.extend(_reason("review", "calendar_followup",
                               "Результат на стрептококк группы B требует обсуждения плана родов.",
                               ref="review_gbs_for_delivery", source_refs=[ref.model_dump() for ref in position.source_refs])
                       for position in calendar.positions if "review_gbs_for_delivery" in position.required_action_ids)
    reasons.extend(_reason("review", "symptom_review", "По зарегистрированному симптому нужны уточнения.",
                           ref=symptom.code, status=symptom.assessment, evidence=[symptom.obs_id])
                   for symptom in state.symptoms if symptom.obs_id not in covered_symptoms
                   and symptom.assessment in ("discuss_with_doctor", "no_guide"))
    return reasons


def _calendar_notes(state: PregnancyState, kb: KB | None) -> list[ZoneDetail]:
    if not state.timeline_v1_1 or kb is None:
        return []
    visible = displayed_positions(state, kb, clinician=True)
    return [ZoneDetail(code="timeline_missed_window" if row["status"] == "missed_window" else "timeline_review",
                       ref=row["id"], status=row["status"], text=row["title"], missing=row["missing_facts"])
            for row in visible if row["status"] in ("overdue", "missed_window", "needs_info")
            and row["clinician_actions"]][:20]


def recorded_zone(state: PregnancyState, safety: dict, *, kb: KB | None = None,
                  unresolved_alerts: list[UnresolvedAlert] | None = None) -> ZoneAssessment:
    """Собрать оценку из результатов одного снимка и отметить условия, для которых не хватило входов."""
    reasons = _recorded_reasons(state, safety, kb, unresolved_alerts)
    notes = _calendar_notes(state, kb)
    if state.safety_coverage == "baseline_only":
        notes.append(ZoneDetail(code="baseline_safety_coverage",
                                text="Проверены базовые признаки по зарегистрированным данным. Покрытие ограничено."))
    if unresolved_alerts and any(not gap.evidence and gap.rule_id == "rf.bp_severe" for gap in unresolved_alerts):
        notes.append(ZoneDetail(code="optional_observation_gap", text="Свежих измерений давления может не хватать.",
                                ref="rf.bp_severe", missing=["bp: за 24 ч."]))
    for risk in state.visible_risks():
        if risk.urgent:
            continue
        detail = {"ref": risk.component_id, "ref_version": risk.version, "status": risk.status, "missing": risk.missing}
        if risk.status == "INSUFFICIENT_DATA":
            if risk.component_id == "calc.anaemia_who" and risk.category_floor:
                reasons.append(_reason("review", "calculator_followup",
                                       "Гемоглобин ниже триместрового порога. Врачу нужно уточнить степень снижения.",
                                       **detail, because=risk.reasons,
                                       source_refs=[{"source": source} for source in risk.details["source_ids"]]))
            else:
                notes.append(ZoneDetail(code="assessment_gap", text=f"Недостаточно данных для расчёта: {risk.title}.", **detail))
        elif risk.status in CALCULATOR_ISSUES:
            reasons.append(_reason("insufficient_data", "assessment_gap",
                                   f"{CALCULATOR_ISSUES[risk.status]}: {risk.title}.", **detail))
        elif risk.status == "OK" and risk.component_id in CALCULATOR_FOLLOWUP:
            categories, text = CALCULATOR_FOLLOWUP[risk.component_id]
            if risk.category in categories:
                sources = [{"source": source} for source in (risk.details or {}).get("source_ids", [])]
                reasons.append(_reason("review", "calculator_followup", text, ref=risk.component_id,
                                       ref_version=risk.version, status=risk.category, because=risk.reasons,
                                       source_refs=sources))
    review = "unknown"
    if kb is not None:
        review = "includes_draft" if any(item.get("status") == "draft" for item in kb.items.values()) else "reviewed"
    snapshot = ZoneSnapshot(facts_seq=state.meta.facts_seq, kb_version=state.meta.kb_version,
                            engine_version=state.meta.engine_version, kb_review=review)
    return _assessment(reasons, "recorded_facts_only", as_of_date=state.meta.as_of_date, snapshot=snapshot, notes=notes)


def _read_zone(raw: object) -> ZoneAssessment | None:
    if isinstance(raw, dict) and raw.get("version") == "zone-v2":
        try:
            return ZoneAssessment.model_validate(raw)
        except ValidationError:
            return None
    return None


def assess_zone(ctx: dict, signals: ReasoningSignals | None = None, *, has_message: bool = False) -> ZoneAssessment:
    """Использовать текущий машинный safety и добавить оценку одной реплики."""
    safety = ctx.get("safety")
    reasons = _safety_reasons(safety) if isinstance(safety, dict) else []
    recorded = _read_zone(ctx.get("zone"))
    meta = ctx.get("meta")
    facts_seq = meta.get("facts_seq") if isinstance(meta, dict) else None
    if (recorded is not None and recorded.snapshot is not None
            and facts_seq in (None, recorded.snapshot.facts_seq)
            and isinstance(safety, dict) and not recorded.has_message
            and reasons == [reason for reason in recorded.reasons if reason.code in SAFETY_REASON_CODES]):
        clinical_scope, as_of_date, snapshot = recorded.clinical_scope, recorded.as_of_date, recorded.snapshot
        notes = recorded.notes
        reasons.extend(reason for reason in recorded.reasons if reason.priority != "none"
                       and reason.code not in SAFETY_REASON_CODES | MESSAGE_CODES)
    else:
        clinical_scope = "safety_only" if isinstance(safety, dict) else "unavailable"
        as_of_date, snapshot, notes = None, None, []
        reasons.append(_reason("insufficient_data", "clinical_context_incomplete",
                               "Для оценки полноты данных нужен согласованный снимок состояния."))

    route = message_safety_route(signals)
    has_message = has_message or signals is not None
    if signals is not None and route == "urgent":
        reasons.append(_reason("urgent", "message_urgent", URGENT_MESSAGE_TEXT,
                               ref=signals.source_ref, ref_version=signals.model_version))
    elif signals is not None and route == "recommend_professional":
        reasons.append(_reason("contact_professional", "message_professional", PROFESSIONAL_MESSAGE_TEXT,
                               ref=signals.source_ref, ref_version=signals.model_version))
    elif route == "not_assessed" and has_message:
        reasons.append(_reason("insufficient_data", "message_not_assessed", "Безопасность текущего сообщения не оценена.",
                               ref=signals.source_ref if signals else None,
                               ref_version=signals.model_version if signals else None))
    return _assessment(reasons, clinical_scope, as_of_date=as_of_date, snapshot=snapshot,
                       notes=notes, has_message=has_message, message_safety=route)
