"""Зона внимания поверх клинических правил, снимка и анализа текущей реплики."""

from __future__ import annotations

from typing import Literal

from pydantic import Field, ValidationError

from .calendar_view import displayed_positions
from .conditions import usable
from .kb import KB
from .model import Model, PregnancyState
from .risk import HISTORY_REVIEW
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
    "calc.anaemia_who": ({"mild", "moderate"}, "Гемоглобин ниже порога для триместра на дату анализа. Обсудите результат с врачом."),
    "calc.ogtt_who": ({"gdm_criteria", "diabetes_in_pregnancy_criteria"}, "В ПГТТ глюкоза достигла порога. Обсудите результат с врачом в ближайшее время."),
    "calc.preeclampsia_history": ({"screening_criteria_met"}, "Есть факторы риска преэклампсии. Обсудите с врачом профилактику и план контроля давления."),
    "calc.epds": ({"further_assessment"}, "По ответам EPDS стоит обсудить ваше эмоциональное состояние со специалистом в ближайшее время."),
}
CALCULATOR_ISSUES = {
    "MANUAL_REVIEW": "Входные данные требуют проверки",
    "MODEL_UNAVAILABLE": "Оценка недоступна",
    "MODEL_ERROR": "Оценка недоступна",
    "COMPONENT_ERROR": "Оценка недоступна",
}
CALENDAR_REVIEW = {
    "review_birth_plan_41w": "Расчётный срок достиг 41 недели. Если беременность продолжается, сегодня уточните срок и план родов с врачом или роддомом.",
    "review_rh_sensitizing_event": "После события, значимого при отрицательном резус-факторе, свяжитесь с врачом сейчас для уточнения тактики.",
    "review_rhd_at_late_booking": "При поздней постановке на учёт нужно сверить результаты обследования на резус-антитела.",
    "review_conflicting_rhd": "Данные о резус-факторе расходятся. Необходимо проверить результаты с врачом.",
    "review_detected_rh_antibodies": "Обнаружены резус-антитела. Свяжитесь с акушером-гинекологом, чтобы уточнить вид антител и план наблюдения.",
    "review_elevated_fasting_glucose": "Лабораторная глюкоза натощак достигла порога. Результат требует оценки врача.",
    "review_conflicting_result_identity": "Получены противоречивые версии лабораторного результата.",
    "review_specialist_profile": "Для этой беременности календарь наблюдения определяет специалист.",
    "review_late_booking_glucose": "В записях позднего первого приёма нет подтверждённой глюкозы венозной плазмы натощак. Уточните у врача результат и дальнейший план обследования.",
    "review_glucose_method": "Для оценки глюкозы не хватает подтверждения методики. Сверьте с врачом оригинал лабораторного заключения.",
    "review_low_glucose": "В пробе зарегистрирована низкая глюкоза. Свяжитесь с врачом для уточнения результата и вашего самочувствия.",
    "review_abnormal_screen": "В лабораторном отчёте есть результат, требующий уточнения. Свяжитесь с врачом, чтобы проверить заключение и дальнейшие действия.",
    "review_maternal_hb": "После завершения беременности получен новый результат гемоглобина. Обсудите его с врачом с учётом самочувствия и кровопотери.",
    "review_proteinuria": "В анализе мочи отмечен белок. Обсудите с врачом результат и контроль давления.",
    "review_urine_culture": "Получен положительный посев мочи. Обсудите с врачом заключение лаборатории и дальнейшие действия.",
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


def followup_text(rule_id):
    if rule_id == "rf.lab_critical":
        return "Уточните, получил ли врач отмеченный лабораторией критический результат. Если нет, обратитесь за помощью сейчас."
    if rule_id in ("rf.bp_severe", "rf.bp_neurological_emergency", "rf.bp_epigastric_emergency"):
        return "Ранее зарегистрирован опасный сигнал по давлению. Если медицинской оценки ещё не было, обратитесь за помощью сейчас."
    if rule_id == "rf.bp_high_after_20w":
        return "Уточните с врачом, как контролировать давление после повышения."
    if rule_id == "calc.epds":
        return "Важно уточнить, удалось ли получить помощь после ответа на вопрос о безопасности. Если помощь ещё нужна, свяжитесь со специалистом сейчас."
    if rule_id == "calc.anaemia_who":
        return "В истории есть очень низкий гемоглобин. Если врач ещё не оценил результат, свяжитесь с ним сегодня."
    return "Уточните с врачом исход прежнего сигнала и дальнейшие действия."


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
        _reason("review", "safety_followup", followup_text(row["rule_id"]),
                ref=row["rule_id"], status="needs_followup", evidence=row.get("evidence", []))
        for row in sorted(safety.get("followups", []), key=lambda r: ALERT_PRIORITY.get(r.get("level"), 3))
    ]


def _recorded_reasons(state: PregnancyState, safety: dict, kb: KB | None,
                      unresolved_alerts: list[UnresolvedAlert] | None) -> list[ZoneReason]:
    reasons = _safety_reasons(safety)
    covered_symptoms = {observation for reason in reasons for observation in reason.evidence}
    calendar = state.timeline_v1_1
    calendar_data = calendar and (any(p.evidence_ids for p in calendar.positions)
                                  or any(a in CALENDAR_REVIEW for a in calendar.required_action_ids))
    if state.antenatal_closed:
        if calendar and calendar.phase == "delivery" and not state.has_postnatal_observations:
            reasons.append(_reason("insufficient_data", "postnatal_data_missing",
                                   "После родов пока нет записей о вашем самочувствии. Оценить его по дородовым данным нельзя."))
    elif state.week is None:
        reasons.append(_reason("insufficient_data", "dating_missing", "Для оценки правил по сроку нужны данные датировки.",
                               ref="dating", missing=["dating"]))
    elif kb is not None and state.week is not None and not kb.timeline["weeks"][0] <= state.week.ga_days // 7 <= kb.timeline["weeks"][1]:
        reasons.append(_reason("insufficient_data", "dating_outside_timeline",
                               "Расчётный срок выходит за пределы календаря ядра.", ref="dating",
                               evidence=[state.dating.obs_id] if state.dating.obs_id is not None else []))
    elif (not calendar_data and not state.symptoms and not state.last_partial_bp and not state.fasting_glucose
          and not any(usable(fact.value) for fact in state.latest.values())):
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
    # Keep baseline routing independent of the disabled draft calculators.
    for code, new_id in state.lab_discrepancies.items():
        name = "гемоглобина" if code == "lab.hb" else "ПГТТ"
        reasons.append(_reason("review", "unassessed_result",
                               f"Новая запись отличается от подтверждённого результата {name}. Сверьте её с врачом.",
                               ref=code, status="discrepancy", evidence=[state.latest[code].obs_id, new_id]))
    for concept, component, name in (("lab.ogtt", "calc.ogtt_who", "ПГТТ"),
                                     ("lab.hb", "calc.anaemia_who", "анализа на гемоглобин"),
                                     ("form.calculate_epds", "calc.epds", "опросника EPDS")):
        fact = state.latest.get(concept)
        if not fact or (state.antenatal_closed and concept != "form.calculate_epds"):
            continue
        card = state.risk(component)
        if any(reason.ref == component or (reason.ref == "rf.lab_critical" and fact.obs_id in reason.evidence)
               for reason in reasons):
            continue
        route = state.lab_review.get(concept)
        if card is None and route == "no_trigger":
            continue
        if card and (card.status == "OK" and (route in (None, "no_trigger")
                     or card.category in CALCULATOR_FOLLOWUP[component][0])
                     or card.category_floor or card.status == "MANUAL_REVIEW"):
            continue
        text = f"Для оценки результата {name} нужны уточнения у специалиста."
        if (concept, route) in (("lab.hb", "low"), ("lab.ogtt", "high")):
            text = CALCULATOR_FOLLOWUP[component][1]
        elif concept == "lab.ogtt":
            if calendar and "review_glucose_method" in calendar.required_action_ids and route == "verify":
                continue
            text = {"prior": "В одной из предыдущих проб ПГТТ есть отклонение. Обсудите с врачом оба результата.",
                    "low": CALENDAR_REVIEW["review_low_glucose"]}.get(
                        route, "Нужно уточнить срок, методику и полноту ПГТТ. Покажите результаты врачу.")
        elif concept == "lab.hb":
            text = ("Гемоглобин выше диапазона автоматической проверки. Сверьте результат и его динамику с врачом."
                    if route == "scope" else
                    "Сверьте с врачом результат гемоглобина, срок на дату анализа и лабораторную поправку на высоту.")
        elif concept == "form.calculate_epds":
            text = "Обсудите со специалистом ваше эмоциональное состояние и ответы на вопросы EPDS."
        reasons.append(_reason("review", "unassessed_result", text, ref=concept,
                               evidence=[fact.obs_id], status=route))
    pe = state.risk("calc.preeclampsia_history")
    if not state.antenatal_closed and (pe is None or pe.status != "OK"):
        disputed = {name for conflict in state.conflicts for name in conflict.names}
        evidence = [state.latest[c].obs_id for c in HISTORY_REVIEW if c not in disputed and state.value(c) is True]
        factors = (pe.details or {}).get("independent_factors", []) if pe else []
        if evidence or factors:
            reasons.append(_reason("review", "history_review",
                                   CALCULATOR_FOLLOWUP["calc.preeclampsia_history"][1],
                                   ref="anamnesis", evidence=evidence, because=factors,
                                   source_refs=[{"source": "nice_ng133"}]))
    if calendar:
        for action in calendar.required_action_ids:
            if action not in CALENDAR_REVIEW:
                continue
            text = CALENDAR_REVIEW[action]
            evidence = []
            if action == "review_elevated_fasting_glucose" and state.fasting_glucose:
                sample = state.fasting_glucose
                evidence = [sample.obs_id]
                if "known_glucose_disorder" in calendar.required_action_ids:
                    text = "Врач отметил нарушение углеводного обмена. Сверьте с ним индивидуальный план контроля глюкозы."
                elif sample.value >= 7:
                    reading = str(sample.value).replace(".", ",")
                    if state.week and sample.ga_days is not None and sample.ga_days < state.week.ga_days:
                        text = (f"В пробе на сроке {sample.ga} глюкоза венозной плазмы натощак была {reading} ммоль/л. "
                                "Если врач ещё не оценил результат, свяжитесь с ним сегодня. "
                                "Если оценка уже была, сверьте план и внесите заключение.")
                    else:
                        text = (f"Глюкоза венозной плазмы натощак {reading} ммоль/л. "
                                "Свяжитесь с врачом сегодня для уточнения результата и подтверждающего обследования.")
            reasons.append(_reason("review", "calendar_followup", text, ref=action, evidence=evidence))
        reasons.extend(_reason("review", "calendar_followup",
                               "Обнаружен стрептококк группы B. Покажите результат акушеру и сообщите о нём при поступлении в роддом.",
                               ref="review_gbs_for_delivery", source_refs=[ref.model_dump() for ref in position.source_refs])
                       for position in calendar.positions if not state.antenatal_closed
                       and "review_gbs_for_delivery" in position.required_action_ids)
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
    if kb and not kb.allow_draft:
        for concept, status in state.lab_review.items():
            if status == "no_trigger":
                notes.append(ZoneDetail(code="limited_lab_review", ref=concept, status=status,
                                        text="Проверены только условия дополнительного обращения. Полная интерпретация недоступна.",
                                        evidence=[state.latest[concept].obs_id]))
    if state.safety_coverage == "baseline_only":
        notes.append(ZoneDetail(code="baseline_safety_coverage",
                                text="Проверены базовые признаки по зарегистрированным данным. Покрытие ограничено."))
    if unresolved_alerts and any(not gap.evidence and gap.rule_id == "rf.bp_severe" for gap in unresolved_alerts):
        notes.append(ZoneDetail(code="optional_observation_gap", text="Свежих измерений давления может не хватать.",
                                ref="rf.bp_severe", missing=["bp: за 24 ч."]))
    for risk in state.visible_risks():
        if risk.urgent or any(r.ref == risk.component_id and r.code in SAFETY_REASON_CODES for r in reasons):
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
            if risk.component_id == "calc.ogtt_who" and risk.status == "MANUAL_REVIEW":
                reasons.append(_reason("review", "calculator_followup",
                                       "Результаты ПГТТ нужно сверить с врачом с учётом срока и других проб.",
                                       **detail, because=risk.reasons))
            else:
                reasons.append(_reason("insufficient_data", "assessment_gap",
                                       f"{risk.title}. {CALCULATOR_ISSUES[risk.status]}.", **detail))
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
