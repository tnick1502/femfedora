"""Виды состояния: для пациентки, для врача, контекст консилиума.

Контекст — Markdown из 8 секций в фиксированном порядке (от стабильных к изменчивым), у каждой хеш:
так у провайдера LLM срабатывает кэш префикса, а консилиум видит, что изменилось с прошлого раза.
"""

from __future__ import annotations

import hashlib
import json
from datetime import date, datetime

from .calendar_view import displayed_positions, public_tasks, safety_summary
from .consultation import brief, next_antibody_check
from .ga import fmt_ga
from .model import PregnancyState
from .rules import UnresolvedAlert
from .timeline_spec import trimester_at
from .week_plan import week_events, week_plan
from .panel_review import clinical_record
from .zone import followup_text, recorded_zone

SECTION_ORDER = ["profile", "pregnancy", "knowledge", "timeline", "risks", "measurements", "symptoms", "todo"]
PROFILE_PREFIXES = ("person.", "anamnesis.", "pregnancy.")
TRI = {True: "да", False: "нет", "unknown": "неизвестно"}
DERIVED_LABELS = {"derived.age_at_edd": "Возраст на ПДР (полных лет)", "derived.bmi_pre": "ИМТ до беременности",
                  "derived.age_at_assessment": "Возраст на дату оценки", "derived.bmi_at_booking": "ИМТ при первом визите"}
STATUS_RU = {"present": "есть", "missing": "нет", "overdue": "просрочено", "planned": "запланировано",
             "missed_window": "окно пропущено, обсудить тактику с врачом", "needs_info": "нужны данные", "not_applicable": "не требуется", "declined": "отказ", "deferred": "перенесено"}
HIDDEN = {"consilium": {"SHADOW"}, "clinician": {"SHADOW"}}


def _h(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()[:12]


def _val(v) -> str:
    if isinstance(v, dict):
        if {"sys", "dia"} <= v.keys():
            return f"{v['sys']}/{v['dia']}"
        if "g0" in v:
            return ", ".join(f"{key} {v[key]}" for key in ("g0", "g60", "g120") if v.get(key) is not None)
        return ", ".join(f"{k} {x}" for k, x in sorted(v.items()))
    return TRI.get(v, v) if isinstance(v, (bool, str)) else str(v)


def _ev(ids) -> str:
    return f" [o:{','.join(map(str, ids))}]" if ids else ""


def _profile(s: PregnancyState, kb) -> str:
    lines = ["## Пациентка"]
    lines += [f"- {label}: {round(s.derived[n], 1) if n.startswith('derived.bmi') else s.derived[n]}"
              for n, label in DERIVED_LABELS.items() if n in s.derived]
    lines += [f"- {kb.concepts[c]['label']}: {_val(s.latest[c].value)}"
              for c in sorted(s.latest) if c.startswith(PROFILE_PREFIXES) and c != "person.birth_date"]
    return "\n".join(lines)


def _pregnancy(s: PregnancyState, kb) -> str:
    lines = ["## Беременность", f"- дата расчёта {s.meta.as_of_date}"]
    if s.antenatal_closed:
        phase = s.timeline_v1_1.phase if s.timeline_v1_1 else "closed"
        lines.append(f"- антенатальный эпизод завершён ({phase}, {s.ended_on or 'дата неизвестна'})")
        if phase in ("delivery", "pregnancy_loss") and s.ended_on:
            days = (date.fromisoformat(s.meta.as_of_date) - date.fromisoformat(s.ended_on)).days
            outcome = "родов" if phase == "delivery" else "потери беременности"
            term = s.timeline_v1_1.ga_days
            if not s.dating.unresolved and term is not None and term >= 0:
                lines.append(f"- срок на дату {outcome} {fmt_ga(term)}")
            lines.append(f"- после {outcome} прошло дней — {days}")
        return "\n".join(lines)
    if not s.week:
        return "\n".join([*lines, "- срок требует уточнения"])
    if s.week.trimester is None:
        return "\n".join([*lines, "- срок вне области календаря"])
    d = s.dating
    lines += [f"- срок {s.week.label}: неделя {s.week.week}, {s.week.trimester} триместр",
              f"- ПДР {d.edd}, датировка по {d.method}, уверенность {d.confidence} [o:{d.obs_id}]"]
    if d.biometry_note:
        lines.append("- " + d.biometry_note)
    if s.value("pregnancy.plurality") not in (None, 1):
        lines.append("- многоплодная беременность: план требует проверки специалистом")
    label = "ПДР установлена врачом, прежнее расхождение" if d.method == "established" else "КОНФЛИКТ датировки"
    lines += [f"- {label}: {c['method']} даёт ПДР {c['edd']} ({c['diff_days']} дн.)" for c in d.conflicts]
    return "\n".join(lines)


def _knowledge(s: PregnancyState, kb) -> str:
    lines = ["## Справка базы знаний на эту неделю"]
    for ref in s.knowledge:
        item = kb.items[ref.item_id]
        text = (item.get("clinician_text") or item.get("patient_text", "")).strip()
        if ref.item_id in kb.checks or not text:
            continue
        lines.append(f"- [kb:{item['id']}@v{item['version']}] {item.get('title') or item.get('label') or item['id']} — {ref.why}. {text}")
    return "\n".join(lines)


def _timeline(s: PregnancyState, kb, *, clinician=False) -> str:
    lines = ["## Точные сроки календаря v1.1"]
    calendar = s.timeline_v1_1
    if not calendar:
        return "\n".join([*lines, "- календарь недоступен"])
    lines.append(f"- предварительный расчёт от {calendar.as_of.isoformat()}, область {calendar.scope}")
    if calendar.required_action_ids:
        lines.append("- вопросы для клинической оценки: " + ", ".join(calendar.required_action_ids))
    if not calendar.week or s.urgent():
        return "\n".join(lines)
    if not clinician:
        # A long list of unverified intake records must not hide this week's
        # windows, or make optional interventions look prescribed.
        completed = {}
        for row in displayed_positions(s, kb):
            code = row["check_id"]
            if row["status"] == "present" and row["category"] != "optional":
                completed[code] = row
        for code in ("ru.t1_combined.completed", "kr288.us_t2", "kr288.ogtt", "kr288.ctg",
                     "kr288.us_t3", "kr288.gbs", "kr288.anti_rh.1", "kr288.anti_rh.2", "kr288.anti_rh.3"):
            if row := completed.get(code):
                lines.append(f"- [calendar:{code}] {row['title']} — есть запись за окно {row['period']}.")
        lines.extend(f"- {line}" for line in week_plan(s, kb))
        return "\n".join(lines)
    entries = [e for e in displayed_positions(s, kb, clinician=True) if e["status"] != "needs_info"]
    entries.sort(key=lambda e: (not {"review_gbs_for_delivery", "review_t3_doppler"}.intersection(e["clinician_actions"]),
                                e["status"] == "present", e["when"] != "now", e["status"] == "planned",
                                e["end_day"] if e["when"] == "now" else abs(calendar.ga_days - e["start_day"])))
    for e in entries[:24]:
        status = STATUS_RU[e["status"]] + (", есть часть результатов" if e["fulfillment"] == "partial" else "")
        if e["reason"] == "before_first_visit":
            status = "нет записи за период до первого приёма"
        date_text = f"по {e['end_date']}" if e["deadline_is_clinical"] else f"визит {e['start_date']}"
        lines.append(f"- [calendar:{e['check_id']}] {e['title']} ({e['period']}, {date_text}): {status}" +
                     (f"; передать врачу: {', '.join(e['clinician_actions'])}" if e["clinician_actions"] else ""))
    return "\n".join(lines)


def _risks(s: PregnancyState, kb, hidden) -> str:
    lines = ["## Риски этой недели"]
    for r in s.risks:
        if r.mode in hidden or r.status == "NOT_APPLICABLE":
            continue
        current = any(a.rule_id == r.component_id for a in s.urgent())
        head = f"- {'СРОЧНО ' if r.urgent and current else ''}{r.title} [{r.component_id} v{r.version}, {r.attached}]: "
        if r.status == "OK":
            head += r.category + (f", значение {r.value}" if r.value is not None else "")
        else:
            missing = r.missing
            if r.component_id == "calc.anaemia_who" and "lab.hb" in s.latest:
                missing = ["подтверждения поправки на высоту" if key == "lab.hb" else key for key in missing]
            head += r.status + (f" (не хватает: {', '.join(missing)})" if missing else "")
            head += f", не ниже {r.category_floor}" if r.category_floor else ""
        lines.append(head + (f"; основания: {'; '.join(r.reasons)}" if r.reasons else ""))
    return "\n".join(lines)


def _measurements(s: PregnancyState, kb, *, panel=False) -> str:
    lines = ["## Измерения, анализы, самочувствие"]
    awaiting_bp = panel and any(p.rule_id == "rf.headache_after_20w" for p in s.pending_checks)
    previous = s.latest.get("bp")
    newer_part = (panel and s.last_partial_bp and previous
                  and datetime.fromisoformat(s.last_partial_bp.observed_at) > datetime.fromisoformat(previous.observed_at))
    if awaiting_bp:
        lines.append("- После начала головной боли в карте нет достаточного измерения давления.")
    elif newer_part:
        lines.append("- Последнее измерение давления неполное. Не соединяй его с предыдущей парой.")

    def relevant(fact):
        return not s.antenatal_closed or (s.ended_at is not None
                                        and datetime.fromisoformat(fact.observed_at) > s.ended_at)

    allowed = {"bp", "weight", "lab.hb", "lab.ogtt", "lab.rh_antibodies", "lab.gbs", "wellbeing.checkin"}
    for c, f in sorted(s.latest.items()):
        if c == "bp" and (awaiting_bp or newer_part):
            continue
        if c not in allowed or not relevant(f):
            continue
        details = [f.source, f.observed_at]
        if f.ga:
            details.append(f"срок {f.ga}")
        if f.reported_at:
            details.append(f"отчёт выдан {f.reported_at}")
        if f.corrected:
            details.append("исправленная запись")
        if c == "bp" and f.value.get("pulse") is not None:
            details.append(f"пульс {f.value['pulse']}/мин")
        lines.append(f"- {kb.concepts[c]['label']}: {_val(f.value)} {kb.concepts[c].get('unit', '')} "
                     f"({', '.join(details)}) [o:{f.obs_id}]")
    if (form := s.latest.get("form.calculate_epds")) and relevant(form):
        # The total belongs to the calculator. Only the safety signal may leave the questionnaire.
        scores = [form.value.get(f"item_scores_{index:02}") for index in range(1, 11)]
        complete = "полная" if all(type(v) is int for v in scores) else "неполная"
        signal = ("положительный" if scores[-1] > 0 else "отрицательный") if type(scores[-1]) is int else "без ответа"
        lines.append(f"- EPDS ({form.observed_at}), анкета {complete}, пункт 10 {signal} [o:{form.obs_id}]")
    if (bp := s.last_partial_bp) and relevant(bp):
        part = "систолическое" if "sys" in bp.value else "диастолическое"
        lines.append(f"- Отдельное {part} АД {next(iter(bp.value.values()))} мм рт. ст. "
                     f"({bp.source}, {bp.observed_at}) [o:{bp.obs_id}]")
    if sample := s.fasting_glucose:
        lines.append(f"- Максимальная глюкоза венозной плазмы натощак {sample.value:g} ммоль/л "
                     f"({sample.source}, {sample.observed_at}) [o:{sample.obs_id}]")
    for c, pts in s.series.items():
        if c == "bp" and (awaiting_bp or newer_part):
            continue
        if s.antenatal_closed:
            pts = [p for p in pts if p.get("observed_at") and s.ended_at
                   and datetime.fromisoformat(p["observed_at"]) > s.ended_at]
        if len(pts) > 1:
            label = f"показателя «{kb.concepts[c]['label']}»" if c.startswith("lab.") else c
            lines.append(f"- динамика {label}: " +
                         " → ".join(f"{_val(p['value'])} ({p.get('observed_at') or p['ga']})" for p in pts))
    return "\n".join(lines)


def _symptoms(s: PregnancyState, kb) -> str:
    lines = ["## Симптомы и сигналы"]
    lines += [f"- ТРЕВОГА {a.level} [{a.rule_id}]: {a.text}{_ev(a.evidence)}" for a in s.alerts]
    lines += [f"- незавершённый сигнал [{a.rule_id}] {followup_text(a.rule_id)}{_ev(a.evidence)}"
              for a in sorted(s.safety_followups, key=lambda a: (a.level != "emergency", a.rule_id, a.evidence))]
    lines += [f"- нужна проверка [{p.rule_id}]: {p.text}" for p in s.pending_checks]
    labels = {"temperature_c": "{} °C", "after_established": "привычные шевеления уже ощущались — {}",
              "episodes_last_24h": "эпизодов за 24 ч — {}", "cannot_keep_fluids": "невозможно удержать жидкость — {}",
              "kg_lost_in_last_10_days": "потеря веса за 10 дней — {} кг"}
    for x in s.symptoms:
        details = [f"тяжесть {x.severity}"] if x.severity is not None else []
        details.extend(labels[k].format(_val(v)) for k, v in x.measurements.items() if k in labels)
        details.append(f"запись {x.reported_at}")
        title = kb.concepts[f"symptom.{x.code}"]["label"]
        lines.append(f"- {title} ({', '.join(details)}): {x.assessment}" +
                     (f" — {x.note}" if x.note else "") + f" [o:{x.obs_id}]")
    lines += [f"- противоречие в данных [{c.rule_id}]: {c.text}" for c in s.conflicts]
    return "\n".join(lines)


def _todo(s: PregnancyState, kb) -> str:
    lines = ["## Что сделать"]
    if urgent := s.urgent():
        return "\n".join([*lines, *(f"- [0] {a.text} [{a.rule_id}]" for a in urgent)])
    for t in public_tasks(s, kb):
        extra = f" — внести: {', '.join(t.concepts)}" if t.concepts else ""
        lines.append(f"- [{t.priority}] {t.title}: {'; '.join(t.why)}{extra}")
    return "\n".join(lines)


def _priority_actions(s, zone):
    lines = []
    seen = set()
    # Keep the specific clinical action ahead of a generic calendar caveat
    # regardless of whether it came from history or a calculator.
    for r in sorted(zone.reasons, key=lambda reason: reason.ref == "review_specialist_profile"):
        if r.code not in {"calculator_followup", "calendar_followup", "unassessed_result", "history_review",
                          "safety_followup", "symptom_review", "assessment_gap", "postnatal_data_missing"}:
            continue
        if r.code == "safety_followup" and r.ref == "rf.bp_high_after_20w" and "rf.bp_severe" in seen:
            continue
        seen.add(r.ref)
        if r.text not in lines:
            lines.append(r.text)
    if s.conflicts:
        lines.append("В записях есть расхождения. Сверьте данные с врачом.")
    return lines


def _recent_results(s):
    """Only factual observations, with the term at sampling. Avoid repeating old lab data weekly."""
    for code, route in s.lab_review.items():
        sample = s.latest[code]
        if sample.ga_days is None or sample.ga_days < 0:
            continue
        age = s.week.ga_days - sample.ga_days
        if age >= 7 and route == "no_trigger":
            continue
        if code == "lab.hb" and sample.source in {"lab", "doctor"}:
            revision = "Лабораторная запись исправлена. " if sample.corrected else ""
            date_note = ""
            sample_trimester = trimester_at(sample.ga_days)
            if route == "no_trigger" and sample_trimester and sample_trimester != trimester_at(s.week.ga_days):
                date_note = f" Для оценки важен срок на дату забора. Это был {sample_trimester}-й триместр."
            yield f"{revision}Гемоглобин в пробе на сроке {sample.ga} — {sample.value:g} г/л.{date_note}"
        elif code == "lab.ogtt" and route in ("low", "high"):
            points = [f"{label} {str(sample.value[key]).replace('.', ',')}" for key, label in
                      (("g0", "натощак"), ("g60", "через час"), ("g120", "через два часа"))
                      if sample.value.get(key) is not None]
            yield f"ПГТТ на сроке {sample.ga} — {', '.join(points)} ммоль/л."


def _week_events(s, kb, actions):
    """Short, patient-safe overview for the protected endpoint, without a text model."""
    if s.urgent():
        return [("срочно", text) for text in dict.fromkeys(a.text for a in s.urgent())]
    calendar = s.timeline_v1_1
    lines = [("действие", t) for t in actions]
    if s.antenatal_closed:
        if calendar and calendar.phase == "delivery" and s.ended_on:
            days = (date.fromisoformat(s.meta.as_of_date) - date.fromisoformat(s.ended_on)).days
            unit = "день" if days % 10 == 1 and days % 100 != 11 else (
                "дня" if 2 <= days % 10 <= 4 and not 12 <= days % 100 <= 14 else "дней")
            lines.append(("этап", "Сегодня день родов." if days == 0 else f"После родов — {days} {unit}."))
            if not s.has_postnatal_observations:
                lines.append(("действие", "Уточните у врача план послеродового наблюдения. При сильном кровотечении, боли в груди или одышке вызовите скорую помощь."))
        elif calendar and calendar.phase == "pregnancy_loss":
            lines.append(("действие", "Мне жаль, что вам пришлось пережить потерю беременности. Уточните у врача сроки контрольного осмотра."))
        else:
            lines.append(("действие", "Антенатальное наблюдение завершено."))
    elif not calendar:
        lines.append(("действие", "Пока не удалось рассчитать календарь. Сверьте план наблюдения с врачом."))
    elif not calendar.week:
        lines.append(("действие", "Для расчёта календаря нужно уточнить срок беременности с врачом."))
    else:
        anchor = f" ПДР по данным врача {s.dating.edd}." if s.dating.method == "established" else (
            f" ПДР по дате переноса эмбриона {s.dating.edd}." if s.dating.method == "ivf" else "")
        lines.append(("этап", f"Расчётный срок {s.week.label}.{anchor} Календарь предварительный."))
        if s.dating.biometry_note:
            lines.append(("действие", s.dating.biometry_note + " Обсудите динамику роста с врачом."))
        lines.extend(("проба", t) for t in _recent_results(s))
        rh_sample = s.latest.get("lab.rh_antibodies")
        if (rh_sample and rh_sample.source in {"doctor", "lab"} and rh_sample.ga_days is not None
                and 0 <= s.week.ga_days - rh_sample.ga_days < 7 and (term := next_antibody_check(s))):
            lines.append(("антитела", f"В пробе на сроке {rh_sample.ga} антирезусные антитела не выявлены. "
                         f"Следующий плановый контроль — {term}."))
        if "resolve_episode_profile" in calendar.required_action_ids:
            lines.append(("контекст", "Для календаря нужно подтверждение плана наблюдения врачом."))
            unplanned = {p.item_id for p in calendar.positions if p.reason == "episode_profile_unknown"
                         and p.timing == "due" and p.fulfillment in ("not_done", "partial")}
            if "ru.t1_combined.completed" in unplanned:
                lines.append(("действие", "Обсудите с врачом сроки скрининга первого триместра, если его ещё не проводили."))
            if "kr288.ogtt" in unplanned and not s.value("lab.ogtt"):
                lines.append(("действие", "Сверьте с врачом план проверки углеводного обмена."))
        elif "record_first_clinical_visit" in calendar.required_action_ids:
            lines.append(("контекст", "В записях пока нет первого приёма по беременности."))
        if any("review_t3_doppler" in p.required_action_ids for p in calendar.positions):
            lines.append(("допплер", "Уточните у врача, есть ли в скрининге третьего триместра оценка кровотока между маткой и плацентой."))
        if "review_specialist_profile" in calendar.required_action_ids and s.value("pregnancy.plurality") == 2:
            lines.append(("действие", "При двойне уточните у специалиста тип плацентации и сроки ближайшего УЗИ."))
        lines.extend(week_events(s, kb))
    if s.safety_coverage != "available":
        lines.append(("контекст", "Оценка безопасности по записям ограничена."))
    return lines


def render_context(s: PregnancyState, kb, view: str = "consilium", *,
                   unresolved_alerts: list[UnresolvedAlert] | None = None) -> dict:
    safety = {**safety_summary(s), "alerts": [a.model_dump(exclude={"evidence_revisions"}) for a in s.alerts],
              "pending_checks": [p.model_dump() for p in s.pending_checks],
              "followups": [a.model_dump(exclude={"evidence_revisions"}) for a in s.safety_followups]}
    zone = recorded_zone(s, safety, kb=kb, unresolved_alerts=unresolved_alerts)
    actions = _priority_actions(s, zone)
    hidden = HIDDEN[view]
    sections = {"profile": _profile(s, kb), "pregnancy": _pregnancy(s, kb), "knowledge": _knowledge(s, kb),
                "timeline": _timeline(s, kb, clinician=view == "clinician"), "risks": _risks(s, kb, hidden),
                "measurements": _measurements(s, kb),
                "symptoms": _symptoms(s, kb), "todo": _todo(s, kb)}
    if not s.urgent():
        for r in zone.reasons:
            if r.text in actions:
                sections["todo"] += f"\n- [{r.ref or r.code}] {r.text}{_ev(r.evidence)}"
    text = "\n\n".join(sections[k] for k in SECTION_ORDER)
    events = _week_events(s, kb, actions)
    summary = "\n".join(text for _, text in events)
    public = {**sections, "measurements": _measurements(s, kb, panel=True)}
    if view == "clinician":
        public["timeline"] = _timeline(s, kb, clinician=False)
    panel = brief(s, kb, public, zone, summary)
    panel["round"] = clinical_record(s, kb, zone, events)
    return {"view": view, "pregnancy_id": s.meta.pregnancy_id, "context_md": text, "week_summary": summary,
            "consultation": panel,
            "section_hashes": {k: _h(v) for k, v in sections.items()},
            "context_hash": _h(text + json.dumps([panel, safety], ensure_ascii=False, sort_keys=True)), "safety": safety,
            "priority_actions": actions, "zone": zone.model_dump()}


def patient_view(s: PregnancyState, kb, *, zone=None) -> dict:
    """Expose the exact calendar and explicit safety coverage to the patient application."""
    rows = displayed_positions(s, kb)
    calendar = s.timeline_v1_1
    texts = [] if s.urgent() else [kb.weeks[r.item_id]["patient_text"] for r in s.knowledge if r.item_id in kb.weeks
                                   and (r.item_id != "week.24-27" or any(e["check_id"] == "kr288.ogtt"
                                        and e["status"] == "missing" for e in rows))]
    current = [e for e in rows if e["when"] == "now" or e["status"] == "missed_window"]
    current.sort(key=lambda e: (e["when"] != "now", e["status"] != "missing", e["category"] == "optional",
                                e["end_day"] if e["when"] == "now" else -e["end_day"]))
    return {"week": s.week.model_dump() if s.week and not s.antenatal_closed else None, "week_texts": texts,
            "calendar": {"preview": True, "scope": calendar.scope if calendar else "unavailable",
                         "version": calendar.package_version if calendar else None,
                         "as_of_date": s.meta.as_of_date, "positions": current,
                         "overdue": [e for e in reversed(rows) if e["status"] == "overdue"],
                         "completed": [e for e in rows if e["status"] == "present" and e["when"] == "past"]},
            "todo": [{"id": t.id, "title": t.title, "priority": t.priority, "text": t.text, "concepts": t.concepts}
                     for t in public_tasks(s, kb) if not s.urgent() or t.kind == "urgent"],
            "have": [e for e in rows if e["status"] == "present" and e["when"] == "now"],
            "upcoming": [e for e in rows if calendar.ga_days is not None and e["status"] == "planned"
                         and 0 <= e["start_day"] - calendar.ga_days <= 14],
            "alerts": [{"level": a.level, "text": a.text, "incident_id": a.incident_id} for a in s.alerts],
            "safety": safety_summary(s), "zone": zone,
            "safety_followups": [{"incident_id": a.incident_id, "text": followup_text(a.rule_id)}
                                  for a in s.safety_followups],
            "symptoms": [{"code": x.code, "assessment": x.assessment, "note": x.note} for x in s.symptoms]}
