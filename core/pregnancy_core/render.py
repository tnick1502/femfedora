"""Виды состояния: для пациентки, для врача, контекст консилиума.

Контекст — Markdown из 8 секций в фиксированном порядке (от стабильных к изменчивым), у каждой хеш:
так у провайдера LLM срабатывает кэш префикса, а консилиум видит, что изменилось с прошлого раза.
"""

from __future__ import annotations

import hashlib
import json

from .calendar_view import displayed_positions, public_tasks, safety_summary
from .model import PregnancyState
from .rules import UnresolvedAlert
from .zone import recorded_zone

SECTION_ORDER = ["profile", "pregnancy", "knowledge", "timeline", "risks", "measurements", "symptoms", "todo"]
PROFILE_PREFIXES = ("person.", "anamnesis.", "pregnancy.")
TRI = {True: "да", False: "нет", "unknown": "неизвестно"}
DERIVED_LABELS = {"derived.age_at_edd": "Возраст на ПДР (полных лет)", "derived.bmi_pre": "ИМТ до беременности"}
STATUS_RU = {"present": "есть", "missing": "нет", "overdue": "просрочено", "planned": "запланировано",
             "missed_window": "окно пропущено, обсудить тактику с врачом", "needs_info": "нужны данные", "not_applicable": "не требуется", "declined": "отказ", "deferred": "перенесено"}
HIDDEN = {"consilium": {"SHADOW"}, "clinician": {"SHADOW"}}


def _h(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()[:12]


def _val(v) -> str:
    if isinstance(v, dict):
        if {"sys", "dia"} <= v.keys():
            return f"{v['sys']}/{v['dia']}"
        return ", ".join(f"{k} {x}" for k, x in sorted(v.items()))
    return TRI.get(v, v) if isinstance(v, (bool, str)) else str(v)


def _ev(ids) -> str:
    return f" [o:{','.join(map(str, ids))}]" if ids else ""


def _profile(s: PregnancyState, kb) -> str:
    lines = ["## Пациентка"]
    lines += [f"- {label}: {round(s.derived[n], 1) if n == 'derived.bmi_pre' else s.derived[n]}" for n, label in DERIVED_LABELS.items() if n in s.derived]
    lines += [f"- {kb.concepts[c]['label']}: {_val(s.latest[c].value)}"
              for c in sorted(s.latest) if c.startswith(PROFILE_PREFIXES) and c != "person.birth_date"]
    return "\n".join(lines)


def _pregnancy(s: PregnancyState, kb) -> str:
    lines = ["## Беременность", f"- дата расчёта {s.meta.as_of_date}"]
    if s.antenatal_closed:
        return "\n".join([*lines, "- антенатальный эпизод завершён"])
    if not s.week:
        return "\n".join([*lines, "- срок требует уточнения"])
    if s.week.trimester is None:
        return "\n".join([*lines, "- срок вне области календаря"])
    d = s.dating
    lines += [f"- срок {s.week.label}: неделя {s.week.week}, {s.week.trimester} триместр",
              f"- ПДР {d.edd}, датировка по {d.method}, уверенность {d.confidence} [o:{d.obs_id}]"]
    if s.value("pregnancy.plurality") not in (None, 1):
        lines.append("- многоплодная беременность: план требует проверки специалистом")
    lines += [f"- КОНФЛИКТ датировки: {c['method']} даёт ПДР {c['edd']} ({c['diff_days']} дн.)" for c in d.conflicts]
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


def _timeline(s: PregnancyState, kb) -> str:
    lines = ["## Точные сроки календаря v1.1"]
    calendar = s.timeline_v1_1
    if not calendar:
        return "\n".join([*lines, "- календарь недоступен"])
    lines.append(f"- предварительный расчёт от {calendar.as_of.isoformat()}, область {calendar.scope}")
    if calendar.required_action_ids:
        lines.append("- вопросы для клинической оценки: " + ", ".join(calendar.required_action_ids))
    if not calendar.week:
        return "\n".join(lines)
    entries = [e for e in displayed_positions(s, kb, clinician=True) if e["status"] != "needs_info"]
    entries.sort(key=lambda e: (e["when"] != "now", e["status"] == "planned", abs(calendar.ga_days - e["start_day"])))
    for e in entries[:24]:
        lines.append(f"- [calendar:{e['check_id']}] {e['title']} ({e['period']}): {STATUS_RU[e['status']]}" +
                     (f"; передать врачу: {', '.join(e['clinician_actions'])}" if e["clinician_actions"] else ""))
    return "\n".join(lines)


def _risks(s: PregnancyState, kb, hidden) -> str:
    lines = ["## Риски этой недели"]
    for r in s.risks:
        if r.mode in hidden or r.status == "NOT_APPLICABLE":
            continue
        head = f"- {'СРОЧНО ' if r.urgent else ''}{r.title} [{r.component_id} v{r.version}, {r.attached}]: "
        if r.status == "OK":
            head += r.category + (f", значение {r.value}" if r.value is not None else "")
        else:
            head += r.status + (f" (не хватает: {', '.join(r.missing)})" if r.missing else "")
            head += f", не ниже {r.category_floor}" if r.category_floor else ""
        lines.append(head + (f"; основания: {'; '.join(r.reasons)}" if r.reasons else ""))
    return "\n".join(lines)


def _measurements(s: PregnancyState, kb) -> str:
    lines = ["## Измерения, анализы, самочувствие"]
    allowed = {"bp", "weight", "lab.hb", "lab.ogtt", "lab.rh_antibodies", "lab.gbs", "wellbeing.checkin"}
    lines += [f"- {kb.concepts[c]['label']}: {_val(f.value)}; измерено {f.observed_at}; срок {f.ga} [o:{f.obs_id}]"
              for c, f in sorted(s.latest.items()) if c in allowed]
    for c, pts in s.series.items():
        if len(pts) > 1:
            lines.append(f"- динамика {c}: " +
                         " → ".join(f"{_val(p['value'])} ({p.get('observed_at') or p['ga']})" for p in pts))
    return "\n".join(lines)


def _symptoms(s: PregnancyState, kb) -> str:
    lines = ["## Симптомы и сигналы"]
    lines += [f"- ТРЕВОГА {a.level} [{a.rule_id}]: {a.text}{_ev(a.evidence)}" for a in s.alerts]
    lines += [f"- незавершённый сигнал [{a.rule_id}]: требуется уточнить исход" for a in s.safety_followups]
    lines += [f"- нужна проверка [{p.rule_id}]: {p.text}" for p in s.pending_checks]
    lines += [f"- {x.code} (тяжесть {x.severity}, запись {x.reported_at}): {x.assessment}" + (f" — {x.note}" if x.note else "") + f" [o:{x.obs_id}]"
              for x in s.symptoms]
    lines += [f"- противоречие в данных [{c.rule_id}]: {c.text}" for c in s.conflicts]
    return "\n".join(lines)


def _todo(s: PregnancyState, kb) -> str:
    lines = ["## Что сделать"]
    for t in public_tasks(s, kb):
        extra = f" — внести: {', '.join(t.concepts)}" if t.concepts else ""
        lines.append(f"- [{t.priority}] {t.title}: {'; '.join(t.why)}{extra}")
    return "\n".join(lines)


def render_context(s: PregnancyState, kb, view: str = "consilium", *,
                   unresolved_alerts: list[UnresolvedAlert] | None = None) -> dict:
    hidden = HIDDEN[view]
    sections = {"profile": _profile(s, kb), "pregnancy": _pregnancy(s, kb), "knowledge": _knowledge(s, kb),
                "timeline": _timeline(s, kb), "risks": _risks(s, kb, hidden), "measurements": _measurements(s, kb),
                "symptoms": _symptoms(s, kb), "todo": _todo(s, kb)}
    text = "\n\n".join(sections[k] for k in SECTION_ORDER)
    safety = {**safety_summary(s), "alerts": [a.model_dump(exclude={"evidence_revisions"}) for a in s.alerts],
              "pending_checks": [p.model_dump() for p in s.pending_checks],
              "followups": [a.model_dump(exclude={"evidence_revisions"}) for a in s.safety_followups]}
    return {"view": view, "pregnancy_id": s.meta.pregnancy_id, "context_md": text,
            "section_hashes": {k: _h(v) for k, v in sections.items()},
            "context_hash": _h(text + json.dumps(safety, ensure_ascii=False, sort_keys=True)), "safety": safety,
            "zone": recorded_zone(s, safety, kb=kb, unresolved_alerts=unresolved_alerts).model_dump()}


def patient_view(s: PregnancyState, kb, *, zone=None) -> dict:
    """Expose the exact calendar and explicit safety coverage to the patient application."""
    rows = displayed_positions(s, kb)
    calendar = s.timeline_v1_1
    texts = [kb.weeks[r.item_id]["patient_text"] for r in s.knowledge if r.item_id in kb.weeks]
    return {"week": s.week.model_dump() if s.week and not s.antenatal_closed else None, "week_texts": texts,
            "calendar": {"preview": True, "scope": calendar.scope if calendar else "unavailable",
                         "version": calendar.package_version if calendar else None,
                         "positions": [e for e in rows if e["when"] == "now" or e["status"] == "missed_window"]},
            "todo": [{"id": t.id, "title": t.title, "priority": t.priority, "text": t.text, "concepts": t.concepts}
                     for t in public_tasks(s, kb)],
            "have": [e for e in rows if e["status"] == "present" and e["when"] == "now"],
            "upcoming": [e for e in rows if calendar.ga_days is not None and e["status"] == "planned"
                         and 0 <= e["start_day"] - calendar.ga_days <= 14],
            "alerts": [{"level": a.level, "text": a.text, "incident_id": a.incident_id} for a in s.alerts],
            "safety": safety_summary(s), "zone": zone,
            "safety_followups": [{"incident_id": a.incident_id, "text": "Требуется уточнить исход прежнего сигнала."}
                                  for a in s.safety_followups],
            "symptoms": [{"code": x.code, "assessment": x.assessment, "note": x.note} for x in s.symptoms]}
