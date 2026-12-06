"""Виды состояния: для пациентки, для врача, контекст консилиума.

Контекст — Markdown из 8 секций в фиксированном порядке (от стабильных к изменчивым), у каждой хеш:
так у провайдера LLM срабатывает кэш префикса, а консилиум видит, что изменилось с прошлого раза.
"""

from __future__ import annotations

import hashlib
import json

from .model import PregnancyState

SECTION_ORDER = ["profile", "pregnancy", "knowledge", "timeline", "risks", "measurements", "symptoms", "todo"]
PROFILE_PREFIXES = ("person.", "anamnesis.", "pregnancy.")
TRI = {True: "да", False: "нет", "unknown": "неизвестно"}
DERIVED_LABELS = {"derived.age_at_edd": "Возраст на ПДР (полных лет)", "derived.bmi_pre": "ИМТ до беременности"}
STATUS_RU = {"present": "есть", "missing": "нет", "overdue": "просрочено", "planned": "запланировано",
             "needs_info": "нужны данные", "not_applicable": "не требуется", "declined": "отказ", "deferred": "перенесено"}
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
    lines += [f"- {label}: {s.derived[n]}" for n, label in DERIVED_LABELS.items() if n in s.derived]
    lines += [f"- {kb.concepts[c]['label']}: {_val(s.latest[c].value)}"
              for c in sorted(s.latest) if c.startswith(PROFILE_PREFIXES)]
    return "\n".join(lines)


def _pregnancy(s: PregnancyState, kb) -> str:
    if not s.week:
        return "## Беременность\n- срок неизвестен: нет датировки"
    d = s.dating
    lines = ["## Беременность", f"- срок {s.week.label}: неделя {s.week.week}, {s.week.trimester} триместр",
             f"- ПДР {d.edd}, датировка по {d.method}, уверенность {d.confidence} [o:{d.obs_id}]"]
    lines += [f"- КОНФЛИКТ датировки: {c['method']} даёт ПДР {c['edd']} ({c['diff_days']} дн.)" for c in d.conflicts]
    return "\n".join(lines)


def _knowledge(s: PregnancyState, kb) -> str:
    lines = ["## Справка базы знаний на эту неделю"]
    for ref in s.knowledge:
        item = kb.items[ref.item_id]
        text = (item.get("clinician_text") or item.get("patient_text", "")).strip()
        lines.append(f"- [kb:{item['id']}@v{item['version']}] {item.get('title') or item.get('label') or item['id']} — {ref.why}. {text}")
    return "\n".join(lines)


def _timeline(s: PregnancyState, kb) -> str:
    if not s.week:
        return "## Неделя\n- нет датировки"
    lines = [f"## Неделя {s.week.week} ({s.week.trimester} триместр): что есть и чего нет"]
    for e in s.now():
        extra = f", не хватает: {', '.join(e.missing_facts)}" if e.missing_facts and e.status != "present" else ""
        left = f", осталось {e.weeks_left} нед." if e.weeks_left is not None and e.status == "missing" else ""
        lines.append(f"- {e.title} ({e.period} нед.): {STATUS_RU[e.status]}{extra}{left}{_ev(e.evidence)}")
    lines += [f"- ПРОСРОЧЕНО: {e.title} ({e.period} нед.)" for e in s.overdue()]
    lines += [f"- скоро: {e.title} ({e.period} нед., через {e.starts_in_weeks} нед.)"
              + (f" — {STATUS_RU[e.status]}: {', '.join(e.missing_facts)}" if e.status == "needs_info" else "")
              for e in s.upcoming()]
    done = [e for e in s.timeline if e.when == "past" and e.status == "present"]
    if done:
        lines.append("- раньше сделано: " + ", ".join(
            f"{e.title} ({e.period}{', с опозданием' if e.late else ''})" for e in done))
    return "\n".join(lines)


def _risks(s: PregnancyState, kb, hidden) -> str:
    lines = ["## Риски этой недели"]
    for r in s.risks:
        if r.mode in hidden or r.status == "NOT_APPLICABLE":
            continue
        head = f"- {'СРОЧНО ' if r.urgent else ''}{r.title} [{r.component_id} v{r.version}, {r.attached} нед.]: "
        if r.status == "OK":
            head += r.category + (f", значение {r.value}" if r.value is not None else "")
        else:
            head += r.status + (f" (не хватает: {', '.join(r.missing)})" if r.missing else "")
            head += f", не ниже {r.category_floor}" if r.category_floor else ""
        lines.append(head + (f"; основания: {'; '.join(r.reasons)}" if r.reasons else ""))
    return "\n".join(lines)


def _measurements(s: PregnancyState, kb) -> str:
    lines = ["## Измерения, анализы, самочувствие"]
    lines += [f"- {kb.concepts[c]['label']}: {_val(f.value)} на {f.ga} [o:{f.obs_id}]"
              for c, f in sorted(s.latest.items()) if not c.startswith(PROFILE_PREFIXES)]
    for c, pts in s.series.items():
        if len(pts) > 1:
            lines.append(f"- динамика {c}: " + " → ".join(f"{_val(p['value'])} ({p['ga']})" for p in pts))
    return "\n".join(lines)


def _symptoms(s: PregnancyState, kb) -> str:
    lines = ["## Симптомы и сигналы"]
    lines += [f"- ТРЕВОГА {a.level} [{a.rule_id}]: {a.text}{_ev(a.evidence)}" for a in s.alerts]
    lines += [f"- нужна проверка [{p.rule_id}]: {p.text}" for p in s.pending_checks]
    lines += [f"- {x.code} (тяжесть {x.severity}): {x.assessment}" + (f" — {x.note}" if x.note else "") + f" [o:{x.obs_id}]"
              for x in s.symptoms]
    lines += [f"- противоречие в данных [{c.rule_id}]: {c.text}" for c in s.conflicts]
    return "\n".join(lines)


def _todo(s: PregnancyState, kb) -> str:
    lines = ["## Что сделать"]
    for t in s.todo:
        extra = f" — внести: {', '.join(t.concepts)}" if t.concepts else ""
        lines.append(f"- [{t.priority}] {t.title}: {'; '.join(t.why)}{extra}")
    return "\n".join(lines)


def render_context(s: PregnancyState, kb, view: str = "consilium") -> dict:
    hidden = HIDDEN[view]
    sections = {"profile": _profile(s, kb), "pregnancy": _pregnancy(s, kb), "knowledge": _knowledge(s, kb),
                "timeline": _timeline(s, kb), "risks": _risks(s, kb, hidden), "measurements": _measurements(s, kb),
                "symptoms": _symptoms(s, kb), "todo": _todo(s, kb)}
    text = "\n\n".join(sections[k] for k in SECTION_ORDER)
    safety = {"scope": "recorded_facts_only", "alerts": [a.model_dump() for a in s.alerts],
              "pending_checks": [p.model_dump() for p in s.pending_checks]}
    return {"view": view, "pregnancy_id": s.meta.pregnancy_id, "context_md": text,
            "section_hashes": {k: _h(v) for k, v in sections.items()},
            "context_hash": _h(text + json.dumps(safety, ensure_ascii=False, sort_keys=True)), "safety": safety}


def patient_view(s: PregnancyState, kb) -> dict:
    """Что показывает приложение пациентке: неделя, что сделать, что есть, тексты. Без чисел моделей."""
    item = lambda e: {"id": e.id, "title": e.title, "period": e.period, "status": e.status}
    texts = [kb.weeks[r.item_id]["patient_text"] for r in s.knowledge if r.item_id in kb.weeks]
    return {"week": s.week.model_dump() if s.week else None, "week_texts": texts,
            "todo": [{"id": t.id, "title": t.title, "priority": t.priority, "text": t.text, "concepts": t.concepts}
                     for t in s.todo],
            "have": [item(e) for e in s.have()], "upcoming": [item(e) for e in s.upcoming()],
            "alerts": [{"level": a.level, "text": a.text} for a in s.alerts],
            "symptoms": [{"code": x.code, "assessment": x.assessment, "note": x.note} for x in s.symptoms]}
