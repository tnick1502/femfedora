"""Движок правил: согласованность анамнеза, красные флаги, оценка симптомов."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from hashlib import sha256
import json
from typing import Literal

from .conditions import evaluate
from .reasoning import ALERT_PRIORITY


# Убираем менее срочную инструкцию только для тех же наблюдений.
_SUPERSEDES = {
    "rf.lab_critical": {"calc.anaemia_who"},
    "rf.bp_severe": {"rf.bp_high_after_20w"},
    "rf.heavy_bleeding": {"rf.bleeding"},
    "rf.bp_neurological_emergency": {"rf.headache_after_20w", "rf.neurological_warning", "rf.bp_high_after_20w"},
    "rf.bp_epigastric_emergency": {"rf.bp_high_after_20w", "rf.abdominal_pain_or_swelling",
                                  "rf.severe_abdominal_pain_or_fluid"},
    "rf.bleeding_with_severe_pain": {"rf.bleeding", "rf.heavy_bleeding", "rf.abdominal_pain_or_swelling",
                                     "rf.severe_abdominal_pain_or_fluid"},
    "rf.severe_abdominal_pain_or_fluid": {"rf.abdominal_pain_or_swelling"},
    "rf.severe_swelling": {"rf.abdominal_pain_or_swelling"},
    "rf.fever_urgent": {"rf.fever"},
    "rf.reduced_fetal_movements": {"rf.fetal_movements_context"},
    "rf.contractions_before_term": {"rf.contractions_at_term"},
}


def _superseded(rule_id, evidence, alerts, *, include_same=False):
    return any((rule_id in _SUPERSEDES.get(other["rule_id"], ()) or (include_same and rule_id == other["rule_id"]))
               and set(evidence) <= set(other["evidence"]) for other in alerts)


@dataclass(frozen=True)
class UnresolvedAlert:
    rule_id: str
    version: int
    phase: Literal["trigger", "confirmation"]
    missing: list[str]
    evidence: list[int]


def consistency(kb, ctx) -> list[dict]:
    out = []
    for rule in kb.consistency:
        if evaluate(rule["when"], ctx).value is True:
            out.append({"rule_id": rule["id"], "names": rule["names"], "text": rule["text"]})
    return out


def alerts(kb, ctx, *, unresolved: list[UnresolvedAlert] | None = None) -> tuple[list[dict], list[dict]]:
    """Return (alert candidates, pending checks).

    trigger must be True to consider the rule. Optional `when` confirms it:
    True -> alert, False -> nothing, unknown -> ask for the missing measurement.
    unresolved records input gaps that did not produce an alert or a pending check.
    For selected single measurements, track_safety also accepts late imports as follow-ups.
    """
    fired, pending = [], []
    for rule in kb.alerts:
        trig = evaluate(rule["trigger"], ctx)
        stale = False
        if trig.value is not True and rule.get("followup_if_stale") and ctx.as_of is not None:
            # При импорте истории смотрим только последний результат с обычным приоритетом источников.
            # Старая проба или анкета не свидетельствует о состоянии пациентки прямо сейчас.
            leaf = {k: v for k, v in rule["trigger"].items() if k != "within_hours"}
            latest = evaluate(leaf, ctx)
            if latest.value is True:
                trig, stale = latest, True
                if row := ctx.state["latest"].get(leaf["fact"]):
                    trig.evidence = [row["obs_id"]]
        if trig.value is not True:
            if trig.value is None and unresolved is not None:
                unresolved.append(UnresolvedAlert(rule["id"], rule["version"], "trigger", trig.unknown, trig.evidence))
            continue
        times = [f["observed_at"] for f in ctx.facts_prefix("symptom.") if f["id"] in trig.evidence]
        conf = evaluate(rule.get("when"), ctx, trigger_at=max(times, default=None))
        base = {"rule_id": rule.get("signal_id", rule["id"]), "version": rule["version"]}
        if conf.value is True:
            if stale:
                base["life_status"] = "needs_followup"
            fired.append({**base, "level": rule["level"], "text": rule["patient_text"],
                          "because": trig.because + conf.because,
                          "evidence": sorted(set(trig.evidence + conf.evidence)),
                          "source_refs": rule.get("source_refs", [])})
        elif conf.value is None and "if_unknown" in rule:
            pending.append({**base, "action": rule["if_unknown"]["action"],
                            "text": rule["if_unknown"]["patient_text"], "missing": list(dict.fromkeys(conf.unknown)),
                            "evidence": trig.evidence})
        elif conf.value is None and unresolved is not None:
            unresolved.append(UnresolvedAlert(rule["id"], rule["version"], "confirmation",
                                              conf.unknown, trig.evidence))
    fired = [a for a in fired if not _superseded(a["rule_id"], a["evidence"], fired)]
    fired.sort(key=lambda a: ALERT_PRIORITY[a["level"]])
    pending = [p for p in pending if not any(p["rule_id"] == "rf.headache_after_20w" and
                                            set(p["evidence"]) <= set(a["evidence"]) and
                                            a["rule_id"] in ("rf.neurological_warning", "rf.bp_neurological_emergency")
                                            for a in fired)]
    return fired, pending


def assess_symptoms(kb, ctx, fired: list[dict], typical: dict[str, str], pending=()) -> list[dict]:
    """typical: симптомы, типичные для активных периодов таймлайна (код -> текст для пациентки)."""
    days = kb.policy["symptom_active_days"]
    latest: dict[str, dict] = {}
    for o in ctx.facts_prefix("symptom."):
        if ctx.within(o, days):
            latest[o["concept"].split(".", 1)[1]] = o
    matched = {}
    for entry in fired:
        for observation_id in entry["evidence"]:
            matched.setdefault(observation_id, []).append(entry["rule_id"])
    requested = {observation_id for entry in pending for observation_id in entry["evidence"]}
    flagged = {o["concept"] for o in ctx.facts_prefix("symptom.") if o["id"] in matched}
    out = []
    for code, o in sorted(latest.items()):
        guide = kb.symptoms.get(code)
        severity = (o["value"] or {}).get("severity")
        # Предыдущие версии принимали и дробную тяжесть, несовместимую с моделью Symptom.
        row = {"code": code, "obs_id": o["id"], "reported_at": o["observed_at"].isoformat(),
               "severity": int(severity) if severity in (1, 2, 3) else None}
        if o["id"] in matched:
            row.update(assessment="red_flag", alerts=sorted(set(matched[o["id"]])))
            if guide:
                row["guide_id"] = guide["id"]
        elif o["id"] in requested or o["concept"] in flagged or severity == 3:
            row.update(assessment="discuss_with_doctor")
        elif guide is None:
            row.update(assessment="no_guide")
        else:
            note = typical.get(code)
            row.update(assessment="typical_for_term" if note else "discuss_with_doctor", guide_id=guide["id"], note=note)
        out.append(row)
    return out


def track_safety(current, previous, facts, *, kb=None):
    """Keep unresolved incidents. Freshness changes the wording and current triage, never the resolution."""
    revisions = {f["id"]: sha256(json.dumps((f["concept"], f["value"], f["observed_at"].isoformat()),
                                           sort_keys=True).encode()).hexdigest()[:16] for f in facts}
    observed = {f["id"]: f["observed_at"] for f in facts}
    for f in facts:
        if f["concept"] == "timeline.result" and (reported := f["value"].get("reported_at")):
            observed[f["id"]] = max(observed[f["id"]], datetime.fromisoformat(reported))
    reviewed_at = {f["value"]["incident_id"]: f["observed_at"] for f in facts
                   if f["concept"] == "careplan.safety_resolution" and f["source"] == "doctor"}

    def resolved(incident, refs):
        return incident in reviewed_at and all(observed[obs] <= reviewed_at[incident] for obs in refs)

    live_rules = {a["rule_id"]: a for a in current}
    independent = {r.get("signal_id", r["id"]) for r in (kb.alerts if kb else ())
                   if "when" not in r and "all" not in r["trigger"]}
    bp_parts = {f["id"] for f in facts if f["concept"] == "timeline.result"
                and f["value"]["code"].startswith("vital.")}
    reviewed = []
    followups = []
    for alert in previous:
        prior = {obs: rev for obs, rev in alert.evidence_revisions.items() if revisions.get(obs) == rev}
        if not prior or not alert.incident_id:
            continue
        if prior != alert.evidence_revisions:
            # Отзыв одной из независимых записей сохраняет остальные. Один уцелевший
            # компонент составного АД либо сочетания симптомов не подтверждает прежний вывод.
            if alert.rule_id not in independent or prior.keys() & bp_parts:
                continue
            alert = alert.model_copy(update={"evidence": sorted(prior), "evidence_revisions": prior})
        closed = resolved(alert.incident_id, prior)
        if closed:
            reviewed.append(alert.model_dump())
        hit = live_rules.get(alert.rule_id)
        if hit and prior.keys() & set(hit["evidence"]):
            # Повторный сигнал с общими фактами обновляет открытый инцидент.
            # После врачебного закрытия новое доказательство открывает другой инцидент.
            if not closed or set(hit["evidence"]) <= prior.keys():
                hit["incident_id"] = alert.incident_id
        elif not closed and not _superseded(alert.rule_id, prior, current):
            followups.append(alert.model_copy(update={"life_status": "needs_followup"}).model_dump())
    active = []
    for alert in current:
        if not alert["evidence"]:
            active.append(alert)
            continue
        refs = {obs: revisions[obs] for obs in alert["evidence"] if obs in revisions}
        digest = sha256(json.dumps([alert["rule_id"], sorted(refs.items())]).encode()).hexdigest()[:24]
        incident = alert.get("incident_id", digest)
        if not resolved(incident, refs):
            alert.update(incident_id=incident, evidence_revisions=refs)
            if alert.get("life_status") == "needs_followup":
                followups.append(alert)
            else:
                active.append(alert)
    # После исправления одного из повторных показаний может остаться только уже
    # рассмотренное врачом. Результат не должен зависеть от порядка строк в БД.
    def unreviewed(entries):
        return [a for a in entries if not _superseded(a["rule_id"], a["evidence"], reviewed, include_same=True)]

    return unreviewed(active), unreviewed(followups)
