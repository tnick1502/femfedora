"""Движок правил: согласованность анамнеза, красные флаги, оценка симптомов."""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import json
from typing import Literal

from .conditions import evaluate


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
    """Return (fired alerts, pending checks).

    trigger must be True to consider the rule. Optional `when` confirms it:
    True -> alert, False -> nothing, unknown -> ask for the missing measurement.
    unresolved records input gaps that did not produce an alert or a pending check.
    """
    fired, pending = [], []
    for rule in kb.alerts:
        trig = evaluate(rule["trigger"], ctx)
        if trig.value is not True:
            if trig.value is None and unresolved is not None:
                unresolved.append(UnresolvedAlert(rule["id"], rule["version"], "trigger", trig.unknown, trig.evidence))
            continue
        times = [f["observed_at"] for f in ctx.facts_prefix("symptom.") if f["id"] in trig.evidence]
        conf = evaluate(rule.get("when"), ctx, trigger_at=max(times, default=None))
        base = {"rule_id": rule.get("signal_id", rule["id"]), "version": rule["version"]}
        if conf.value is True:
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
    supersedes = {
        "rf.bp_severe": {"rf.bp_high_after_20w"},
        "rf.heavy_bleeding": {"rf.bleeding"},
        "rf.bp_neurological_emergency": {"rf.headache_after_20w", "rf.neurological_warning"},
    }
    dominant = [a for a in fired if a["rule_id"] in supersedes]
    fired = [a for a in fired if not any(a["rule_id"] in supersedes[b["rule_id"]]
                                        and set(a["evidence"]) <= set(b["evidence"]) for b in dominant)]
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
    out = []
    for code, o in sorted(latest.items()):
        guide = kb.symptoms.get(code)
        row = {"code": code, "obs_id": o["id"], "reported_at": o["observed_at"].isoformat(),
               "severity": (o["value"] or {}).get("severity")}
        if o["id"] in matched:
            row.update(assessment="red_flag", alerts=sorted(set(matched[o["id"]])))
            if guide:
                row["guide_id"] = guide["id"]
        elif o["id"] in requested:
            row.update(assessment="discuss_with_doctor")
        elif guide is None:
            row.update(assessment="no_guide")
        else:
            note = typical.get(code)
            row.update(assessment="typical_for_term" if note else "discuss_with_doctor", guide_id=guide["id"], note=note)
        out.append(row)
    return out


def track_safety(current, previous, facts):
    """Keep unresolved incidents. Freshness changes the wording and current triage, never the resolution."""
    revisions = {f["id"]: sha256(json.dumps((f["concept"], f["value"], f["observed_at"].isoformat()),
                                           sort_keys=True).encode()).hexdigest()[:16] for f in facts}
    resolved = {f["value"]["incident_id"] for f in facts if f["concept"] == "careplan.safety_resolution"}
    live_rules = {(a["rule_id"], obs): a for a in current for obs in a["evidence"]}
    followups = []
    for alert in previous:
        prior = alert.evidence_revisions
        valid = {obs: rev for obs, rev in prior.items() if revisions.get(obs) == rev}
        if not valid or not alert.incident_id:
            continue
        hits = [live_rules[alert.rule_id, obs] for obs in valid if (alert.rule_id, obs) in live_rules]
        for hit in hits:
            hit.setdefault("prior_incidents", []).append((alert.incident_id, set(prior.items())))
        if not hits and alert.incident_id not in resolved:
            followups.append(alert.model_copy(update={"life_status": "needs_followup"}).model_dump())
    active = []
    for alert in current:
        if not alert["evidence"]:
            active.append(alert)
            continue
        refs = {obs: revisions[obs] for obs in alert["evidence"] if obs in revisions}
        digest = sha256(json.dumps([alert["rule_id"], sorted(refs.items())]).encode()).hexdigest()[:24]
        incidents = alert.pop("prior_incidents", [])
        incident = next((key for key, evidence in incidents if set(refs.items()) <= evidence), digest)
        if incident not in resolved:
            alert.update(incident_id=incident, evidence_revisions=refs)
            active.append(alert)
    return active, followups
