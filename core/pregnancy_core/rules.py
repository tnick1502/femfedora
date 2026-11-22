"""Движок правил: согласованность анамнеза, красные флаги, оценка симптомов."""

from __future__ import annotations

from .conditions import evaluate


def consistency(kb, ctx) -> list[dict]:
    out = []
    for rule in kb.consistency:
        if evaluate(rule["when"], ctx).value is True:
            out.append({"rule_id": rule["id"], "names": rule["names"], "text": rule["text"]})
    return out


def alerts(kb, ctx) -> tuple[list[dict], list[dict]]:
    """Return (fired alerts, pending checks).

    trigger must be True to consider the rule. Optional `when` confirms it:
    True -> alert, False -> nothing, unknown -> ask for the missing measurement.
    """
    fired, pending = [], []
    for rule in kb.alerts:
        trig = evaluate(rule["trigger"], ctx)
        if trig.value is not True:
            continue
        conf = evaluate(rule.get("when"), ctx)
        base = {"rule_id": rule["id"], "version": rule["version"]}
        if conf.value is True:
            fired.append({**base, "level": rule["level"], "text": rule["patient_text"],
                          "because": trig.because + conf.because,
                          "evidence": sorted(set(trig.evidence + conf.evidence)),
                          "source_refs": rule.get("source_refs", [])})
        elif conf.value is None and "if_unknown" in rule:
            pending.append({**base, "action": rule["if_unknown"]["action"],
                            "text": rule["if_unknown"]["patient_text"], "missing": list(dict.fromkeys(conf.unknown)),
                            "evidence": trig.evidence})
    return fired, pending


def assess_symptoms(kb, ctx, fired: list[dict], typical: dict[str, str]) -> list[dict]:
    """typical: симптомы, типичные для активных периодов таймлайна (код -> текст для пациентки)."""
    days = kb.policy["symptom_active_days"]
    latest: dict[str, dict] = {}
    for o in ctx.facts_prefix("symptom."):
        if ctx.within(o, days):
            latest[o["concept"].split(".", 1)[1]] = o
    fired_ids = {a["rule_id"] for a in fired}
    out = []
    for code, o in sorted(latest.items()):
        guide = kb.symptoms.get(code)
        row = {"code": code, "obs_id": o["id"], "reported_at": o["observed_at"].isoformat(),
               "severity": (o["value"] or {}).get("severity")}
        if guide is None:
            row.update(assessment="no_guide")
        elif fired_ids & set(guide.get("related_alerts", [])):
            row.update(assessment="red_flag", guide_id=guide["id"],
                       alerts=sorted(fired_ids & set(guide["related_alerts"])))
        else:
            note = typical.get(code)
            row.update(assessment="typical_for_term" if note else "discuss_with_doctor", guide_id=guide["id"], note=note)
        out.append(row)
    return out
