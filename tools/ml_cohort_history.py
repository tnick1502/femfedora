"""Layer synthetic baseline measurements and history onto the dated golden cases."""

import yaml

from tools.seed_pregnancy_cohort import CASES


HISTORIES = CASES.with_name("patient_ml_history.yaml")
UNITS = {"person.height_cm": "cm", "pregnancy.weight_pre_kg": "kg"}


def enriched_cases() -> list[dict]:
    """Keep the original goals and update only gaps filled by the extra observations."""
    cases = yaml.safe_load(CASES.read_text(encoding="utf-8"))["cases"]
    histories = yaml.safe_load(HISTORIES.read_text(encoding="utf-8"))
    if {case["id"] for case in cases} != histories.keys():
        raise ValueError("ML histories do not match the synthetic cohort")
    for case in cases:
        history = histories[case["id"]]
        target, = (step for step in case["steps"] if step["day"] == history["day"])
        existing = {o["concept"] for s in case["steps"] for o in s.get("observations", [])}
        existing.update(r["code"] for s in case["steps"] for r in s.get("results", []))
        additions = []
        for group in ("person", "pregnancy", "anamnesis"):
            for name, value in history.get(group, {}).items():
                concept = f"{group}.{name}"
                obs = {"concept": concept, "value": value}
                if concept in UNITS:
                    obs["unit"] = UNITS[concept]
                additions.append(obs)
        if scan := history.get("crl"):
            if case.get("undated") or "dating.us" in existing or scan["ga_days"] > target["day"]:
                raise ValueError(f"{case['id']}: cannot add a dating scan")
            additions.append({"concept": "dating.us", "sample_day": scan["ga_days"],
                              "value": {**scan, "dating_method": "crown_rump_length"}})
        for obs in additions:
            if obs["concept"] in existing:
                raise ValueError(f"{case['id']}: already has {obs['concept']}")
            obs["source_ref"] = "synthetic-history-" + obs["concept"]
        target.setdefault("observations", []).extend(additions)
        for day in history.get("resolved_data_gap", []):
            step, = (s for s in case["steps"] if s["day"] == day)
            if day < target["day"] or step["expect"]["priority"] != "insufficient_data":
                raise ValueError(f"{case['id']}: unexpected data gap on day {day}")
            step["expect"]["priority"] = "none"
    return cases
