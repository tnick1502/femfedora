"""Independently replay the 16 synthetic histories from a frozen experts archive.

Run core/.venv/bin/python tools/audit_ml_replay.py [archive-directory].
Only the pinned CatBoost loader is shared with production. No core, serving
adapters, LLM or network. A mismatch produces JSON and a nonzero exit code.
"""

import argparse
from bisect import bisect_right
from collections import Counter, defaultdict
from contextlib import closing
from datetime import date, datetime, timedelta
from functools import cache
import json
from math import exp, fsum, isclose
from pathlib import Path
import sqlite3
import sys
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))

from src.inference.cdc_weights import DIGESTS, FILENAMES, checked_bytes, load_catboost  # noqa: E402

ARCHIVE = ROOT / "output/ml_experts_1_1_8"
TOL = 1e-12
EXPERTS = {"ptb": "ml.preterm_woman", "hdp": "ml.hdp_history"}
OUTCOMES = {"ptb": "before_37_weeks", "hdp": "hdp_recorded"}
CONTRACTS = {"ptb": "preterm-woman-input-v2", "hdp": "hdp-history-v1"}
VERSIONS = {"ptb": "cdc-ptb-woman-week-2023-v1", "hdp": "cdc-hdp-catboost-2023-08d1effab5f7"}
PROFILE = "preterm_woman/profile.json"
PTB_FIELDS = ("maternal_age_at_birth", "prepregnancy_bmi", "previous_live_births", "previous_terminations",
              "previous_preterm_birth", "chronic_hypertension", "preexisting_diabetes", "previous_cesarean",
              "prepregnancy_cigarettes_per_day")
HDP_FIELDS = ("mager", "bmi", "prior_live_birth_count_cat", "priorterm", "rf_pdiab", "rf_ppterm",
              "rf_cesar", "bmi_missing", "prior_live_birth_count_missing", "priorterm_missing")
LABELS = ("Возраст на ПДР, лет", "ИМТ до беременности", "Рост, см", "Вес до беременности, кг",
          "Число плодов", "Уверенность в датировке", "Предыдущие живорождения",
          "Другие исходы предыдущих беременностей", "Преждевременные роды в анамнезе",
          "Кесарево сечение в анамнезе", "Хроническая гипертензия", "Диабет до беременности",
          "Сигарет в день до беременности")


@cache
def daily_mass(features):
    """Spread each week over seven days before conditioning on the day of observation."""
    model = load_catboost("ptb")
    profile = json.loads(checked_bytes(PROFILE))
    names = PTB_FIELDS + tuple(f"{name}_missing" for name in PTB_FIELDS[1:])
    if (tuple(model.feature_names_) != names or tuple(model.classes_) != (0, 1, 2, 3)
            or profile["model_sha256"] != DIGESTS[FILENAMES["ptb"]]
            or profile["week_values"] != list(range(17, 37))):
        raise ValueError("Unexpected PTB model or week grid")
    # Calibrate logits directly, independently of serving's predict_proba + temperature_scale.
    logits, = model.predict([list(features) + [0] * 8], prediction_type="RawFormulaVal", thread_count=1)
    peak = max(logits)
    weights = [exp((x - peak) / profile["temperature"]) for x in logits]
    classes = [x / fsum(weights) for x in weights]
    decile = bisect_right(profile["score_decile_boundaries"], fsum(classes[:3]))
    weekly = profile["within_band_week_probabilities"][decile]
    mass = [0.] * 259
    for week, fraction in zip(profile["week_values"], weekly, strict=True):
        band = 0 if week < 32 else 1 if week < 34 else 2
        mass[week * 7:(week + 1) * 7] = [classes[band] * fraction / 7] * 7
    if min(mass) < 0 or not isclose(fsum(mass) + classes[3], 1, abs_tol=TOL, rel_tol=0):
        raise ValueError("Invalid daily probability mass")
    return mass, classes[3]


def ptb(features, ga):
    mass, term = daily_mass(features)
    remaining = fsum(mass[ga:]) + term
    return {key: fsum(mass[ga:stop]) / remaining if ga < stop else None
            for key, stop in (("probability", 259), ("before_32", 224), ("before_34", 238),
                              ("next_4_weeks", min(ga + 28, 259)))}


@cache
def hdp(features):
    """One direct binary forecast per distinct eligible baseline."""
    model = load_catboost("hdp")
    if tuple(model.feature_names_) != HDP_FIELDS or tuple(model.classes_) != (0, 1):
        raise ValueError("Unexpected HDP feature order or classes")
    pair, = model.predict_proba([list(features)], thread_count=1)
    return {"probability": float(pair[1])}


def journal(db):
    """Keep collection, availability and supersession times distinct."""
    entries = defaultdict(list)
    for row in db.execute("SELECT o.*, p.person_id FROM observation o JOIN pregnancy p ON o.pregnancy_id=p.id"):
        for item in [*json.loads(row["history"]), dict(row, value=json.loads(row["value"]))]:
            if item["status"] != "final":
                continue
            at = datetime.fromisoformat(item["observed_at"])
            received = datetime.fromisoformat(item["received_at"])
            until = datetime.fromisoformat(item["replaced_at"]) if item.get("replaced_at") else None
            code, value = row["concept"], item["value"]
            if code.startswith("dating."):
                value["confirmed"] = row["source"] == "doctor"
            if code == "timeline.result":
                if (value["code"] != "person.height_cm" or value["confirmation"] != "confirmed"
                        or value["quality"] != "valid" or not value["performed"] or value["status"] != "active"):
                    continue
                if value["reported_at"]:
                    received = max(received, datetime.fromisoformat(value["reported_at"]))
                code, value = value["code"], value["value"]
            entries[row["person_id"]].append((at, row["id"], received, until, code, value))
    return {key: sorted(items) for key, items in entries.items()}


def inputs(facts, today):
    """Reconstruct only the dating routes and fully observed features of these fixtures."""
    conflict = high = False
    if anchor := facts.get("dating.established"):
        edd = date.fromisoformat(anchor["edd"])
        high = anchor["confirmed"]
    elif transfer := facts.get("dating.ivf"):
        edd = date.fromisoformat(transfer["transfer_date"]) + timedelta(days=266 - transfer["embryo_age_days"])
        high = transfer["confirmed"]
    elif scan := facts.get("dating.us"):
        exam = date.fromisoformat(scan["exam_date"])
        edd = exam + timedelta(days=280 - scan["ga_days"])
        if lmp := facts.get("dating.lmp"):
            start = date.fromisoformat(lmp["date"])
            conflict = abs((exam - start).days - scan["ga_days"]) > 7
        high = not conflict and scan["confirmed"] and scan.get("dating_method") == "crown_rump_length"
    elif lmp := facts.get("dating.lmp"):
        edd = date.fromisoformat(lmp["date"]) + timedelta(days=280)
    else:
        edd = None
    ga = (today - edd).days + 280 if edd else None
    age = bmi = None
    if edd and not conflict and facts.get("person.birth_date"):
        born = date.fromisoformat(facts["person.birth_date"])
        age = edd.year - born.year - int((edd.month, edd.day) < (born.month, born.day))
    if facts.get("person.height_cm") and facts.get("pregnancy.weight_pre_kg"):
        bmi = facts["pregnancy.weight_pre_kg"] / (facts["person.height_cm"] / 100) ** 2
    features = (age, bmi, *(facts.get("anamnesis." + field) for field in (
        "previous_live_births", "previous_terminations", "prev_preterm_birth", "chronic_hypertension",
        "pregestational_diabetes", "previous_cesarean")), facts.get("pregnancy.cigarettes_per_day_pre"))
    return ga, high, conflict, features


def displayed_history(facts, ga, high, conflict, features):
    """Compare rounded text separately. Tree splits use the original, unrounded BMI."""
    age, bmi, births, other, previous, chronic, diabetes, cesarean, smoking = features
    confidence = "Высокая" if high else "Низкая" if ga is not None else None
    values = (age, bmi, facts.get("person.height_cm"), facts.get("pregnancy.weight_pre_kg"),
              facts.get("pregnancy.plurality"), confidence, births, other, previous, cesarean, chronic, diabetes, smoking)

    def format_value(value):
        if type(value) is bool:
            return "Да" if value else "Нет"
        if type(value) in (int, float):
            return f"{value:.2f}".rstrip("0").rstrip(".").replace(".", ",")
        return value

    return {key: format_value(value) for key, value in zip(LABELS, values, strict=True)}


def forecast(name, facts, ga, high, conflict, features):
    age, bmi, births, other, previous, chronic, diabetes, cesarean, _ = features
    if "timeline.delivery" in facts:
        return "NOT_APPLICABLE", {}
    if conflict:
        return "MANUAL_REVIEW", {}
    lower, upper = (140, 259) if name == "ptb" else (0, 294)
    if (facts.get("pregnancy.plurality") not in (None, 1) or (name == "hdp" and chronic)
            or (ga is not None and not lower <= ga < upper)):
        return "NOT_APPLICABLE", {}
    if (not high or facts.get("pregnancy.plurality") != 1
            or None in (features if name == "ptb" else features[:-1])):
        return "INSUFFICIENT_DATA", {}
    if name == "ptb":
        return "OK", ptb(tuple(map(float, features)), ga)
    return "OK", hdp((age, bmi, min(births, 3), other, int(diabetes), int(previous), int(cesarean), 0, 0, 0))


def audit(db, archive):
    db.row_factory = sqlite3.Row
    events = journal(db)
    zones = {r["person_id"]: ZoneInfo(r["tz"]) for r in db.execute("SELECT * FROM pregnancy")}
    days = db.execute("SELECT * FROM cohort_day ORDER BY person_id, day").fetchall()
    cards = {(r["person_id"], r["day"], r["expert"]): r for r in db.execute("SELECT * FROM ml_day")}
    reviews = {(r["person_id"], r["day"]): r for r in db.execute("SELECT * FROM ml_review")}
    checkpoints = {(r["person_id"], r["day"]): r for r in db.execute("SELECT * FROM cohort_checkpoint")}
    rows = {("synthetic-" + r["id"], r["day"]): r for r in archive["rows"]}
    counts = dict(patients=len(zones), days=len(days), checkpoints=len(reviews), cards=len(cards))
    problems, previous = [], {}
    statuses = {k: Counter() for k in EXPERTS}
    compared, errors = Counter(), dict.fromkeys(EXPERTS, 0.)
    if (counts != dict(patients=16, days=942, checkpoints=54, cards=1884)
            or len(archive["rows"]) != 54 or not rows.keys() == reviews.keys() == checkpoints.keys()
            or sum(d["checkpoint"] for d in days) != 54):
        problems.append("archive coverage")
    if archive["weights"] != {k: DIGESTS[v] for k, v in FILENAMES.items()}:
        problems.append("weight fingerprint")
    if db.execute("PRAGMA integrity_check").fetchone()[0] != "ok" or db.execute("PRAGMA foreign_key_check").fetchall():
        problems.append("database integrity")
    for day in days:
        who, d = day["person_id"], day["day"]
        label = f"{who}/{d}"
        cutoff = datetime.fromisoformat(day["as_of"])
        today = cutoff.astimezone(zones[who]).date()
        if who in previous and previous[who] != (d - 1, today - timedelta(days=1)):
            problems.append(f"{label} day sequence")
        previous[who] = d, today
        facts = {code: value for at, _, received, until, code, value in events[who]
                 if at <= cutoff and received <= cutoff and (until is None or cutoff < until)}
        snapshot = inputs(facts, today)
        actual, research = [], []
        for key, expert in EXPERTS.items():
            path = f"{label}/{key}"
            expected, scores = forecast(key, facts, *snapshot)
            record = cards.get((who, d, expert))
            if record is None:
                problems.append(f"{path} missing card")
                continue
            card = json.loads(record["card"])
            statuses[key][record["status"]] += 1
            actual.append(card)
            if (card["component_id"] != expert or card["version"] != CONTRACTS[key]
                    or card["mode"] != "SHADOW" or card["urgent"] or card["value"] != record["probability"]):
                problems.append(f"{path} identity, contract, shadow mode or SQLite probability")
            if record["status"] != expected or card["status"] != expected:
                problems.append(f"{path} expected {expected}, got {record['status']}/{card['status']}")
            if not scores:
                if card["value"] is not None or card["details"] is not None:
                    problems.append(f"{path} unexpected score")
                continue
            details = card["details"] or {}
            if (details.get("outcome") != OUTCOMES[key] or details.get("model_version") != VERSIONS[key]
                    or (key == "ptb" and details.get("as_of_ga_days") != snapshot[0])
                    or (key == "hdp" and (details.get("time_updated") is not False
                                          or details.get("horizon") != "birth_record"))):
                problems.append(f"{path} model, outcome or horizon")
            for field, score in scores.items():
                value = card["value"] if field == "probability" else details.get(field, "missing")
                if score is None:
                    if value is not None:
                        problems.append(f"{path}/{field} expired")
                elif type(value) not in (int, float) or not 0 <= value <= 1:
                    problems.append(f"{path}/{field} invalid probability")
                else:
                    compared[key] += 1
                    delta = abs(value - score)
                    errors[key] = max(errors[key], delta)
                    if delta > TOL:
                        problems.append(f"{path}/{field} expected {score}, got {value}")
            research.append({"outcome": OUTCOMES[key], **{k: round(v, 5) for k, v in scores.items() if v is not None}})
        row, review, cp = (table.get((who, d)) for table in (rows, reviews, checkpoints))
        if any(bool(day["checkpoint"]) != bool(r) for r in (row, review, cp)):
            problems.append(f"{label} missing or extra checkpoint")
        elif row:
            if (row["history"] != displayed_history(facts, *snapshot)
                    or json.loads(review["history"]) != row["history"]):
                problems.append(f"{label} history")
            if (row != json.loads(review["reviewed"]) or row["experts"] != actual or row["n"] != review["n"]
                    or row["date"] != today.isoformat() or row["plan"] != day["summary"] or cp["as_of"] != day["as_of"]
                    or row["phase"] != cp["phase"] or (not facts.get("timeline.delivery") and cp["ga_days"] != snapshot[0])
                    or ("consilium" in row and row["consilium"].get("research_experts") != research)):
                problems.append(f"{label} JSON/SQLite checkpoint")
    return {"ok": not problems, "version": archive["version"], **counts, "statuses": statuses,
            "forecasts": {k: v["OK"] for k, v in statuses.items()}, "compared_probabilities": compared,
            "max_abs_error": errors, "tolerance": TOL, "mismatch_count": len(problems), "mismatches": problems[:20]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", nargs="?", type=Path, default=ARCHIVE)
    directory = parser.parse_args().directory.resolve()
    archive = json.loads((directory / "experts.json").read_text(encoding="utf-8"))
    uri = (directory / "experts.sqlite").as_uri() + "?mode=ro&immutable=1"
    with closing(sqlite3.connect(uri, uri=True)) as db:
        result = audit(db, archive)
    print(json.dumps(result, ensure_ascii=False, allow_nan=False, separators=(",", ":")))
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
