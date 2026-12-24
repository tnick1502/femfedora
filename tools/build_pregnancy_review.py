"""Join the frozen 1.1.3 responses to two checked synthetic SQLite replays."""

import argparse
import json
import sqlite3
from contextlib import closing
from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[1]
GOLDEN = ROOT / "core/golden"


def read_checkpoints(path, draft):
    checkpoints = {}
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        db.row_factory = sqlite3.Row
        for row in db.execute("SELECT * FROM cohort_checkpoint"):
            if row["include_draft"] != int(draft) or not row["person_id"].startswith("synthetic-"):
                raise ValueError(f"{path} — неверный режим или источник данных")
            key = f"{row['person_id'].removeprefix('synthetic-')}/{row['day']}"
            if key in checkpoints:
                raise ValueError(f"Повторный этап {key}")
            checkpoints[key] = row
    return checkpoints


def stage(record, scope):
    if scope in {"needs_dating", "dating_review"}:
        return "Срок неизвестен" if scope == "needs_dating" else "Спорный срок"
    ga = record["ga_days"]
    term = f"{ga // 7}+{ga % 7}"
    if scope == "ended":
        label = "родов" if record["phase"] == "delivery" else "потери беременности"
        return (f"День {record['day'] - ga} после {label}" if record["day"] > ga
                else f"День {label} · {term}")
    return term


def review_rows(base, draft):
    before = json.loads((GOLDEN / "patient_outputs_1_1_3.json").read_text(encoding="utf-8"))
    cases = yaml.safe_load((GOLDEN / "patient_cohort.yaml").read_text(encoding="utf-8"))["cases"]
    runs = {"base": read_checkpoints(base, False), "draft": read_checkpoints(draft, True)}
    rows = []
    for case in cases:
        for step in case["steps"]:
            key = f"{case['id']}/{step['day']}"
            prior = before.pop(key)
            date = prior.pop("date")
            after = {}
            for mode, checkpoints in runs.items():
                record = checkpoints.pop(key)
                response = json.loads(record["response"])
                if (record["title"] != case["title"] or record["as_of"][:10] != date
                        or record["priority"] != step["expect"]["priority"] or response["priority"] != record["priority"]):
                    raise ValueError(f"{key} — данные среза не совпали с контрольной историей")
                after[mode] = response
            rows.append({"n": len(rows) + 1, "id": case["id"], "title": case["title"], "date": date,
                         "stage": stage(record, step["expect"].get("scope", "antenatal")),
                         "finding": step["finding"], "before": prior, "after": after})
    if before or any(runs.values()):
        raise ValueError("Остались несопоставленные этапы")
    return rows


def build(base, draft, output):
    rows = review_rows(base, draft)
    template = Path(__file__).with_name("pregnancy_review_template.html").read_text(encoding="utf-8")
    if template.count("__REVIEW_DATA__") != 1:
        raise ValueError("Не найдено место для данных в шаблоне")
    payload = json.dumps({"rows": rows}, ensure_ascii=False, allow_nan=False).replace("<", "\\u003c")
    with output.open("x", encoding="utf-8") as file:
        file.write(template.replace("__REVIEW_DATA__", payload))
    return len(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("draft", type=Path)
    parser.add_argument("html", type=Path)
    args = parser.parse_args()
    print(build(args.baseline, args.draft, args.html))
