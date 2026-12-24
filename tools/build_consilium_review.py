"""Rebuild the local report and a new synthetic database from a frozen LLM review."""

import argparse
import hashlib
import json
import sqlite3
import sys
from collections import Counter
from contextlib import closing, contextmanager
from pathlib import Path
from shutil import copytree
from tempfile import TemporaryDirectory
from unittest.mock import patch

import yaml

ROOT = Path(__file__).resolve().parents[1]
if __name__ == "__main__":
    sys.path[:0] = [str(ROOT / "core"), str(ROOT)]

from tools import run_consilium_cohort as run  # noqa: E402
from tools import seed_pregnancy_cohort as cohort  # noqa: E402
from pregnancy_core import week_plan  # noqa: E402

ARCHIVE = ROOT / "core/golden/consilium_review_1_1_5.json"
GRADES = {"ошибка", "неполно", "приемлемо"}
LEGACY_PROMPTS = ["consilium-v2", "consilium-v4"]
PANEL_PROMPTS = ["consilium-v4", "consilium-v5"]


@contextmanager
def _archived_wording(data):
    """Recreate the 1.1.5/1.1.6 input wording before replay, never from the answers under test."""
    if (data["prompts"] not in (LEGACY_PROMPTS, PANEL_PROMPTS)
            or data["cohortSha256"] != hashlib.sha256(cohort.CASES.read_bytes()).hexdigest()):
        raise ValueError("No frozen wording for these prompts or cohort")
    historical = {
        "rf.heavy_bleeding": (1, "При обильном или сильном кровотечении немедленно вызовите скорую помощь: 103 или 112."),
        "rf.reduced_fetal_movements": (2, "Если привычные шевеления ослабли, стали реже или перестали ощущаться, "
                                         "незамедлительно обратитесь в акушерский стационар или женскую консультацию."),
        "rf.contractions_before_term": (1, "При регулярных схватках до 37 недель или при неизвестном сроке "
                                           "срочно свяжитесь с акушерским стационаром. Не ждите следующего дня."),
    }
    load = cohort.load_kb

    def archived_kb(root, **kwargs):
        # Load the historical messages before validation and versioning, so archived
        # snapshots cannot pass as fresh snapshots of the current knowledge base.
        with TemporaryDirectory() as tmp:
            path = copytree(root, Path(tmp) / "knowledge")
            alerts = yaml.safe_load((path / "alerts.yaml").read_text(encoding="utf-8"))
            sources = yaml.safe_load((path / "sources.yaml").read_text(encoding="utf-8"))
            sources["sources"].pop("nhs_baby_movements")
            for entry in alerts["alerts"]:
                if entry["id"] in historical:
                    version, text = historical[entry["id"]]
                    entry.update(version=version, patient_text=text)
                    entry["source_refs"] = [ref for ref in entry["source_refs"]
                                            if ref["source"] not in {"nhs_baby_movements", "nhs_bleeding_in_pregnancy"}]
            for name, content in (("alerts", alerts), ("sources", sources)):
                (path / f"{name}.yaml").write_text(yaml.safe_dump(content, allow_unicode=True), encoding="utf-8")
            return load(path, **kwargs)

    # Limit the fixture to the offline synthetic seed. Check every resulting hash and text as usual.
    with patch.object(cohort, "load_kb", archived_kb), patch.object(week_plan, "GBS_PENDING_NOTE", ""):
        yield


def _text(value):
    return isinstance(value, str) and bool(value.strip())


def _texts(values):
    return isinstance(values, list) and all(_text(v) for v in values)


def _validate_panel(row, previous):
    number = row["n"]
    if (any(row[key] != previous[key] for key in ("id", "day", "date", "stage", "title"))
            or row["before"] != previous["after"] or row["beforeGrade"] != previous["afterGrade"]
            or row.get("beforeDelivered", previous["delivered"]) != previous["delivered"]
            or row.get("previousPlan", previous["plan"]) != previous["plan"]):
        raise ValueError(f"Different baseline at {number}")
    roles = set(run.ROLES)
    if (not all(isinstance(row.get(k), dict) for k in ("roleGrades", "roleNotes", "input_hashes", "support"))
            or set(row["roleGrades"]) != roles or set(row["roleNotes"]) != roles
            or not all(grade in GRADES for grade in row["roleGrades"].values())
            or row["roleGrades"]["summarizer"] != row["afterGrade"]
            or not all(_text(note) for note in row["roleNotes"].values())):
        raise ValueError(f"Incomplete role assessment at {number}")
    clinical = row.get("record")
    if (not isinstance(clinical, list) or not clinical
            or any(not isinstance(item, dict) or set(item) != {"kind", "detail"}
                   or not _text(item["kind"]) or not _text(item["detail"]) for item in clinical)):
        raise ValueError(f"Invalid clinical record at {number}")
    revised = "firstDraft" in row
    if (not _texts(row.get("feedback")) or revised != bool(row["feedback"])
            or revised != ("firstVote" in row)
            or (revised and (not _text(row["firstDraft"]) or type(row["firstVote"]) is not int
                             or row.get("firstGrade") not in GRADES or not _text(row.get("firstFinding"))))
            or (not revised and (row.get("firstGrade") is not None or row.get("firstFinding") is not None))):
        raise ValueError(f"Inconsistent revision at {number}")
    turns = roles | ({"revision"} if revised else set())
    # An out-of-range reference is an auditable model error. Preserve it for the runtime guard.
    if (set(row["support"]) != turns or set(row["input_hashes"]) != turns
            or any(not _text(h) or len(h) != 64 for h in row["input_hashes"].values())
            or any(not isinstance(refs, list) or any(type(i) is not int for i in refs)
                   for refs in row["support"].values())):
        raise ValueError(f"Incomplete inputs or support at {number}")


def validate(data):
    if data["prompts"] not in (LEGACY_PROMPTS, PANEL_PROMPTS):
        raise ValueError("Unsupported prompt versions")
    rows = data["rows"]
    if (len(rows) != 54 or len({r["id"] for r in rows}) != 16 or sum(r["shadow"] for r in rows) != 11
            or len({(r["id"], r["day"]) for r in rows}) != len(rows)):
        raise ValueError("Unexpected cohort, stage count or emergency count")
    previous = (json.loads(ARCHIVE.read_text(encoding="utf-8"))["rows"]
                if data["prompts"] == PANEL_PROMPTS else None)
    for number, row in enumerate(rows, 1):
        for version in ("before", "after"):
            if (row["n"] != number or row[version + "Grade"] not in GRADES or not _text(row["finding"])
                    or not _text(row["afterFinding"]) or set(row[version]) != set(run.ROLES)
                    or not all(_text(text) for text in row[version].values())):
                raise ValueError(f"Incomplete assessment at {number}")
        if (set(row["votes"]) != set(run.ROLES) or any(type(v) is not int for v in row["votes"].values())
                or not all(_texts(row[key]) for key in ("questions", "issues", "flags"))
                or not _text(row["plan"]) or type(row["shadow"]) is not bool):
            raise ValueError(f"Invalid panel inputs at {number}")
        if previous is not None:
            _validate_panel(row, previous[number - 1])
        if (row["shadow"] != (row["priority"] in ("urgent", "emergency"))
                or row["shadow"] != (row["generation"] == "clinical_template")):
            raise ValueError(f"Incorrect routing at {number}")
        expected = row["plan"]
        if row["generation"] == "llm_guided":
            choice = row["votes"]["summarizer"]
            if not (0 < choice <= len(row["questions"]) and
                    any(row["votes"][r] == choice for r in ("obstetrician", "therapist"))):
                raise ValueError(f"Unsupported choice at {number}")
            expected += "\nМожно спросить врача «" + row["questions"][choice - 1] + "»"
        elif row["generation"] not in {"clinical_template", "deterministic_fallback"}:
            raise ValueError(f"Unexpected generation at {number}")
        if row["delivered"] != expected:
            raise ValueError(f"Unexpected patient text at {number}")


def verify_replay(data):
    """Match actual prompt fingerprints and run the frozen role messages through today's guard."""
    validate(data)
    panel = data["prompts"] == PANEL_PROMPTS
    with _archived_wording(data):
        visits = run.checkpoints()
    for visit, record in zip(visits, data["rows"], strict=True):
        n = record["n"]
        if (visit["id"], visit["day"]) != (record["id"], record["day"]):
            raise ValueError(f"Wrong stage {n}")
        consultation = visit["ctx"]["consultation"]
        if panel:
            if record["record"] != consultation.get("round"):
                raise ValueError(f"Stage {n}: changed clinical record")
        else:
            # The runner selects the v4 task and prompt when the new round is absent.
            consultation.pop("round", None)
            consultation["questions"] = record["questions"]
        revised = panel and "firstDraft" in record
        requests = iter((*run.ROLES, "revision") if revised else run.ROLES)

        class Recorded:
            model = data["modelAlias"]

            def complete(self, blocks):
                turn = next(requests)
                if turn == "summarizer" and revised:
                    raw = {"text": record["firstDraft"], "question": record["firstVote"]}
                else:
                    role = "summarizer" if turn == "revision" else turn
                    raw = {"text": record["after"][role], "question": record["votes"][role]}
                if panel:
                    raw["support"] = record["support"][turn]
                return json.dumps(raw, ensure_ascii=False)

        with TemporaryDirectory() as tmp:
            replay = run.run_checkpoint(visit, Recorded(), Path(tmp))
        if replay["version"] != data["prompts"][-1]:
            raise ValueError(f"Stage {n}: changed prompt version")
        if replay["outputs"] != record["after"] or next(requests, None) is not None:
            raise ValueError(f"Stage {n}: changed role messages")
        keys = ["generation", "priority", "shadow", "delivered", "plan", "questions",
                "input_hashes", "issues", "votes"]
        if panel:
            keys.extend(("support", "feedback"))
            if revised:
                keys.extend(("firstDraft", "firstVote"))
        for key in keys:
            if record[key] != replay.get(key):
                raise ValueError(f"Stage {n}: changed {key}")


def write_html(data, target):
    validate(data)
    name = "panel_review_template.html" if data["prompts"] == PANEL_PROMPTS else "consilium_review_template.html"
    template = Path(__file__).with_name(name).read_text(encoding="utf-8")
    if template.count("__REVIEW_DATA__") != 1:
        raise ValueError("Missing or repeated data placeholder")
    payload = _json(data).replace("<", "\\u003c")
    with target.open("x", encoding="utf-8") as file:
        file.write(template.replace("__REVIEW_DATA__", payload))


def _json(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False)


def _role_view(db):
    """Expose final per-role texts and their own evidence, including a revised secretary."""
    db.execute("""CREATE VIEW consilium_role AS
        SELECT stage, person_id, day, role,
               json_extract(before_roles, '$.' || role) AS before_text, after_text,
               json_extract(role_grades, '$.' || role) AS grade,
               json_extract(role_notes, '$.' || role) AS note,
               json_extract(role_votes, '$.' || role) AS vote,
               json_extract(support, '$.' || turn) AS support_ids,
               json_extract(input_hashes, '$.' || turn) AS input_hash
        FROM (
            SELECT r.*, j.key AS role, j.value AS after_text,
                   CASE WHEN j.key='summarizer' AND first_draft IS NOT NULL
                        THEN 'revision' ELSE j.key END AS turn
            FROM consilium_review r, json_each(r.after_roles) j
        )""")


def write_database(data, target):
    """Write to a fresh database only. Never open an existing patient database for writing."""
    validate(data)
    if target.exists():
        raise FileExistsError(target)
    panel = data["prompts"] == PANEL_PROMPTS
    extras = "" if not panel else """
        plan TEXT, previous_plan TEXT, before_delivered TEXT, expected TEXT, shadow INTEGER, flags TEXT,
        first_draft TEXT, first_vote INTEGER, first_grade TEXT, first_finding TEXT, feedback TEXT,
        role_notes TEXT, role_grades TEXT, clinical_record TEXT NOT NULL, support TEXT, input_hashes TEXT,"""
    with TemporaryDirectory(dir=target.parent) as tmp:
        path = Path(tmp) / "review.sqlite"
        with _archived_wording(data):
            counts = cohort.seed(path, include_draft=True, daily=True)
        with closing(sqlite3.connect(path)) as db, db:
            db.execute(f"""CREATE TABLE consilium_review (
                 stage INTEGER PRIMARY KEY, person_id TEXT, day INTEGER, priority TEXT, generation TEXT,
                 before_grade TEXT, after_grade TEXT, before_roles TEXT, after_roles TEXT,
                 before_review TEXT, after_review TEXT, delivered TEXT, role_votes TEXT,
                 questions TEXT, issues TEXT, {extras} UNIQUE(person_id, day))""")
            for row in data["rows"]:
                pid = "synthetic-" + row["id"]
                date, priority, response = db.execute(
                    "SELECT as_of, priority, response FROM cohort_checkpoint WHERE person_id=? AND day=?",
                    (pid, row["day"])).fetchone()
                if (date[:10], priority, json.loads(response)["summary"]) != (row["date"], row["priority"], row["plan"]):
                    raise ValueError(f"Invalid source at {row['n']}")
                values = [
                    row["n"], pid, row["day"], priority, row["generation"], row["beforeGrade"], row["afterGrade"],
                    _json(row["before"]), _json(row["after"]), row["finding"], row["afterFinding"],
                    row["delivered"], _json(row["votes"]), _json(row["questions"]), _json(row["issues"])]
                if panel:
                    values.extend((row["plan"], row.get("previousPlan"), row.get("beforeDelivered"),
                                   row["expected"], row["shadow"], _json(row["flags"]),
                                   row.get("firstDraft"), row.get("firstVote"), row.get("firstGrade"),
                                   row.get("firstFinding"), _json(row["feedback"]),
                                   _json(row["roleNotes"]), _json(row["roleGrades"]), _json(row["record"]),
                                   _json(row["support"]), _json(row["input_hashes"])))
                db.execute(f"INSERT INTO consilium_review VALUES ({','.join('?' for _ in values)})", values)
            counts["consilium_review"] = db.execute("SELECT COUNT(*) FROM consilium_review").fetchone()[0]
            if panel:
                db.execute("CREATE TABLE consilium_run (metadata TEXT NOT NULL)")
                db.execute("INSERT INTO consilium_run VALUES (?)", (_json({k: v for k, v in data.items() if k != "rows"}),))
                _role_view(db)
                counts["consilium_role"] = db.execute("SELECT COUNT(*) FROM consilium_role").fetchone()[0]
                if counts["consilium_role"] != len(data["rows"]) * len(run.ROLES):
                    raise ValueError("Incomplete SQLite role view")
            if db.execute("PRAGMA integrity_check").fetchone() != ("ok",) or db.execute("PRAGMA foreign_key_check").fetchall():
                raise ValueError("Invalid SQLite file")
        target.hardlink_to(path)
        print(counts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=ARCHIVE)
    parser.add_argument("--html", type=Path)
    parser.add_argument("--database", type=Path)
    parser.add_argument("--verify", action="store_true", help="Replay archived model messages without any model calls")
    args = parser.parse_args()
    data = json.loads(args.archive.read_text(encoding="utf-8"))
    validate(data)
    if args.verify:
        verify_replay(data)
    if args.html:
        write_html(data, args.html)
    if args.database:
        write_database(data, args.database)
    for key in ("beforeGrade", "afterGrade", "generation"):
        print(key, dict(Counter(r[key] for r in data["rows"])))
    if data["prompts"] == PANEL_PROMPTS:
        print("revisions", sum("firstDraft" in r for r in data["rows"]))
        for role in run.ROLES:
            print(role, dict(Counter(r["roleGrades"][role] for r in data["rows"])))


if __name__ == "__main__":
    main()
