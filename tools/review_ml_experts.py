"""Reproduce the two shadow experts on synthetic cases only. No external API or patient DB."""

import argparse
from collections import Counter
from contextlib import closing
from hashlib import sha256
import json
from pathlib import Path
import sqlite3
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
if __name__ == "__main__":
    sys.path[:0] = [str(ROOT / "core"), str(ROOT)]

from pregnancy_core import HDPHistory, PretermWoman, consilium, default_components  # noqa: E402
from pregnancy_core.core import VERSION  # noqa: E402
from pregnancy_core.panel_prompt import coverage_feedback  # noqa: E402
from src.inference.cdc_weights import DIGESTS, FILENAMES, checked_bytes  # noqa: E402
from tools import run_consilium_cohort as panel, seed_pregnancy_cohort as cohort  # noqa: E402
from tools.ml_cohort_history import enriched_cases  # noqa: E402

HISTORY = {
    "derived.age_at_edd": "Возраст на ПДР, лет", "derived.bmi_pre": "ИМТ до беременности",
    "person.height_cm": "Рост, см", "pregnancy.weight_pre_kg": "Вес до беременности, кг",
    "pregnancy.plurality": "Число плодов", "derived.dating_confidence": "Уверенность в датировке",
    "anamnesis.previous_live_births": "Предыдущие живорождения",
    "anamnesis.previous_terminations": "Другие исходы предыдущих беременностей",
    "anamnesis.prev_preterm_birth": "Преждевременные роды в анамнезе",
    "anamnesis.previous_cesarean": "Кесарево сечение в анамнезе",
    "anamnesis.chronic_hypertension": "Хроническая гипертензия",
    "anamnesis.pregestational_diabetes": "Диабет до беременности",
    "pregnancy.cigarettes_per_day_pre": "Сигарет в день до беременности",
}


def _display(value):
    if type(value) is bool:
        return "Да" if value else "Нет"
    if type(value) is float:
        return f"{value:.2f}".rstrip("0").rstrip(".").replace(".", ",")
    return {None: None, "high": "Высокая", "low": "Низкая", "unknown": None}.get(value, str(value))


def encode(data):
    return json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def verify_round(visit, saved):
    """Match every captured generation to the current prompt, roles and ML inputs."""
    turns = iter((*panel.ROLES, "revision") if "firstDraft" in saved else panel.ROLES)

    class Recorded:
        model = saved["model"]

        def complete(self, blocks):
            turn = next(turns)
            role = "summarizer" if turn == "revision" else turn
            first = turn == "summarizer" and "firstDraft" in saved
            return encode({"text": saved["firstDraft"] if first else saved["outputs"][role],
                           "question": saved["firstVote"] if first else saved["votes"][role],
                           "support": saved["support"][turn]})

    with TemporaryDirectory() as tmp:
        result = panel.run_checkpoint(visit, Recorded(), Path(tmp))
    if result != saved or next(turns, None) is not None or saved["delivered"] != visit["reference"]["summary"]:
        raise ValueError(f"Stale model answers or changed plan at checkpoint {visit['n']}")


def verify_control(db_path):
    """Same histories, calendar and rules, but no model scores available."""
    def control(kb):
        return default_components(kb, preterm_predict=lambda _: {
            "input_contract_version": PretermWoman.CONTRACT, "status": "MODEL_UNAVAILABLE"},
            hdp_predict=lambda _: {"input_contract_version": HDPHistory.CONTRACT, "status": "MODEL_UNAVAILABLE"})

    def plans(path):
        with closing(sqlite3.connect(path)) as db:
            return db.execute("SELECT * FROM cohort_day ORDER BY person_id, day").fetchall()

    with TemporaryDirectory() as tmp:
        reference = Path(tmp) / "control.sqlite"
        cohort._replay(reference, enriched_cases(), True, daily=True, component_factory=control)
        actual = plans(db_path)
        if actual != plans(reference):
            raise ValueError("A daily plan or priority changed with ML scores enabled")
        return len(actual)


def replay(db_path, transcript=None):
    for name in FILENAMES.values():
        checked_bytes(name)
    stats = json.loads((ROOT / "models/registry/ptb-hdp-temporal-audit-2024.json").read_text())
    if stats["model_files"] != {k: DIGESTS[k] for k in (*FILENAMES.values(), "preterm_woman/profile.json")}:
        raise ValueError("Temporal audit does not match the model artifacts")
    stages = json.loads((ROOT / "core/golden/consilium_review_1_1_6.json").read_text(encoding="utf-8"))["rows"]
    # Isolate the effect of history from clinical wording/rule changes between releases.
    original = panel.checkpoints(ml=False)
    rows, days, previous = [], [], {}

    def on_checkpoint(case, step, core, pid, answer):
        i = len(rows)
        old = original[i]["reference"]
        state = core.get_state(pid, include_experts=False)
        ctx = core.get_context(pid)
        experts = core.get_expert_panel(pid)
        research = consilium.research_context(ctx, experts)
        if ((stages[i]["id"], stages[i]["day"], stages[i]["date"]) != (case["id"], step["day"], experts["as_of_date"])
                or (original[i]["id"], original[i]["day"]) != (case["id"], step["day"])
                or core.get_patient_view(pid)["week_summary"] != answer["summary"]
                or core.get_zone(pid).priority != answer["priority"]):
            raise ValueError(f"Snapshot mismatch at {i + 1}")
        row = dict(n=i + 1, id=case["id"], day=step["day"], title=case["title"], stage=stages[i]["stage"],
                   date=experts["as_of_date"], phase=state.timeline_v1_1.phase, priority=answer["priority"],
                   previous_priority=old["priority"], plan=answer["summary"], previous_plan=old["summary"],
                   history={title: _display(state.value(key)) for key, title in HISTORY.items()},
                   changed=old["summary"] != answer["summary"], experts=experts["experts"])
        if transcript is not None:
            saved = transcript(i + 1)
            verify_round(dict(n=i + 1, id=case["id"], day=step["day"], ctx=research,
                              reference=answer, last=previous.get(case["id"])), saved)
            row["consilium"] = saved
            row["review_flags"] = coverage_feedback(saved["record"], saved["outputs"]["summarizer"],
                                                    None, research=True)
        previous[case["id"]] = ctx["section_hashes"]
        rows.append(row)

    def on_day(case, day, core, pid):
        current = core.get_expert_panel(pid)
        if rows[-1]["day"] == day and rows[-1]["experts"] != current["experts"]:
            raise ValueError("Non-reproducible checkpoint")
        for card in current["experts"]:
            if (card["mode"] != "SHADOW" or card["status"] not in
                    {"OK", "MANUAL_REVIEW", "NOT_APPLICABLE", "INSUFFICIENT_DATA"}):
                raise ValueError(f"{case['id']}, day {day}: {card['component_id']} {card['status']}")
            if (card["status"] == "OK") != (card["value"] is not None):
                raise ValueError("Missing or fabricated score")
            days.append(("synthetic-" + case["id"], day, card["component_id"], card["status"],
                         card["value"], encode(card)))

    counts = cohort._replay(db_path, enriched_cases(), True, daily=True,
                            on_experts=on_checkpoint, on_day=on_day)
    if (len(rows) != len(original) or len(rows) != len(stages) or counts["cohort_day"] != 942
            or len(days) != 2 * counts["cohort_day"]):
        raise ValueError("Incomplete coverage")
    with closing(sqlite3.connect(db_path)) as db:
        db.execute("PRAGMA foreign_keys=ON")
        db.executescript("""
            CREATE TABLE ml_day(person_id TEXT, day INTEGER, expert TEXT, status TEXT, probability REAL,
                card TEXT NOT NULL, PRIMARY KEY(person_id, day, expert),
                FOREIGN KEY(person_id, day) REFERENCES cohort_day(person_id, day));
            CREATE TABLE ml_review(n INTEGER PRIMARY KEY, person_id TEXT, day INTEGER, history TEXT,
                reviewed TEXT NOT NULL, FOREIGN KEY(person_id, day) REFERENCES cohort_day(person_id, day));
            CREATE VIEW ml_checkpoint AS SELECT n,d.* FROM ml_review r JOIN ml_day d USING(person_id, day);
        """)
        db.executemany("INSERT INTO ml_day VALUES (?,?,?,?,?,?)", days)
        db.executemany("INSERT INTO ml_review VALUES (?,?,?,?,?)",
                       [(r["n"], "synthetic-" + r["id"], r["day"], encode(r["history"]), encode(r)) for r in rows])
        if db.execute("PRAGMA integrity_check").fetchone() != ("ok",) or db.execute("PRAGMA foreign_key_check").fetchall():
            raise ValueError("SQLite integrity check failed")
        db.commit()
    print(counts, "ML days", Counter((d[2], d[3]) for d in days))
    paired_days = verify_control(db_path)
    print("Paired days with identical plans and priority", paired_days)
    return {"version": VERSION, "paired_days": paired_days, "temporal": stats,
            "weights": {k: DIGESTS[v] for k, v in FILENAMES.items()},
            "rows": rows, "counts": counts}


def render_report(result):
    """Keep the original transcript intact. Apply review notes only to its exact digest."""
    audit = json.loads((ROOT / "core/golden/ml_panel_review_1_1_8.json").read_text(encoding="utf-8"))
    digest = sha256(json.dumps(result, indent=2, ensure_ascii=False).encode()).hexdigest()
    notes = audit["notes"] if digest == audit["archive_sha256"] else {}
    template = Path(__file__).with_name("ml_experts_template.html").read_text(encoding="utf-8")
    if template.count("__ML_DATA__") != 1 or template.count("__ML_NOTES__") != 1:
        raise ValueError("Missing or repeated report placeholder")
    return (template.replace("__ML_NOTES__", encode(notes).replace("<", "\\u003c"))
            .replace("__ML_DATA__", encode(result).replace("<", "\\u003c")))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="New output directory")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--rounds", type=Path, help="Output directory from run_consilium_cohort.py --ml")
    source.add_argument("--archive", type=Path, help="Recheck saved report without calling the LLM")
    args = parser.parse_args()
    args.directory.mkdir(exist_ok=False, parents=True)
    transcript = None
    if args.rounds:
        def transcript(n):
            return json.loads((args.rounds / f"{n:02d}.json").read_text(encoding="utf-8"))
    elif args.archive:
        archive = json.loads(args.archive.read_text(encoding="utf-8"))
        if "consilium" in archive["rows"][0]:
            def transcript(n):
                return archive["rows"][n - 1]["consilium"]

    with TemporaryDirectory(dir=args.directory) as tmp:
        db_path = Path(tmp) / "experts.sqlite"
        result = replay(db_path, transcript)
        if args.archive and archive != result:
            raise ValueError("Archive differs from replay")
        (args.directory / "experts.html").write_text(render_report(result), encoding="utf-8")
        (args.directory / "experts.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
        (args.directory / db_path.name).hardlink_to(db_path)
    rows = result["rows"]
    print("Checkpoints", Counter((c["component_id"], c["status"]) for r in rows for c in r["experts"]))
    print("Changed priority", [r["n"] for r in rows if r["priority"] != r["previous_priority"]])
    print("Changed plan", [r["n"] for r in rows if r["changed"]])
    if transcript:
        print("LLM turns", sum(len(r["consilium"]["input_hashes"]) for r in rows))
        print("Drafts to review", [r["n"] for r in rows if r["review_flags"] or r["consilium"]["issues"]])


if __name__ == "__main__":
    main()
