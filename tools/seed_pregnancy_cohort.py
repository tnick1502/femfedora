"""Replay synthetic histories and publish a fresh, checked SQLite file.

python tools/seed_pregnancy_cohort.py /tmp/pregnancy.sqlite --include-draft
sqlite3 -header /tmp/pregnancy.sqlite \
  "SELECT person_id, as_of, ga_days, phase, priority, checked FROM cohort_checkpoint"

The last visit of every case uses AS_OF. Use the same clock to inspect snapshots
through Core. IDs are assigned by Core, so compare runs by person_id and as_of.
"""

import argparse
import json
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from tempfile import TemporaryDirectory

import yaml

ROOT = Path(__file__).resolve().parents[1]
if __name__ == "__main__":
    sys.path[:0] = [str(ROOT / "core"), str(ROOT)]

from pregnancy_core import Core, consilium, default_components, load_kb  # noqa: E402

CASES = ROOT / "core/golden/patient_cohort.yaml"
AS_OF = datetime(2026, 11, 3, 6, tzinfo=timezone.utc)
QUESTION = "Что на этой неделе?"


def review_record(app, overview, answer, question_zone, generation, risks):
    """Keep verbatim public texts separate from the interpretation of a synthetic visit."""
    return {
        "priority": app["zone"]["priority"], "summary": app["week_summary"],
        "consilium": overview, "question": answer, "question_zone": question_zone, "generation": generation,
        "reasons": [r["text"] for r in app["zone"]["reasons"]],
        "todo": [task.get("text") or task["title"] for task in app["todo"]],
        "risks": [f"{r['title']} — {r.get('category') or r['status']}" for r in risks],
    }


def _observations(episode, start, step, *, use_lmp):
    day = step["day"]
    records = list(step.get("observations", []))
    if use_lmp:
        records.append({"concept": "dating.lmp", "value": {"date": start.date().isoformat()}})
    if visit := step.get("visit"):
        records.append({"concept": "timeline.visit", "value": {"visit_id": visit, "booking": visit == "booking"}})
    if outcome := step.get("outcome"):
        records.append({"concept": "timeline.delivery", "value": {"delivery_id": outcome, "kind": outcome}})
    for code, value in step.get("facts", {}).items():
        records.append({"concept": "timeline.fact", "value": {"code": code, "value": value}})
    for result in step.get("results", []):
        result = dict(result)
        sampled = result.pop("sample_day", day)
        code = result["code"]
        ref = result.get("result_id", f"{code}-{sampled}")
        payload = {"result_id": ref, "performed": True, "confirmation": "confirmed", "quality": "valid", **result}
        if sampled < day:
            payload["reported_at"] = (start + timedelta(days=day)).isoformat()
        records.append({"concept": "timeline.result", "value": payload, "source_ref": ref, "sample_day": sampled,
                        "source": "lab" if code.startswith("lab.") else "doctor"})
    for index, record in enumerate(records):
        row = dict(record)
        if row["concept"].startswith("timeline."):
            row["value"] = {**episode, **row["value"]}
        observed = start + timedelta(days=row.pop("sample_day", day))
        yield {"observed_at": observed.isoformat(), "source": "doctor", "source_ref": f"{day}-{index}", **row}


def _check(core, pid, step, response):
    state = core.get_state(pid)
    calendar = state.timeline_v1_1
    app = core.get_patient_view(pid)
    zone = core.get_zone(pid)
    if not calendar or response["state_status"] != "fresh" or app["safety"]["assessment_status"] == "unavailable":
        raise ValueError("Недоступен расчёт состояния, календаря или базовых сигналов")
    if calendar.clinical_activation_approved or not app["calendar"]["preview"]:
        raise ValueError("Проверяемый календарь должен оставаться предварительным")
    if any(card.status == "COMPONENT_ERROR" for card in state.risks):
        raise ValueError("Ошибка расчёта компонента")
    if (zone.priority != app["zone"]["priority"] or calendar.scope != app["calendar"]["scope"]
            or [a.level for a in state.alerts] != [a["level"] for a in app["alerts"]]
            or state.meta.facts_seq != zone.snapshot.facts_seq):
        raise ValueError("Состояние, зона и приложение расходятся")
    if state.antenatal_closed and (app["week"] or app["calendar"]["positions"] or app["upcoming"]):
        raise ValueError("Антенатальный календарь продолжается после завершения эпизода")
    ctx = core.get_context(pid)
    overview = consilium.run(ctx, None)
    answer = consilium.run(ctx, None, question=QUESTION)
    for decision in (overview, answer):
        if (decision["zone"]["priority"] != zone.priority or not app["week_summary"]
                or decision["outputs"]["summarizer"] != app["week_summary"]):
            raise ValueError("Сводка и маршрут консилиума расходятся с приложением")
        if state.urgent() and (decision["generation"] != "clinical_template"
                              or not app["week_summary"].startswith(state.urgent()[0].text)
                              or any(not task["id"].startswith("urgent:") for task in app["todo"])):
            raise ValueError("Срочный маршрут прерван плановыми рекомендациями")
    actual = {
        "ga_days": calendar.ga_days, "scope": calendar.scope, "phase": calendar.phase,
        "dating": state.dating.method, "edd": state.dating.edd,
        "week": app["week"]["label"] if app["week"] else None, "priority": zone.priority,
        "alerts": sorted(a.rule_id for a in state.alerts),
        "pending": sorted(p.rule_id for p in state.pending_checks),
        "followups": sorted(a.rule_id for a in state.safety_followups),
        "rejected": [r["source_ref"] for r in response["rejected"]],
        "corrected": response["corrected"], "duplicates": response["duplicates"], "hb": state.value("lab.hb"),
    }
    actual.update({card.component_id: card.category or card.status for card in state.visible_risks()})
    actual.update({action: True for action in calendar.required_action_ids})
    for position in calendar.positions:
        actual.update({action: True for action in position.required_action_ids})
    expected = {"ga_days": step["day"], "scope": "antenatal", "alerts": [], "pending": [],
                "rejected": [], "corrected": 0, "duplicates": 0, **step["expect"]}
    checked = {}
    for key, wanted in expected.items():
        if key.startswith("calc.") and not core.kb.allow_draft and key not in core.kb.calculators:
            if key in actual:
                raise ValueError(f"Черновой калькулятор {key} попал в базовый режим")
            continue
        if key.startswith(("kr288.", "ru.")):
            item, _, field = key.partition("/")
            values = [getattr(p, field or "fulfillment") for p in calendar.positions if p.item_id == item]
            actual[key] = values[0] if len(values) == 1 else values
        if key not in actual or actual[key] != wanted:
            raise ValueError(f"{key} — ожидалось {wanted!r}, получено {actual.get(key, 'нет данных')!r}")
        checked[key] = actual[key]
    actual["response"] = review_record(app, overview["outputs"]["summarizer"], answer["outputs"]["summarizer"],
                                       answer["zone"]["priority"], answer["generation"],
                                       [card.model_dump() for card in state.visible_risks()])
    actual["context_md"] = ctx["context_md"]
    return actual, checked


def _replay(path, cases, include_draft, *, daily=False, on_checkpoint=None, on_experts=None, on_day=None,
            component_factory=None):
    kb = load_kb(ROOT / "core/knowledge", allow_draft=include_draft)
    now = AS_OF
    core = Core(f"sqlite:///{path}", kb, (component_factory or default_components)(kb), clock=lambda: now)
    try:
        core.db.q("""CREATE TABLE cohort_checkpoint (
            person_id TEXT, title TEXT, pregnancy_id TEXT REFERENCES pregnancy(id), as_of TEXT,
            ga_days INTEGER, phase TEXT, priority TEXT, checked TEXT, include_draft INTEGER,
            day INTEGER, response TEXT NOT NULL, context_md TEXT NOT NULL,
            PRIMARY KEY (person_id, as_of))""")
        if daily:
            core.db.q("""CREATE TABLE cohort_day (
                person_id TEXT, day INTEGER, as_of TEXT, checkpoint INTEGER, priority TEXT, summary TEXT,
                PRIMARY KEY (person_id, day))""")
        for case in cases:
            subject = f"synthetic-{case['id']}"
            steps = case["steps"]
            days = [step["day"] for step in steps]
            if days != sorted(set(days)):
                raise ValueError(f"{subject} — контрольные точки должны идти по порядку")
            start = AS_OF - timedelta(days=days[-1])
            now = start + timedelta(days=days[0])
            pid = core.create_pregnancy(subject)
            episode = {"subject_id": subject, "episode_id": pid}
            for index, step in enumerate(steps):
                now = start + timedelta(days=step["day"])
                rows = _observations(episode, start, step, use_lmp=index == 0 and not case.get("undated"))
                response = core.ingest(pid, list(rows))
                try:
                    actual, checked = _check(core, pid, step, response)
                except ValueError as exc:
                    raise ValueError(f"{subject}, {now.date()} — {exc}. {response['rejected']}") from exc
                if on_checkpoint:
                    on_checkpoint(case, step, core.get_context(pid), actual["response"])
                if on_experts:
                    on_experts(case, step, core, pid, actual["response"])
                core.db.q("INSERT INTO cohort_checkpoint VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                          (subject, case["title"], pid, now.isoformat(), actual["ga_days"], actual["phase"],
                           actual["priority"], json.dumps(checked, ensure_ascii=False), int(include_draft), step["day"],
                           json.dumps(actual["response"], ensure_ascii=False), actual["context_md"]))
                if daily:
                    # Read only. No synthetic visits or repeated observations between checkpoints.
                    stop = days[index + 1] if index + 1 < len(days) else step["day"] + 1
                    for day in range(step["day"], stop):
                        now = start + timedelta(days=day)
                        app = core.get_patient_view(pid)
                        ctx = core.get_context(pid)
                        for question in (None, QUESTION):
                            decision = consilium.run(ctx, None, question=question)
                            if (app["calendar"]["scope"] == "unavailable"
                                    or app["safety"]["assessment_status"] == "unavailable"
                                    or app["calendar"]["as_of_date"] != now.date().isoformat()
                                    or decision["outputs"]["summarizer"] != app["week_summary"]
                                    or decision["zone"]["priority"] != app["zone"]["priority"]):
                                raise ValueError(f"{subject}, {now.date()} — неполный или несогласованный ответ")
                        core.db.q("INSERT INTO cohort_day VALUES (?,?,?,?,?,?)",
                                  (subject, day, now.isoformat(), int(day == step["day"]),
                                   app["zone"]["priority"], app["week_summary"]))
                        if on_day:
                            on_day(case, day, core, pid)
        # A standalone read-only export must open without writable WAL/SHM sidecars.
        core.db.q("PRAGMA journal_mode=DELETE")
        if core.db.q("PRAGMA integrity_check") != [{"integrity_check": "ok"}] or core.db.q("PRAGMA foreign_key_check"):
            raise ValueError("Нарушена целостность тестовой базы")
        tables = ["pregnancy", "observation", "cohort_checkpoint"]
        if daily:
            tables.append("cohort_day")
        return {name: core.db.q(f"SELECT COUNT(*) AS n FROM {name}")[0]["n"] for name in tables}
    finally:
        core.db.close()


def seed(path: Path, *, include_draft=False, daily=False):
    """Only publish a new file after the last check succeeds and SQLite closes its WAL."""
    if path.exists():
        raise FileExistsError(path)
    cases = yaml.safe_load(CASES.read_text(encoding="utf-8"))["cases"]
    with TemporaryDirectory(dir=path.parent) as tmp:
        database = Path(tmp) / "synthetic.sqlite"
        counts = _replay(database, cases, include_draft, daily=daily)
        path.hardlink_to(database)  # Atomic, fails if another writer created this path.
    return counts


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Синтетические истории беременности с проверкой на каждом этапе")
    parser.add_argument("database", type=Path, help="Путь к новому локальному файлу SQLite")
    parser.add_argument("--include-draft", action="store_true", help="Проверить также черновые калькуляторы")
    parser.add_argument("--daily", action="store_true", help="Сохранить ответы также в дни между срезами")
    args = parser.parse_args()
    try:
        print(seed(args.database, include_draft=args.include_draft, daily=args.daily))
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
