"""Reopen the synthetic SQLite file and verify public projections and journal history."""

import json
import sqlite3
from contextlib import closing

import pytest
from fastapi.testclient import TestClient

from pregnancy_core import Core, default_components, load_kb
from pregnancy_core.api import create_app
from tools import seed_pregnancy_cohort as cohort


@pytest.mark.parametrize("include_draft", [False, True], ids=["baseline", "with-calculators"])
def test_cohort_replays_and_survives_reload(tmp_path, include_draft):
    database = tmp_path / "synthetic.sqlite"
    counts = cohort.seed(database, include_draft=include_draft)
    with closing(sqlite3.connect(database.as_uri() + "?mode=ro", uri=True)) as exported:
        assert exported.execute("PRAGMA journal_mode").fetchone() == ("delete",)
        assert exported.execute("PRAGMA integrity_check").fetchone() == ("ok",)
    kb = load_kb(cohort.ROOT / "core/knowledge", allow_draft=include_draft)
    core = Core(f"sqlite:///{database}", kb, default_components(kb), clock=lambda: cohort.AS_OF)
    with closing(core.db), TestClient(create_app(core, api_keys={"clinical": ["doctor"]}),
                                      headers={"X-Api-Key": "clinical"}) as api:
        rows = core.db.q("SELECT * FROM cohort_checkpoint WHERE as_of = ?", (cohort.AS_OF.isoformat(),))
        assert len(rows) == counts["pregnancy"] >= 16
        assert counts["cohort_checkpoint"] >= 54 and counts["observation"] >= 144
        assert not core.db.q("PRAGMA foreign_key_check")
        for row in rows:
            pid = row["pregnancy_id"]
            state = api.get(f"/v2/episodes/{pid}/state").json()
            app = api.get(f"/v1/pregnancies/{pid}/patient").json()
            assert state["subject_id"] == row["person_id"]
            assert state["ga_days"] == row["ga_days"] and state["phase"] == row["phase"]
            assert app["zone"]["priority"] == row["priority"]
            assert app["zone"]["snapshot"]["facts_seq"] == state["facts_seq"]
            assert sorted(a["rule_id"] for a in state["alerts"]) == json.loads(row["checked"])["alerts"]
            if row["person_id"] == "synthetic-hypertension":
                assert core.get_state(pid).value("derived.bmi_at_booking") == pytest.approx(68 / 1.65**2)
            if row["person_id"] == "synthetic-early-glucose":
                assert "clinical_data_missing" not in {r["code"] for r in app["zone"]["reasons"]}
                assert "review_elevated_fasting_glucose" in {r.get("ref") for r in app["zone"]["reasons"]}
            if row["priority"] in ("urgent", "emergency"):
                decision = api.post(f"/v1/pregnancies/{pid}/consilium", json={"question": "Что на этой неделе?"})
                assert decision.json()["generation"] == "clinical_template"
            if row["phase"] != "antenatal":
                assert app["week"] is None and not app["upcoming"]
        assert not core.db.q("SELECT id FROM observation WHERE source_ref = 'wrong-unit'")
        correction, = core.db.q("SELECT value, history FROM observation WHERE source_ref = 'sample-a'")
        assert json.loads(correction["value"])["value"] == 125
        assert json.loads(correction["history"])[0]["value"]["value"] == 65
        delayed, = core.db.q("SELECT checked FROM cohort_checkpoint WHERE person_id = 'synthetic-delayed-ogtt' "
                             "AND ga_days = 198")
        checks = json.loads(delayed["checked"])
        if include_draft:
            assert checks["calc.ogtt_who"] == "gdm_criteria"
        else:
            assert "calc.ogtt_who" not in checks


def test_seed_never_replaces_existing_file(tmp_path):
    existing = tmp_path / "existing.sqlite"
    existing.write_bytes(b"untouched")
    with pytest.raises(FileExistsError):
        cohort.seed(existing)
    assert existing.read_bytes() == b"untouched"


def test_incorrect_expectation_prevents_publishing(tmp_path, monkeypatch):
    example = tmp_path / "case.yaml"
    example.write_text("cases: [{id: wrong, title: test, steps: [{day: 140, expect: {week: '99+0'}}]}]")
    monkeypatch.setattr(cohort, "CASES", example)
    output = tmp_path / "failed.sqlite"
    with pytest.raises(ValueError, match="synthetic-wrong.*week"):
        cohort.seed(output)
    assert not output.exists()


def test_every_checkpoint_over_authenticated_http_and_before_after_report(tmp_path, monkeypatch):
    """Call the public API at each historical cutoff, before later results can arrive."""
    from contextlib import ExitStack
    from tools import build_pregnancy_review as review

    original = cohort._check
    seen = []
    clients = {}

    def check(core, pid, step, response):
        if core not in clients:
            # Requests are serial. Share the replay connection so a TestClient
            # worker cannot keep a second WAL reader open when the file is sealed.
            connection = core.db._conn()
            monkeypatch.setattr(core.db, "_conn", lambda: connection)
            clients[core] = stack.enter_context(TestClient(
                create_app(core, api_keys={"clinical": ["doctor"]}), headers={"X-Api-Key": "clinical"}))
        api = clients[core]
        actual, checked = original(core, pid, step, response)
        saved = actual["response"]
        state = api.get(f"/v2/episodes/{pid}/state").raise_for_status().json()
        app = api.get(f"/v1/pregnancies/{pid}/patient").raise_for_status().json()
        assert state["facts_seq"] == app["zone"]["snapshot"]["facts_seq"]
        assert app["week_summary"] == saved["summary"]
        assert app["zone"]["priority"] == step["expect"]["priority"]
        for body, key in (({}, "consilium"), ({"question": cohort.QUESTION}, "question")):
            out = api.post(f"/v1/pregnancies/{pid}/consilium", json=body).raise_for_status().json()
            assert out["generation"] == saved["generation"]
            assert out["zone"]["priority"] == saved["priority"]
            assert out["outputs"]["summarizer"] == saved[key]
            assert out["zone"]["snapshot"]["facts_seq"] == state["facts_seq"]
        seen.append((core.kb.allow_draft, state["subject_id"], step["day"]))
        return actual, checked

    monkeypatch.setattr(cohort, "_check", check)
    base, draft, html = [tmp_path / p for p in ("base.sqlite", "draft.sqlite", "review.html")]
    with ExitStack() as stack:
        cohort.seed(base)
        cohort.seed(draft, include_draft=True)
    assert len(set(seen)) == len(seen) == 108
    assert review.build(base, draft, html) == 54
    data = html.read_text(encoding="utf-8").split('<script id="review-data" type="application/json">')[1]
    rows = json.loads(data.split("</script>")[0])["rows"]
    assert len({r["id"] for r in rows}) == 16
    old_gaps, earlier_green, urgent = [], [], []
    for row in rows:
        prior, new = row["before"], row["after"]
        assert new["base"]["priority"] == new["draft"]["priority"]
        if prior["base"]["priority"] == "review" and prior["draft"]["priority"] == "none":
            old_gaps.append(row["n"])
            assert new["base"]["priority"] == "none"
        if prior["base"]["priority"] == "none" and new["base"]["priority"] != "none":
            earlier_green.append(row["n"])
        if prior["base"]["priority"] in ("urgent", "emergency"):
            urgent.append(row["n"])
            assert new["base"]["priority"] == prior["base"]["priority"]
    assert old_gaps == [*range(2, 13), 20, 21]
    assert earlier_green == [13, 14, 40, 41]
    assert len(urgent) == 11
    assert [r["n"] for r in rows if r["after"]["base"]["summary"] != r["after"]["draft"]["summary"]] == [44]
    assert "10,0" in rows[16]["after"]["base"]["question"]
    assert "ПГТТ" not in rows[18]["after"]["base"]["question"]
    assert "27+6" in rows[20]["after"]["base"]["question"]
    assert "28+4" in rows[21]["after"]["base"]["question"]
    assert "42 дня" in rows[43]["after"]["base"]["question"]
    assert "стрептококк" in rows[41]["after"]["base"]["question"].lower()
    assert "требует оценки специалиста" not in " ".join(r["after"]["base"]["question"] for r in rows)
    with pytest.raises(ValueError):
        review.review_rows(draft, base)


def test_daily_replay_keeps_date_of_high_fasting_sample_until_clinician_update(tmp_path, monkeypatch):
    example = tmp_path / "short.yaml"
    example.write_text("""cases:
- id: early
  title: Динамика
  steps:
  - day: 70
    results:
    - code: lab.glucose_fasting_venous
      unit: mmol/L
      value: 7.1
      metadata: {fasting_confirmed: true, specimen_type: venous_plasma}
    expect: {priority: review}
  - day: 73
    facts: {dx.carb_metabolism_disorder: true}
    expect: {priority: review}
""", encoding="utf-8")
    monkeypatch.setattr(cohort, "CASES", example)
    path = tmp_path / "daily.sqlite"
    counts = cohort.seed(path, daily=True)
    assert counts["cohort_day"] == 4 and counts["cohort_checkpoint"] == 2
    with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as db:
        rows = db.execute("SELECT checkpoint, summary FROM cohort_day ORDER BY day").fetchall()
    assert [flag for flag, text in rows] == [1, 0, 0, 1]
    assert "Свяжитесь с врачом сегодня" in rows[0][1]
    for _, text in rows[1:3]:
        assert "на сроке 10+0" in text and "Если врач ещё не оценил" in text
    assert "индивидуальный план" in rows[3][1] and "7,1" not in rows[3][1]
