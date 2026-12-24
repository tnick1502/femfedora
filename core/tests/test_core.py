import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest
from conftest import KB, ROOT, card, db_url, new_pregnancy, obs
from fastapi.testclient import TestClient

from pregnancy_core import Core, KBError, PregnancyState, default_components, load_kb
from pregnancy_core import consilium as cons
from pregnancy_core.api import create_app
from pregnancy_core.core import MIGRATIONS


def tl(core, pid):
    return {e.id: e for e in core.get_state(pid, legacy=True).timeline}


# ---------------------------------------------------------------- кэш и тип состояния

def test_state_is_cached_until_new_fact_or_new_day(env):
    core, clock, _ = env
    pid = new_pregnancy(core, clock)
    assert core.get_context(pid)["meta"]["rebuilt"] is False          # собрано при записи
    clock.advance(hours=10)
    assert core.get_context(pid)["meta"]["rebuilt"] is False          # тот же день
    clock.advance(hours=6)
    assert core.get_context(pid)["meta"]["rebuilt"] is True
    s = core.get_state(pid)
    assert isinstance(s, PregnancyState) and s.week.label == "24+0"
    assert PregnancyState.model_validate_json(s.model_dump_json()) == s


# ---------------------------------------------------------------- приём фактов

def test_units_are_converted_or_rejected(env):
    core, clock, _ = env
    pid = new_pregnancy(core, clock)
    r = core.ingest(pid, [obs("lab.hb", 11.2, clock, "lab-1", unit="g/dL"), obs("weight", 154, clock, "w-lb", unit="lb"),
                          obs("weight", 70, clock, "w-none", unit=None), obs("weight", 70, clock, "w-st", unit="st"),
                          obs("bp", {"sys": 400, "dia": 80}, clock, "bp-x")])
    assert r["accepted"] == 2 and len(r["rejected"]) == 3
    s = core.get_state(pid)
    assert s.value("lab.hb") == 112.0 and s.value("weight") == pytest.approx(69.85, abs=0.01)


def test_resend_is_duplicate_new_value_is_correction_and_retraction_works(env):
    core, clock, _ = env
    pid = new_pregnancy(core, clock)
    core.ingest(pid, [obs("lab.hb", 105, clock, "lab-1")])
    assert core.ingest(pid, [obs("lab.hb", 105, clock, "lab-1")])["duplicates"] == 1
    assert core.ingest(pid, [obs("lab.hb", 98, clock, "lab-1")])["corrected"] == 1        # лаборатория исправила
    assert core.get_state(pid).value("lab.hb") == 98
    core.ingest(pid, [obs("lab.hb", None, clock, "lab-1", status="entered_in_error")])
    assert core.get_state(pid).value("lab.hb") is None
    assert core.ingest(pid, [obs("weight", 70, clock, "lab-1")])["rejected"]              # ref занят другим концептом


def test_calculation_bug_never_loses_facts(env, monkeypatch):
    core, clock, _ = env
    pid = new_pregnancy(core, clock)
    import pregnancy_core.core as m
    real = m.build_state
    monkeypatch.setattr(m, "build_state", lambda *a, **k: 1 / 0)
    r = core.ingest(pid, [obs("bp", {"sys": 170, "dia": 112}, clock, "bp-2")])
    assert (r["accepted"], r["state_status"]) == (1, "stale")
    monkeypatch.setattr(m, "build_state", real)
    assert "rf.bp_severe" in {a.rule_id for a in core.get_state(pid).alerts}


def test_broken_component_breaks_only_its_card(env):
    core, clock, _ = env
    pid = new_pregnancy(core, clock)
    next(c for c in core.components if c.id == "calc.weight_gain").compute = lambda v, ctx: 1 / 0
    r = core.ingest(pid, [obs("weight", 70, clock, "w-2"), obs("bp", {"sys": 170, "dia": 112}, clock, "bp-2")])
    assert r["state_status"] == "fresh" and "rf.bp_severe" in {a["rule_id"] for a in r["alerts"]}
    assert card(core, pid, "calc.weight_gain").status == "COMPONENT_ERROR"


# ---------------------------------------------------------------- таймлайн: что есть и чего нет

def test_week_shows_what_is_present_and_missing(env):
    core, clock, _ = env
    pid = new_pregnancy(core, clock)                                     # 23+6, анкета заполнена
    s = core.get_state(pid, legacy=True)
    assert (s.week.week, s.week.trimester) == (23, 2) and "w20-36" in s.week.periods
    assert {e.check_id for e in s.have()} == {"dating", "anamnesis", "body"}
    assert {e.check_id for e in s.missing()} == {"blood_group", "bp_week", "weight_2weeks", "wellbeing_week"}
    assert {e.check_id for e in s.overdue()} == {"first_visit_labs", "hb", "t1_screening", "t2_ultrasound"}
    assert [e.id for e in s.upcoming()] == ["ogtt@w24-28"]
    core.ingest(pid, [obs("bp", {"sys": 118, "dia": 76}, clock, "bp-1"), obs("wellbeing.checkin", {"mood": 4}, clock, "wb-1")])
    assert {e.check_id for e in core.get_state(pid, legacy=True).missing()} == {"blood_group", "weight_2weeks"}
    clock.advance(days=8)                                               # «за неделю» устарело
    assert {"bp_week", "wellbeing_week"} <= {e.check_id for e in core.get_state(pid, legacy=True).missing()}


def test_same_check_attached_several_times(env):
    core, clock, _ = env
    pid = new_pregnancy(core, clock)
    core.ingest(pid, [obs("lab.hb", 118, clock, "hb-19w", hours_ago=24 * 34)])   # ~19 нед.
    t = tl(core, pid)
    assert (t["hb@booking"].status, t["hb@w18-20"].status, t["hb@w28-30"].status) == ("overdue", "present", "planned")


def test_late_result_closes_the_overdue_window_once(env):
    core, clock, _ = env
    pid = new_pregnancy(core, clock)
    core.ingest(pid, [obs("lab.hb", 118, clock, "hb-23w")])                   # 23 нед.: окно 18–20 прошло
    t = tl(core, pid)
    assert (t["hb@w18-20"].status, t["hb@w18-20"].late, t["hb@booking"].status) == ("present", True, "overdue")
    assert t["hb@w28-30"].status == "planned"                                # один факт закрывает одно окно


def test_deferred_until_date(env):
    core, clock, _ = env
    pid = new_pregnancy(core, clock)
    core.ingest(pid, [obs("careplan.action", {"item": "t2_ultrasound@w18-20", "action": "deferred",
                                              "until": "2026-11-10", "reason": "запись"}, clock, "a-1", source="doctor")])
    assert tl(core, pid)["t2_ultrasound@w18-20"].status == "deferred"
    assert "t2_ultrasound" not in {t.id for t in core.get_state(pid).todo}
    clock.advance(days=8)                                                    # срок переноса прошёл
    assert tl(core, pid)["t2_ultrasound@w18-20"].status == "overdue"


def test_conditions_and_needs_info_and_decline(env):
    core, clock, _ = env
    pid = new_pregnancy(core, clock)
    assert tl(core, pid)["rh_antibodies@w27-28"].status == "needs_info"
    task = next(t for t in core.get_state(pid, legacy=True).todo if t.id == "blood_group")
    assert "условие: Антирезусные антитела" in task.why
    core.ingest(pid, [obs("person.rh", "positive", clock, "q-rh")])
    assert tl(core, pid)["rh_antibodies@w27-28"].status == "not_applicable"
    for code, value in (("episode.profile", "normal_singleton"), ("pathway.ogtt_eligible", True)):
        core.ingest(pid, [obs("timeline.fact", {"subject_id": "woman-1", "episode_id": pid, "code": code,
                                               "value": value}, clock, code, source="doctor")])
    cursor = core.outbox(pid)[-1]["id"]
    clock.advance(days=2)
    assert core.tick() == 1
    ogtt = next(e for e in core.outbox(pid, cursor) if ":kr288.ogtt:" in e.get("item_id", ""))
    assert (ogtt["kind"], ogtt["from"], ogtt["to"]) == ("timeline.status", "planned", "missing")
    core.ingest(pid, [obs("careplan.action", {"item": "ogtt@w24-28", "action": "declined", "reason": "отказ"}, clock, "a-1",
                          source="doctor")])
    assert next(e for e in core.get_state(pid).timeline if e.check_id == "kr288.ogtt").status == "declined"


def test_clinician_custom_item(env):
    core, clock, _ = env
    pid = new_pregnancy(core, clock)
    core.ingest(pid, [obs("careplan.custom", {"id": "hb_repeat", "title": "Повторить гемоглобин", "from": 23, "to": 25,
                                              "satisfied_by": "lab.hb"}, clock, "doc-1", source="doctor")])
    assert tl(core, pid)["hb_repeat@custom"].status == "missing"


# ---------------------------------------------------------------- риски недели и по запросу

def test_risks_follow_timeline_and_can_be_called_on_demand(env):
    core, clock, _ = env
    early = new_pregnancy(core, clock, lmp="2026-09-08")                           # 8+0
    s = core.get_state(early)
    assert {r.component_id for r in s.risks} == {"calc.weight_gain", "calc.anaemia_who", "calc.preeclampsia_history"}
    c = core.evaluate(early, "calc.ogtt_who")
    assert (c.attached, c.status) == ("по запросу", "INSUFFICIENT_DATA") and "lab.ogtt" in c.missing
    assert core.evaluate(early, "ml.preterm_woman").status == "NOT_APPLICABLE"     # модель обучена на 20–36
    late = new_pregnancy(core, clock)                                              # 23+6
    assert core.get_state(late).risk("ml.preterm_woman").attached == "20–36"
    with pytest.raises(KeyError):
        core.evaluate(late, "no.such")


def test_lab_result_is_evaluated_by_calculator(env):
    core, clock, _ = env
    pid = new_pregnancy(core, clock)
    clock.advance(days=8)                                                          # 25 нед.
    r = core.ingest(pid, [obs("lab.ogtt", {"g0": 5.3, "g60": 9.0, "g120": 7.1}, clock, "ogtt-1", unit="mmol/L", source="lab",
                              metadata={"venous_plasma": True, "preparation_valid": True}),
                          obs("lab.hb", 101, clock, "hb-25w", source="lab", metadata={"altitude_adjusted": True})])
    s = core.get_state(pid)
    assert (s.risk("calc.ogtt_who").category, s.risk("calc.ogtt_who").reasons) == ("gdm_criteria", ["gdm:fasting"])
    assert s.risk("calc.anaemia_who").category == "mild"                         # 101 г/л во II триместре
    assert tl(core, pid)["ogtt@w24-28"].status == "present"
    assert {c["component_id"] for c in r["changes"] if c["kind"] == "risk.changed"} >= {"calc.ogtt_who", "calc.anaemia_who"}


def test_units_are_converted_before_the_calculator(env):
    core, clock, _ = env
    pid = new_pregnancy(core, clock)
    core.ingest(pid, [obs("lab.hb", 6.5, clock, "hb-gdl", unit="g/dL", source="lab", metadata={"altitude_adjusted": True})])   # 65 г/л
    c = card(core, pid, "calc.anaemia_who")
    assert (c.category, c.urgent) == ("severe", True)
    assert "calc.anaemia_who" in {a.rule_id for a in core.get_state(pid).urgent()}


def test_questionnaire_is_validated_by_the_form_and_urgent_answer_alerts(env):
    core, clock, _ = env
    pid = new_pregnancy(core, clock)
    clock.advance(days=29)                                                         # 28 нед.: окно EPDS
    answers = {f"item_scores_{i:02d}": 0 for i in range(1, 11)}
    bad = {**answers, "item_scores_03": 7}
    r = core.ingest(pid, [obs("form.calculate_epds", bad, clock, "epds-bad", hours_ago=0)])
    assert r["accepted"] == 0 and "item_scores_03" in r["rejected"][0]["error"]
    core.ingest(pid, [obs("form.calculate_epds", answers, clock, "epds-1", hours_ago=0)])
    s = core.get_state(pid)
    assert s.risk("calc.epds").urgent is False and tl(core, pid)["epds@w28-32"].status == "present"
    core.ingest(pid, [obs("form.calculate_epds", {**answers, "item_scores_10": 1}, clock, "epds-2", hours_ago=0)])
    s = core.get_state(pid)
    assert s.risk("calc.epds").urgent and "calc.epds" in {a.rule_id for a in s.alerts}
    assert "СРОЧНО" in core.get_context(pid)["context_md"]


def test_unknown_anamnesis_is_insufficient_data_not_low(env):
    core, clock, _ = env
    pid = new_pregnancy(core, clock, full_anamnesis=False)
    c = card(core, pid, "calc.preeclampsia_history")
    assert c.status == "INSUFFICIENT_DATA" and "anamnesis.chronic_hypertension" in c.missing
    assert any("Анамнестические факторы преэклампсии" in w for t in core.get_state(pid).todo
               if t.id == "anamnesis" for w in t.why)                              # пробел в данных -> задача
    core.ingest(pid, [obs("anamnesis.chronic_hypertension", True, clock, "q-cht")])
    c = card(core, pid, "calc.preeclampsia_history")
    assert (c.status, c.category) == ("OK", "screening_criteria_met")


def test_contradiction_blocks_model(env):
    core, clock, _ = env
    pid = new_pregnancy(core, clock)
    core.ingest(pid, [obs("anamnesis.nulliparous", True, clock, "q-anamnesis.nulliparous", hours_ago=0),
                      obs("anamnesis.prev_preterm_birth", True, clock, "q-anamnesis.prev_preterm_birth", hours_ago=0)])
    assert card(core, pid, "ml.preterm_woman").status == "MANUAL_REVIEW"


def test_shadow_model_runs_but_is_never_shown(env):
    core, clock, calls = env
    pid = new_pregnancy(core, clock)
    assert not calls and card(core, pid, "ml.preterm_woman").status == "INSUFFICIENT_DATA"
    core.ingest(pid, [obs("dating.established", {"established_on": "2026-10-10", "edd": "2027-02-24"},
                          clock, "confirmed-date", source="doctor")])
    assert not calls
    assert card(core, pid, "ml.preterm_woman").status == "OK" and calls
    assert "ml.preterm_woman" not in core.get_context(pid)["context_md"]
    assert "ml.preterm_woman" not in str(core.get_patient_view(pid))


# ---------------------------------------------------------------- симптомы и флаги

def test_headache_after_20w_asks_for_bp_then_alerts(env):
    core, clock, _ = env
    pid = new_pregnancy(core, clock)
    r = core.ingest(pid, [obs("symptom.headache", {"severity": 2}, clock, "s-1")])
    assert [p["action"] for p in r["pending_checks"]] == ["measure_bp"] and r["alerts"] == []
    r = core.ingest(pid, [obs("bp", {"sys": 146, "dia": 92}, clock, "bp-1", hours_ago=0)])
    assert {a["rule_id"] for a in r["alerts"]} == {"rf.headache_after_20w", "rf.bp_high_after_20w"}
    assert core.get_state(pid).symptoms[0].assessment == "red_flag"


def test_typical_symptom_comes_from_the_timeline(env):
    core, clock, _ = env
    pid = new_pregnancy(core, clock, lmp="2026-09-08")                             # 8+0
    core.ingest(pid, [obs("symptom.headache", {"severity": 1}, clock, "s-1"),
                      obs("bp", {"sys": 115, "dia": 75}, clock, "bp-after", hours_ago=0)])
    sym = core.get_state(pid).symptoms[0]
    assert sym.assessment == "typical_for_term" and "первой половине" in sym.note
    view = core.get_patient_view(pid)
    assert view["week"]["week"] == 8 and view["week_texts"]


# ---------------------------------------------------------------- мини-консилиум

class StubLLM:
    def __init__(self):
        self.calls = []

    def complete(self, blocks):
        self.calls.append(blocks)
        return f"ответ {len(self.calls)}"


def test_mini_consilium_runs_roles_reuses_answers_and_reports_changes(env):
    core, clock, _ = env
    pid = new_pregnancy(core, clock)
    llm, cache = StubLLM(), {}
    ctx = core.get_context(pid)
    r1 = cons.run(ctx, llm, cache=cache)
    assert list(r1["outputs"]) == ["obstetrician", "therapist", "summarizer"] and len(llm.calls) == 3
    assert "Мнения участников" in llm.calls[2][2]["text"]                          # секретарь видит мнения
    assert len({(c[0]["text"], c[1]["text"]) for c in llm.calls}) == 1           # общий префикс для кэша
    assert cons.run(ctx, llm, cache=cache)["reused"] == ["obstetrician", "therapist", "summarizer"]
    core.ingest(pid, [obs("bp", {"sys": 121, "dia": 79}, clock, "bp-1", hours_ago=0)])
    cons.run(core.get_context(pid), llm, cache=cache, roles=("obstetrician",), last_hashes=r1["section_hashes"])
    assert "measurements" in llm.calls[-1][2]["text"] and "profile" not in llm.calls[-1][2]["text"]


def test_openai_compatible_adapter_talks_http():
    seen = {}

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            seen["body"] = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            seen["auth"] = self.headers.get("Authorization")
            out = json.dumps({"choices": [{"message": {"content": "привет"}}]}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(out)

        def log_message(self, *a):
            pass

    srv = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    llm = cons.OpenAICompatible(f"http://127.0.0.1:{srv.server_port}/v1", "local-model", api_key="k")
    ctx = {"context_md": "контекст", "section_hashes": {}, "context_hash": "h"}
    assert llm.complete(cons.build_blocks(ctx, "obstetrician", "обзор")) == "привет"
    assert seen["body"]["model"] == "local-model" and [m["role"] for m in seen["body"]["messages"]] == ["system", "user", "user"]
    assert seen["auth"] == "Bearer k"
    srv.shutdown()


# ---------------------------------------------------------------- проверки на старте

def test_broken_references_fail_at_start(tmp_path):
    import shutil
    shutil.copytree(ROOT / "knowledge", tmp_path / "kb")
    t = tmp_path / "kb" / "timeline.yaml"
    t.write_text(t.read_text(encoding="utf-8").replace("expect: [gbs]", "expect: [gbs_typo]"), encoding="utf-8")
    with pytest.raises(KBError, match="gbs_typo"):
        load_kb(tmp_path / "kb", allow_draft=True)
    comps = [c for c in default_components(KB) if c.id != "calc.ogtt_who"]
    with pytest.raises(RuntimeError, match="calc.ogtt_who"):                      # в таймлайне есть, в коде нет
        Core(f"sqlite:///{tmp_path / 'x.db'}", KB, comps)


def test_every_risk_input_has_someone_who_collects_it(tmp_path):
    import shutil
    shutil.copytree(ROOT / "knowledge", tmp_path / "kb")
    c = tmp_path / "kb" / "checks.yaml"
    c.write_text(c.read_text(encoding="utf-8").replace("    facts: [weight]\n", "    facts: [bp]\n"), encoding="utf-8")
    kb = load_kb(tmp_path / "kb", allow_draft=True)
    with pytest.raises(RuntimeError, match="вход weight"):                        # риск ждёт вес, а его никто не просит
        Core(f"sqlite:///{tmp_path / 'x.db'}", kb, default_components(kb))


def test_calculator_mapping_is_checked_against_the_form(tmp_path):
    import shutil
    shutil.copytree(ROOT / "knowledge", tmp_path / "kb")
    c = tmp_path / "kb" / "calculators.yaml"
    c.write_text(c.read_text(encoding="utf-8").replace("haemoglobin_g_l:", "haemoglobin_typo:"), encoding="utf-8")
    with pytest.raises(KBError, match="haemoglobin_typo"):
        load_kb(tmp_path / "kb", allow_draft=True)


def test_migrations_are_idempotent(tmp_path):
    url = db_url(tmp_path)
    Core(url, KB, default_components(KB)).db.close()
    core = Core(url, KB, default_components(KB))
    assert core.db.q("SELECT count(*) AS n FROM schema_migrations")[0]["n"] == len(MIGRATIONS)


def test_workers_starting_together_migrate_once(tmp_path):
    from pregnancy_core.core import Db
    url, errors = db_url(tmp_path), []

    def start():
        try:
            Db(url).close()
        except Exception as e:                                                   # noqa: BLE001
            errors.append(e)

    threads = [threading.Thread(target=start) for _ in range(6)]                # как uvicorn --workers 6
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert not errors, errors


def test_reviewed_only_kb_starts_without_enabling_draft_attachments(tmp_path):
    kb = load_kb(ROOT / "knowledge", allow_draft=False)
    assert kb.alerts and all(r.get("baseline") for r in kb.alerts) and default_components(kb) == []
    assert all(not p["expect"] and not p["risks"] for p in kb.timeline["periods"])
    core = Core(f"sqlite:///{tmp_path / 'reviewed-only.db'}", kb, default_components(kb))
    try:
        pid = core.create_pregnancy("reviewed-only")
        assert core.get_state(pid).timeline_v1_1.preview
        assert core.get_zone(pid).clinical_coverage == "limited"
    finally:
        core.db.close()


def test_http_flow(env):
    core, clock, _ = env
    api = TestClient(create_app(core, llm=StubLLM()))
    pid = api.post("/v1/pregnancies", json={"person_id": "w-api"}).json()["id"]
    t = clock().isoformat()
    r = api.post(f"/v1/pregnancies/{pid}/observations", json=[
        {"concept": "dating.lmp", "value": {"date": "2026-05-20"}, "observed_at": t, "source_ref": "d1"},
        {"concept": "bp", "value": {"sys": 150, "dia": 95}, "unit": "mmHg", "observed_at": t, "source_ref": "b1"}]).json()
    assert r["accepted"] == 2 and r["alerts"] and r["safety"]["assessment_status"] == "incomplete"
    assert api.get(f"/v1/pregnancies/{pid}/patient").json()["week"]["label"] == "23+6"
    assert api.get(f"/v1/pregnancies/{pid}/state").json()["week"]["trimester"] == 2
    assert api.post(f"/v1/pregnancies/{pid}/evaluate/calc.ogtt_who").json()["attached"] == "по запросу"
    assert api.post(f"/v1/pregnancies/{pid}/consilium", json={}).json()["outputs"]["summarizer"]
    assert api.get("/v1/pregnancies/nope/state").status_code == 404


def test_http_keys_limit_who_writes_what(env):
    core, clock, _ = env
    api = TestClient(create_app(core, api_keys={"app-k": ["app"], "doc-k": ["doctor"], "adm-k": ["*"]}))
    assert api.post("/v1/pregnancies", json={"person_id": "w"}).status_code == 401
    pid = api.post("/v1/pregnancies", json={"person_id": "w"}, headers={"X-Api-Key": "app-k"}).json()["id"]
    t = clock().isoformat()
    lab = [{"concept": "lab.hb", "value": 120, "unit": "g/L", "observed_at": t, "source_ref": "l1", "source": "lab"}]
    assert api.post(f"/v1/pregnancies/{pid}/observations", json=lab, headers={"X-Api-Key": "app-k"}).status_code == 403
    plan = [{"concept": "careplan.action", "value": {"item": "ogtt", "action": "declined"}, "observed_at": t,
             "source_ref": "p1"}]                                                   # source по умолчанию app
    r = api.post(f"/v1/pregnancies/{pid}/observations", json=plan, headers={"X-Api-Key": "app-k"}).json()
    assert r["accepted"] == 0 and "только от ['doctor']" in r["rejected"][0]["error"]
    assert api.post("/v1/tick", headers={"X-Api-Key": "doc-k"}).status_code == 403
    assert api.post("/v1/tick", headers={"X-Api-Key": "adm-k"}).status_code == 200


def test_parallel_writes_to_one_pregnancy_lose_nothing(env):
    core, clock, _ = env
    pid = new_pregnancy(core, clock)
    errors = []

    def writer(n):
        try:
            for i in range(8):
                core.ingest(pid, [obs("bp", {"sys": 110 + i, "dia": 70}, clock, f"bp-{n}-{i}", hours_ago=0)])
        except Exception as e:                                                   # noqa: BLE001
            errors.append(e)

    threads = [threading.Thread(target=writer, args=(n,)) for n in range(4)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert not errors
    s = core.get_state(pid)
    assert len(core.db.q("SELECT id FROM observation WHERE pregnancy_id = ? AND concept = 'bp'", (pid,))) == 32
    assert core.get_context(pid)["meta"]["rebuilt"] is False and s.latest["bp"].value["dia"] == 70
