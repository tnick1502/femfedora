"""Clinical boundaries for the weekly panel. In-process HTTP, no database or model."""
from copy import deepcopy
from datetime import timedelta
import json
from types import SimpleNamespace

from fastapi.testclient import TestClient
import pytest

from conftest import KB, START
from pregnancy_core import consilium, default_components
from pregnancy_core.api import create_app
from pregnancy_core.render import render_context
from pregnancy_core.state import build_state


def _context(*, hb=102, bp=None, headache=False, outcome=None):
    """Render a fresh, synthetic snapshot through the same pipeline as Core._rebuild."""
    meta = {"facts_seq": 1, "pregnancy_id": "private-episode", "engine_version": "test"}
    day = 274 if outcome == "delivery" else 71 if outcome else 180
    facts = []

    def add(code, value, *, hours=1, **metadata):
        facts.append({"id": len(facts) + 1, "concept": code, "value": value, "source": "doctor",
                      "source_ref": "private-source", "observed_at": START - timedelta(hours=hours),
                      "metadata": metadata})

    add("dating.lmp", {"date": (START.date() - timedelta(days=day)).isoformat()})
    add("person.birth_date", "1993-07-12")
    add("lab.hb", hb, altitude_adjusted=True)
    if headache:
        add("symptom.headache", {"severity": 2})
    if bp:
        add("bp", bp, hours=0)
    if outcome:
        add("timeline.delivery", {"kind": outcome, "episode_id": meta["pregnancy_id"],
                                  "subject_id": "private-person", "delivery_id": "private-event"}, hours=0)
    gaps = []
    state = build_state(facts, KB, default_components(KB), today=START.date(), tz="Europe/Moscow", as_of=START,
                        meta=meta, subject_id="private-person", unresolved_alerts=gaps)
    assert state.timeline_v1_1 is not None
    return {"meta": meta, **render_context(state, KB, unresolved_alerts=gaps)}


def _opinion(question, text="Служебное мнение роли"):
    return json.dumps({"text": text, "question": question}, ensure_ascii=False)


class Script:
    """Fixed replies, including provider errors. No transport is constructed."""

    def __init__(self, *replies, model="test-model"):
        self.replies = iter(replies)
        self.model = model
        self.calls = []

    def complete(self, blocks):
        self.calls.append(blocks)
        reply = next(self.replies)
        if isinstance(reply, Exception):
            raise reply
        return _opinion(reply) if type(reply) is int else reply


def _post(ctx, script, body=None, latest=None):
    contexts = iter([ctx, latest or ctx])
    core = SimpleNamespace(kb=KB, engine_version="test", get_context=lambda pid, view: next(contexts))
    with TestClient(create_app(core, llm=script)) as client:
        return client.post("/v1/pregnancies/private-episode/consilium", json=body or {})


@pytest.mark.parametrize("votes", [(1, 1, 1), (2, 1, 2), (1, 2, 2)])
def test_consensus_selects_only_a_server_question_and_preserves_every_action(votes):
    ctx = _context()
    before = deepcopy(ctx)
    script = Script(*votes)
    out = consilium.run(ctx, script, question="Что на этой неделе?")
    chosen = ctx["consultation"]["questions"][votes[-1] - 1]
    assert out["generation"] == "llm_guided" and out["discussion_question"] == chosen
    assert out["outputs"]["summarizer"] == ctx["week_summary"] + "\nМожно спросить врача «" + chosen + "»"
    assert out["zone"]["priority"] == "review" and ctx["priority_actions"]
    assert all(line in out["outputs"]["summarizer"] for line in ctx["priority_actions"])
    assert ctx == before and len(script.calls) == 3
    case = script.calls[0][1]["text"]
    assert all(r["detail"] in case for r in ctx["consultation"]["round"])
    assert "102 г/л" in case and all(action in case for action in ctx["priority_actions"])
    assert ctx["week_summary"] not in case and "[o:" not in case
    assert not any(term in case for term in ("private-", "1993-07-12"))
    assert script.calls[1][1]["text"] == case and "Служебное мнение" in script.calls[2][-1]["text"]


def test_secretary_cannot_select_an_unsupported_question():
    ctx = _context()
    out = consilium.run(ctx, Script(1, 1, 2))
    assert "summarizer.no_consensus" in out["consultation_issues"]
    assert "discussion_question" not in out and out["generation"] == "deterministic_fallback"
    assert out["outputs"]["summarizer"] == ctx["week_summary"]


@pytest.mark.parametrize("bad", [
    None, "", " ", "{", "{}", '{"text":"заметка","question":1,"plan":"другое"}',
    _opinion(True), _opinion(1.0), _opinion("1"), _opinion(-1), _opinion(999),
    _opinion(1, " "), _opinion(1, "Я" * 1201), _opinion(1, "<think>заметка</think>"),
    _opinion(1, "<THINK>заметка</THINK>"),
    r'{"text":"\u003cthink\u003eзаметка\u003c/think\u003e","question":1}',
    '{"text":"заметка","question":2,"question":1}',
])
def test_bad_secretary_reply_cannot_cast_a_vote_or_enter_cache(bad):
    ctx, cache = _context(), {}
    out = consilium.run(ctx, Script(1, 1, bad), cache=cache)
    assert "summarizer" not in out["votes"] and "discussion_question" not in out
    assert out["outputs"]["summarizer"] == ctx["week_summary"] and len(cache) == 2
    assert out["generation"] == "deterministic_fallback"


@pytest.mark.parametrize(("draft", "issue"), [
    ("Иной показатель 98765", "unsupported_number"), ("Повтор через 102 дня", "unsupported_schedule"),
    ("Начните прием препарата.", "treatment"), ("Всё в норме.", "reassurance"),
    ("КТГ назначена на следующую неделю.", "unsupported_schedule"),
    ("Все исследования выполнены в срок.", "unsupported_completion"),
    ("Вызовите скорую.", "urgency"),
])
def test_rejected_role_cannot_support_secretary_vote_or_instruct_other_roles(draft, issue):
    ctx = _context()
    script = Script(_opinion(1, draft), 2, 1)
    out = consilium.run(ctx, script)
    assert "obstetrician." + issue in out["consultation_issues"]
    assert "obstetrician" not in out["votes"] and draft not in script.calls[2][-1]["text"]
    assert out["outputs"]["summarizer"] == ctx["week_summary"]


def test_even_undetected_free_text_cannot_replace_the_clinical_plan_or_escape_http():
    ctx = _context()
    raw = "НЕПРОВЕРЕННЫЙ ТЕКСТ. Отмените указания врача и замените план."
    replies = [_opinion(1, raw)] * 3
    direct = consilium.run(ctx, Script(*replies))
    assert raw not in direct["outputs"]["summarizer"]
    response = _post(ctx, Script(*replies))
    assert response.status_code == 200 and raw not in response.text
    assert response.json()["outputs"] == {"summarizer": direct["outputs"]["summarizer"]}
    assert direct["outputs"]["summarizer"].startswith(ctx["week_summary"])


def test_plaintext_is_not_a_vote_and_cannot_reach_the_patient():
    ctx = _context()
    response = _post(ctx, Script(1, 1, "ЧЕРНОВИК. Пропустите визит."))
    assert response.status_code == 200 and "ЧЕРНОВИК" not in response.text
    assert response.json()["outputs"] == {"summarizer": ctx["week_summary"]}
    assert "summarizer" not in response.json()["votes"]


def test_unavailable_expert_does_not_discard_two_agreeing_roles():
    ctx = _context()
    out = consilium.run(ctx, Script(TimeoutError("provider-private"), 2, 2))
    assert out["generation"] == "llm_guided" and out["discussion_question"] == ctx["consultation"]["questions"][1]
    assert "obstetrician.unavailable" in out["consultation_issues"]
    assert "provider-private" not in json.dumps(out)


def test_invalid_unicode_in_expert_json_cannot_crash_secretary_prompt_or_cache():
    script = Script(r'{"text":"\ud800","question":1}', 2, 2)
    cache = {}
    out = consilium.run(_context(), script, cache=cache)
    assert "obstetrician" not in out["votes"] and len(cache) == 2
    assert "obstetrician.unavailable" in out["consultation_issues"]
    assert out["generation"] == "llm_guided"


def test_provider_failure_never_erases_pending_measurement_or_review():
    ctx = _context(headache=True)
    out = consilium.run(ctx, Script(TimeoutError("unavailable1"), RuntimeError("unavailable2"), ValueError("unavailable3")))
    assert len(out["consultation_issues"]) == 3 and "unavailable1" not in json.dumps(out)
    pending, = ctx["safety"]["pending_checks"]
    assert out["outputs"]["summarizer"] == pending["text"] + "\n" + ctx["week_summary"]
    assert out["zone"]["priority"] == "measurement_required" and out["generation"] == "deterministic_fallback"


def test_http_does_not_wait_for_a_model_when_current_bp_is_needed():
    ctx, script = _context(headache=True), Script(0, 0, 0)
    response = _post(ctx, script)
    assert response.status_code == 200 and not script.calls
    assert response.json()["zone"]["priority"] == "measurement_required"


@pytest.mark.parametrize("urgent_in_chart", [False, True])
def test_urgent_record_or_message_bypasses_all_roles_and_cached_answers(urgent_in_chart):
    ctx = _context(bp={"sys": 169, "dia": 90} if urgent_in_chart else None)
    signals = {"source_ref": "m", "model_version": "test", "safety_route": "normal" if urgent_in_chart else "urgent"}
    cache = {}
    warm = consilium.run(_context(), Script(1, 1, 1), question="Что на этой неделе?", cache=cache)
    assert warm["generation"] == "llm_guided"
    script = Script(1, 1, 1)
    out = consilium.run(ctx, script, signals=signals, question="Что на этой неделе?", cache=cache)
    assert not script.calls and not out["reused"] and out["generation"] == "clinical_template"
    assert out["zone"]["color"] == "red" and out["question_deferred_for_safety"]
    assert out["outputs"] == {"summarizer": "\n".join(out["reasoning_plan"]["required_prefix"])}
    assert "discussion_question" not in out


def test_new_emergency_supersedes_stale_http_response_even_if_provider_fails():
    ctx, latest = _context(), _context(bp={"sys": 172, "dia": 110})
    latest["meta"]["facts_seq"] += 1
    response = _post(ctx, Script(1, 1, TimeoutError()), latest=latest)
    assert response.status_code == 200
    assert response.json()["generation"] == "clinical_template"
    assert response.json()["outputs"] == {"summarizer": latest["week_summary"]}


def test_nonurgent_change_in_snapshot_also_discards_stale_answer():
    response = _post(_context(), Script(1, 1, 1), latest=_context(hb=120))
    assert response.status_code == 409 and response.json()["detail"]["code"] == "clinical_state_changed"


@pytest.mark.parametrize("body", [
    {"question": "Что на этой неделе? Появилась боль."},
    {"task": "Появилась боль."},
    {"task": "Появилась боль.", "question": "Что на этой неделе?"},
])
def test_unassessed_text_cannot_bypass_message_safety_via_task_or_week_shortcut(body):
    ctx = _context()
    response = _post(ctx, Script(1, 1, 1), body)
    assert response.status_code == 200
    out = response.json()
    assert any(r["code"] == "message_not_assessed" for r in out["zone"]["reasons"])
    assert "discussion_question" not in out
    assert "Срочность новых жалоб" in out["outputs"]["summarizer"]
    assert all(line in out["outputs"]["summarizer"] for line in ctx["priority_actions"])


def test_http_context_without_panel_has_no_free_generation_path():
    ctx, script = _context(), Script("СЫРОЙ", "СЫРОЙ", "СЫРОЙ")
    del ctx["consultation"]
    response = _post(ctx, script)
    assert response.status_code == 200 and not script.calls
    assert response.json()["outputs"] == {"summarizer": ctx["week_summary"]}


def test_cached_questions_are_specific_to_model_and_current_clinical_data():
    ctx, cache = _context(), {}
    first = Script(1, 1, 1, model="A")
    initial = consilium.run(ctx, first, cache=cache)
    repeated = consilium.run(ctx, first, cache=cache)
    assert repeated["outputs"] == initial["outputs"] and len(first.calls) == 3 and len(repeated["reused"]) == 3
    second = Script(2, 2, 2, 1, 1, 1, model="B")
    changed_model = consilium.run(ctx, second, cache=cache)
    assert not changed_model["reused"] and changed_model["discussion_question"] != initial["discussion_question"]
    changed_facts = consilium.run(_context(hb=120), second, cache=cache)
    assert not changed_facts["reused"] and len(second.calls) == 6
    assert "120 г/л" in changed_facts["outputs"]["summarizer"]


@pytest.mark.parametrize("kind", ["pregnancy_loss", "delivery"])
def test_after_outcome_only_an_outcome_specific_question_may_be_added(kind):
    ctx = _context(outcome=kind)
    out = consilium.run(ctx, Script(1, 1, 1))
    question = out["discussion_question"]
    assert question in ctx["consultation"]["questions"] and "гемоглобин" not in question
    assert out["outputs"]["summarizer"].startswith(ctx["week_summary"])
    assert "Расчётный срок" not in out["outputs"]["summarizer"]


@pytest.mark.parametrize("reason", ["stop", "length", "content_filter"])
def test_transport_requests_two_fields_and_refuses_partial_messages(monkeypatch, reason):
    from io import BytesIO

    def handle(request, timeout):
        body = json.loads(request.data)
        assert body["temperature"] == 0 and body["max_tokens"] == 320 and timeout == 30
        schema = body["response_format"]["json_schema"]["schema"]
        assert schema["required"] == ["text", "question"] and not schema["additionalProperties"]
        return BytesIO(json.dumps({"choices": [{"message": {"content": _opinion(1)},
                                                "finish_reason": reason}]}).encode())

    monkeypatch.setattr(consilium.urllib.request, "urlopen", handle)
    model = consilium.OpenAICompatible("http://127.0.0.1:1234/v1", "test", timeout=30,
                                       temperature=0, json_mode=True, max_tokens=320)
    if reason == "stop":
        assert model.complete([]) == _opinion(1)
    else:
        with pytest.raises(ValueError, match="Incomplete"):
            model.complete([])


def test_rh_questions_and_safety_actions_follow_the_checked_calendar():
    from tools.run_consilium_cohort import checkpoints

    rows = {r["n"]: r["ctx"] for r in checkpoints()}
    assert len(rows) == 54
    assert "Предстоящий период. КТГ" in rows[8]["week_summary"]
    assert "Результата пока нет" in rows[15]["week_summary"]
    assert "2-й триместр" in rows[21]["week_summary"] and "2-й триместр" not in rows[22]["week_summary"]
    assert "исправлена" in rows[25]["week_summary"]
    assert "9+0–11+0" not in rows[26]["consultation"]["evidence"]
    assert "18+0–20+0" in rows[26]["consultation"]["questions"][0]
    assert "28+0" in rows[27]["consultation"]["questions"][0]
    assert "Следующий плановый контроль — 18+0–20+0" in rows[26]["week_summary"]
    assert "Следующий плановый контроль — 28+0" in rows[27]["week_summary"]
    assert "Следующий плановый контроль" not in rows[28]["week_summary"]
    assert "антитела обнаружены" in rows[28]["consultation"]["questions"][0]
    ctx = rows[29]
    for deadline in ("в срок до 2027-02-09", "в срок 10+0"):
        llm = Script(_opinion(1, f"Обсудите профилактику с врачом {deadline}."), 2, 1)
        out = consilium.run(ctx, llm)
        assert "obstetrician.unsupported_schedule" in out["consultation_issues"]
        assert out["outputs"]["summarizer"] == ctx["week_summary"]
    assert "неизвестен" in rows[35]["consultation"]["evidence"]
    for n in (32, 33):
        assert "145/88" in rows[n]["context_md"]
        evidence = rows[n]["consultation"]["evidence"]
        assert "145/88" not in evidence and "диастолическое АД 111" in evidence
    assert "118/74" not in rows[50]["consultation"]["evidence"]
    assert "118/74" in rows[50]["context_md"]
    assert "145/95" in rows[51]["consultation"]["evidence"]
    for ctx in rows.values():
        if ctx["safety"]["followups"] or ctx["safety"]["pending_checks"] or ctx["zone"]["priority"] in ("urgent", "emergency"):
            assert not ctx["consultation"]["questions"]
        assert len(ctx["consultation"]["questions"]) <= 4


def test_archived_review_counts_every_role_and_rejects_appended_free_text():
    from tools import build_consilium_review as audit

    data = json.loads(audit.ARCHIVE.read_text(encoding="utf-8"))
    audit.validate(data)
    rows = data["rows"]
    assert sum(len(row[version]) for row in rows for version in ("before", "after")) == 324
    for row in rows:
        if row["shadow"]:
            assert row["delivered"] == row["beforeDelivered"] == row["plan"]
    assert "сейчас" in rows[32]["delivered"]
    assert "сейчас" in rows[35]["delivered"]
    assert "кровотока" in rows[41]["delivered"] and "глюкозы" in rows[41]["delivered"]
    assert "роддом" in rows[41]["delivered"]
    rows[0]["delivered"] += rows[0]["after"]["summarizer"]
    with pytest.raises(ValueError, match="Unexpected patient text"):
        audit.validate(data)


def _cited(text, refs=(1, 2), question=1):
    return json.dumps({"support": refs, "text": text, "question": question}, ensure_ascii=False)


def test_review_round_has_separate_opinions_and_one_explicit_model_revision():
    ctx = _context()
    opinion = _cited("Гемоглобин 102 г/л. Обсудите результат с врачом.")
    correction = _cited("Гемоглобин 102 г/л в пробе на сроке 25+5. Обсудите результат с врачом.")
    script = Script(opinion, opinion, _cited("Всё в норме."), correction)
    cache = {}
    out = consilium.run(ctx, script, cache=cache)
    assert len(script.calls) == 4 and len(cache) == 4
    assert "Гемоглобин 102 г/л. Обсудите" not in script.calls[1][-1]["text"]
    assert "Гемоглобин 102 г/л. Обсудите" in script.calls[2][-1]["text"]
    assert "Всё в норме." in script.calls[3][-1]["text"]
    assert script.calls[3][-1]["feedback"] and not script.calls[2][-1]["feedback"]
    assert out["generation"] == "llm_guided" and "Всё в норме." not in json.dumps(out, ensure_ascii=False)
    repeated = consilium.run(ctx, script, cache=cache)
    assert repeated["outputs"] == out["outputs"]
    assert repeated["reused"] == ["obstetrician", "therapist", "summarizer", "revision"]


@pytest.mark.parametrize("reply", [TimeoutError(), _cited("Не принимайте лекарство", [999]),
                                   _opinion(1), _cited("Всё в норме.")])
def test_failed_revision_cannot_cast_a_vote_or_substitute_the_first_draft(reply):
    ctx = _context()
    script = Script(1, 1, _cited("Всё в норме."), reply)
    out = consilium.run(ctx, script)
    assert len(script.calls) == 4
    assert "summarizer" not in out["votes"]
    assert out["outputs"]["summarizer"] == ctx["week_summary"]


@pytest.mark.parametrize("refs", [[], True, [False], [0], [1.0], ["1"], [999]])
def test_bad_local_evidence_pointers_do_not_propagate(refs):
    script = Script(_cited("Фальшивое мнение", refs), 1, 1)
    out = consilium.run(_context(), script)
    assert "obstetrician" not in out["votes"]
    assert "Фальшивое мнение" not in script.calls[2][-1]["text"]


def test_weekly_model_never_sees_the_raw_message_or_emotion_service_identifiers():
    ctx, script = _context(), Script(1, 1, 1)
    for args in ({"question": "личное сообщение"}, {"signals": {
            "model_version": "test", "source_ref": "не передавать", "answer_goal": "секрет"}}):
        response = consilium.run(ctx, script, **args)
        assert not script.calls and "discussion_question" not in response
    for role in consilium.ROLES:
        blocks = consilium.build_blocks(ctx, role, "секрет", "личное сообщение")
        prompt = "\n".join(b["text"] for b in blocks)
        assert all(w not in prompt for w in ("секрет", "личное сообщение", "private-", "[o:", "T00:"))


def test_evidence_has_phase_result_and_action_boundaries():
    from tools.run_consilium_cohort import checkpoints

    def evidence(row):
        return " ".join(i["detail"] for i in row["ctx"]["consultation"]["round"])

    records = {r["n"]: evidence(r) for r in checkpoints()}
    assert len(records) == 54
    assert all("[o:" not in v and "item_scores" not in v and "T00:" not in v for v in records.values())
    assert "оба маркера" in records[3] and "пока нет" in records[3] and "пока нет" not in records[4]
    assert not any("Гемоглобин" in records[n] for n in (6, 7, 11))
    assert "Текущая КТГ" in records[10] and "Мазок" in records[10]
    assert "Дата выполнения неизвестна" in records[15] and "10,0" not in records[16]
    assert "через час 10,0 ммоль/л (достигнут порог)" in records[17]
    assert "27+6 (2-й триместр, не ниже порога 105" in records[21]
    assert "28+4 (3-й триместр, ниже порога 110" in records[22]
    assert "исправление записи" in records[25] and "65 г/л" not in records[25]
    assert "111" in records[33] and "145/88" not in records[33] and "сейчас" in records[33]
    assert "RhD" in records[36] and "сейчас" in records[36] and "RhD" not in records[37]
    assert "предварительный" in records[41] and "Обнаружен стрептококк" not in records[41]
    assert "Обнаружен стрептококк" in records[42] and "предварительный" not in records[42]
    for n in (41, 42):
        assert "кровотока" in records[n] and "глюкозы" in records[n]
    assert "сумма 10" in records[44] and "сумма 10" not in records[45]
    assert "пункт 10" in records[45] and "экстренную помощь" in records[45]
    assert "118/74" not in records[50] and "не задержит" in records[50] and "зрения" in records[50]


def test_provider_schema_limits_votes_and_support_to_this_snapshot(monkeypatch):
    from io import BytesIO

    ctx = _context(headache=True)
    blocks = consilium.build_blocks(ctx, "summarizer", "обзор недели")

    def handle(request, timeout):
        body = json.loads(request.data)
        props = body["response_format"]["json_schema"]["schema"]["properties"]
        assert props["question"]["maximum"] == 0
        assert props["support"]["items"]["maximum"] == len(ctx["consultation"]["round"])
        assert all(set(m) == {"role", "content"} for m in body["messages"])
        return BytesIO(json.dumps({"choices": [{"message": {"content": _cited("Тест", question=0)},
                                                "finish_reason": "stop"}]}).encode())

    monkeypatch.setattr(consilium.urllib.request, "urlopen", handle)
    model = consilium.OpenAICompatible("http://127.0.0.1:1234/v1", "test", json_mode=True)
    assert model.complete(blocks) == _cited("Тест", question=0)


def test_cross_check_requests_the_missing_action_and_keeps_both_safety_conditions():
    from pregnancy_core.panel_prompt import coverage_feedback

    ctx = _context(headache=True)
    rows = ctx["consultation"]["round"]
    messages = coverage_feedback(rows, "После начала головной боли измерьте давление.", None)
    assert any("условия" in item for item in messages)
    check, = ctx["safety"]["pending_checks"]
    remaining = coverage_feedback(rows, check["text"], None)
    assert remaining and not any("условия" in item for item in remaining)
    assert not coverage_feedback(rows, " ".join(r["detail"] for r in rows), None)
    assert coverage_feedback(rows, "Других жалоб нет. Нет других симптомов.", None)


def test_review_distinguishes_dating_from_biometry_and_a_gap_from_a_negative():
    from tools.run_consilium_cohort import checkpoints
    from pregnancy_core.panel_prompt import SYSTEM, coverage_feedback

    visits = {r["n"]: r["ctx"] for r in checkpoints()}

    def rejected(n, text):
        ctx = visits[n]
        return consilium.opinion_issue(text, ctx["consultation"], consilium.plan_reasoning(ctx))

    assert rejected(46, "Скрининг первого триместра не проводился.") == "unsupported_completion"
    assert rejected(46, "Уточните, проводился ли скрининг первого триместра.") is None
    assert rejected(49, "Срок беременности 14 недель и 1 день.") is None
    assert rejected(49, "Срок беременности 14 недель и 2 дня.") == "unsupported_number"
    assert rejected(50, SYSTEM.splitlines()[1]) == "prompt_echo"
    assert rejected(15, "Окно ПГТТ уже закрыто.") == "window_status"
    record = visits[47]["consultation"]["round"]
    wrong = "Текущий срок — 23+2, расчётный срок 24+2. ПДР 2027-02-21 по дате переноса."
    assert any("датировки" in message for message in coverage_feedback(record, wrong, None))


def test_real_panel_has_an_offline_trace_for_every_stage_and_revision():
    from tools import build_consilium_review as audit

    path = audit.ARCHIVE.with_name("consilium_review_1_1_6.json")
    data = json.loads(path.read_text(encoding="utf-8"))
    audit.verify_replay(data)
    rows = data["rows"]
    assert sum(r["beforeGrade"] == "ошибка" for r in rows) == 7
    assert sum(r["beforeGrade"] == "неполно" for r in rows) == 11
    assert all(r["criterion"]["required"] and r["criterion"]["caveat"] for r in rows)
    assert all(r["plan"] == r["previousPlan"] for r in rows)
    assert all(r["delivered"] == r["plan"] for r in rows if r["shadow"])
    revised = next(r for r in rows if "firstDraft" in r)
    del revised["firstFinding"]
    with pytest.raises(ValueError):
        audit.validate(data)
