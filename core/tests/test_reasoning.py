"""Сценарии переноса паттернов EMO в основное ядро, без клинических обещаний."""

from copy import deepcopy
from pathlib import Path
import shutil
from types import SimpleNamespace

from fastapi.testclient import TestClient
from pydantic import ValidationError
import pytest
import yaml

from conftest import KB, new_pregnancy, obs
from pregnancy_core import clinical, consilium, load_kb
from pregnancy_core.api import create_app
from pregnancy_core.kb import KBError
from pregnancy_core.core import code_version
from pregnancy_core.reasoning import ReasoningSignals, plan_reasoning


class RecordingLLM:
    """Подставной генератор: проверяет оркестрацию, а не качество медицинского ответа."""

    def __init__(self) -> None:
        self.calls: list[list[dict]] = []

    def complete(self, blocks: list[dict]) -> str:
        """Записать фактический промпт и вернуть различимый ответ.

        :param blocks: блоки запроса
        :return: порядковый номер обращения
        """
        self.calls.append(blocks)
        return f"Ответ {len(self.calls)}"


def signals(**changes: object) -> ReasoningSignals:
    """Собрать кандидаты одной текущей реплики с явным источником.

    :param changes: изменения относительно обычного личного сообщения
    :return: проверенный контракт анализа
    """
    return ReasoningSignals.model_validate({"source_ref": "message:test", "model_version": "test-v1",
                                           "subject": "self", "temporality": "current", **changes})


def context() -> dict:
    """Построить минимальный контекст без клинических тревог.

    :return: контекст с явно заданной областью клинической оценки
    """
    return {"context_md": "Клинический контекст", "section_hashes": {}, "context_hash": "test",
            "safety": {"scope": "recorded_facts_only", "alerts": [], "pending_checks": []}}


@pytest.mark.parametrize("name", ["calculate_pedt", "calculate_ams", "calculate_shim",
                                 "calculate_free_androgen_index", "calculate_homa_ir",
                                 "classify_intrapartum_ctg", "describe_tanner_breast_stage"])
def test_primary_bridge_rejects_out_of_scope_forms_on_all_entrypoints(name: str) -> None:
    """Запретить обход отбора через прямой расчёт, получение формы и проверку анкеты.

    :param name: форма отдельного модуля
    :return: None
    """
    for fn, args in ((clinical.get_form, (name,)), (clinical.calculate, (name, {})),
                     (clinical.check_answers, (name, {}))):
        with pytest.raises(clinical.input_error(), match="перинатальный профиль"):
            fn(*args)


def test_kb_cannot_attach_male_form_even_in_draft_mode(tmp_path: Path) -> None:
    """Не дать ошибке конфигурации включить мужскую форму обратно в ядро.

    :param tmp_path: временный каталог pytest
    :return: None
    """
    root = tmp_path / "knowledge"
    shutil.copytree(Path(__file__).resolve().parents[1] / "knowledge", root)
    path = root / "calculators.yaml"
    body = yaml.safe_load(path.read_text())
    body["calculators"][0]["form"] = "calculate_ams"
    path.write_text(yaml.safe_dump(body, allow_unicode=True))
    with pytest.raises(KBError, match="перинатальный профиль"):
        load_kb(root, allow_draft=True)


@pytest.mark.parametrize("requested,action", [("listen", "listen"), ("practical", "practical_step"),
                                             ("unspecified", "support")])
def test_same_emotion_has_different_action_for_different_request(requested: str, action: str) -> None:
    """Отделить переживание от того, какой ответ сейчас нужен.

    :param requested: просьба пациентки
    :param action: ожидаемое действие
    :return: None
    """
    plan = plan_reasoning(context(), signals(request=requested, emotions=["fear"], difficulties=["sleep"]))
    assert plan.action == action and plan.focus == ["sleep"] and plan.emotions == ["fear"]


@pytest.mark.parametrize("intent", ["medical", "information"])
def test_question_takes_priority_over_listening_and_keeps_difficulty(intent: str) -> None:
    """Не подменять ответ на вопрос эмоциональной поддержкой.

    :param intent: тип прямого вопроса
    :return: None
    """
    plan = plan_reasoning(context(), signals(intent=intent, request="listen", emotions=["fear"],
                                            difficulties=["worry"], answer_goal="Объяснить результат"))
    assert plan.action == "answer" and plan.answer_goal == "Объяснить результат"
    assert plan.focus == ["worry"]


@pytest.mark.parametrize("subject", ["other_person", "text", "general", "unknown"])
def test_nonpatient_subject_does_not_create_current_patient_emotions(subject: str) -> None:
    """Чужой случай и неизвестный субъект не становятся состоянием пациентки.

    :param subject: субъект сообщения
    :return: None
    """
    plan = plan_reasoning(context(), signals(subject=subject, emotions=["fear"], difficulties=["sleep"]))
    assert not plan.emotions and not plan.difficulties
    assert "do_not_attribute_current_patient_state" in plan.constraints


@pytest.mark.parametrize("temporality", ["past", "hypothetical", "unknown"])
def test_old_or_hypothetical_episode_is_not_current(temporality: str) -> None:
    """Не приписывать женщине текущую трудность из истории или примера.

    :param temporality: время сообщения
    :return: None
    """
    plan = plan_reasoning(context(), signals(temporality=temporality, difficulties=["low_mood"]))
    assert plan.difficulties == [] and "confirm_current_relevance_if_needed" in plan.constraints


@pytest.mark.parametrize("changes", [{"available": False}, {"scope": "unavailable"}, {"scope": "irrelevant"}])
def test_missing_analysis_is_not_a_negative_screen(changes: dict) -> None:
    """Не использовать оставшиеся маркеры после сбоя или пропуска анализа.

    :param changes: причина неполного анализа
    :return: None
    """
    plan = plan_reasoning(context(), signals(emotions=["fear"], difficulties=["sleep"],
                                            safety_route="normal", **changes), "Что означает результат?")
    assert plan.action == "answer" and not plan.emotions and not plan.difficulties
    assert plan.message_safety == "not_assessed"
    assert "analysis_missing_is_not_negative" in plan.constraints


def test_several_topics_require_priority_but_explicit_question_does_not() -> None:
    """Уточнять приоритет только при отсутствии конкретной задачи.

    :return: None
    """
    analysis = signals(difficulties=["worry", "sleep", "relationship"])
    assert plan_reasoning(context(), analysis).action == "clarify"
    assert plan_reasoning(context(), analysis.model_copy(update={"intent": "information"})).action == "answer"


def test_decline_is_constraint_and_emotion_does_not_choose_topic() -> None:
    """Сохранить отказ, а гнев использовать для тона при работе со сном.

    :return: None
    """
    plan = plan_reasoning(context(), signals(emotions=["anger"], difficulties=["sleep"],
                                            declined_suggestion=True))
    assert plan.focus == ["sleep"] and "do_not_repeat_declined_suggestion" in plan.constraints


def test_urgent_recorded_fact_bypasses_llm_and_cannot_be_downgraded(env: tuple) -> None:
    """Даже «только выслушай» и normal от анализатора не снимают срочную клиническую тревогу.

    :param env: ядро, часы и список обращений к модели риска
    :return: None
    """
    core, clock, _ = env
    pid = new_pregnancy(core, clock)
    core.ingest(pid, [obs("bp", {"sys": 165, "dia": 110}, clock, "bp-urgent", hours_ago=0)])
    llm = RecordingLLM()
    ctx = core.get_context(pid)
    out = consilium.run(ctx, llm, signals=signals(request="listen", subject="text", safety_route="normal"))
    assert not llm.calls and out["generation"] == "clinical_template"
    assert out["reasoning_plan"]["action"] == "urgent_template"
    assert all(row["text"] in out["outputs"]["summarizer"] for row in ctx["safety"]["alerts"])


def test_possible_message_urgency_is_retained_even_if_analysis_failed() -> None:
    """Отказ классификатора не снимает уже выделенный сигнал безопасности.

    :return: None
    """
    out = consilium.run(context(), None, signals=signals(subject="other_person", available=False,
                                                        safety_route="urgent"))
    assert out["generation"] == "clinical_template" and out["outputs"]["summarizer"]


def test_pending_clinical_check_is_delivered_even_if_generator_omits_it(env: tuple) -> None:
    """Проверка давления приходит из клинического движка и не теряется в LLM-ответе.

    :param env: тестовое ядро
    :return: None
    """
    core, clock, _ = env
    pid = new_pregnancy(core, clock)
    core.ingest(pid, [obs("symptom.headache", {"severity": 2}, clock, "headache", hours_ago=0)])
    ctx, llm = core.get_context(pid), RecordingLLM()
    out = consilium.run(ctx, llm, signals=signals(request="listen"))
    assert out["reasoning_plan"]["basis"] == "clinical_followup_required"
    assert out["outputs"]["summarizer"].startswith(ctx["safety"]["pending_checks"][0]["text"])


def test_cache_respects_plan_diff_and_actual_summary_opinions() -> None:
    """Не переиспользовать ответ при смене просьбы, diff или состава консилиума.

    :return: None
    """
    ctx, llm, cache = context(), RecordingLLM(), {}
    consilium.run(ctx, llm, cache=cache, signals=signals(request="listen"))
    assert len(llm.calls) == 3
    assert len(consilium.run(ctx, llm, cache=cache, signals=signals(request="listen"))["reused"]) == 3
    consilium.run(ctx, llm, cache=cache, signals=signals(request="practical"))
    assert len(llm.calls) == 6
    consilium.run(ctx, llm, cache=cache, signals=signals(request="practical"), roles=("summarizer",))
    assert len(llm.calls) == 7
    consilium.run(ctx, llm, cache=cache, signals=signals(request="practical"), last_hashes={})
    assert len(llm.calls) == 10


def test_identical_prompts_for_different_pregnancies_do_not_share_answers() -> None:
    """Разделить кэш ответов разных беременностей даже при одинаковом контексте.

    :return: None
    """
    llm, cache = RecordingLLM(), {}
    consilium.run(context() | {"pregnancy_id": "one"}, llm, cache=cache)
    out = consilium.run(context() | {"pregnancy_id": "two"}, llm, cache=cache)
    assert len(llm.calls) == 6 and not out["reused"]


def test_profile_json_change_invalidates_engine_version(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Изменение продуктового отбора должно инвалидировать снимки ядра.

    :param tmp_path: временный каталог
    :param monkeypatch: замена пути библиотеки на отдельный временный пакет
    :return: None
    """
    runtime = tmp_path / "clinical_rules/forms/runtime.py"
    runtime.parent.mkdir(parents=True)
    runtime.write_text("# Temporary package\n")
    selection = runtime.parent / "selection.json"
    selection.write_text('{"profile": "one"}')
    monkeypatch.setattr(clinical, "lib", lambda: (SimpleNamespace(__file__=str(runtime)), ValueError))
    before = code_version()
    selection.write_text('{"profile": "two"}')
    assert code_version() != before


def test_message_analysis_and_plan_do_not_modify_clinical_state(env: tuple) -> None:
    """Поддержка и гипотезы не пишут наблюдения и не меняют риски.

    :param env: тестовое ядро
    :return: None
    """
    core, clock, _ = env
    pid = new_pregnancy(core, clock)
    before = core.get_state(pid).model_dump()
    ctx = core.get_context(pid)
    old_ctx = deepcopy(ctx)
    consilium.run(ctx, RecordingLLM(), signals=signals(difficulties=["sleep"], emotions=["anger"]))
    assert core.get_state(pid).model_dump() == before and ctx == old_ctx


def test_api_exposes_only_primary_forms_and_accepts_plan_contract(env: tuple) -> None:
    """Пройти публичный путь каталога, анализа и плана без реального провайдера.

    :param env: тестовое ядро
    :return: None
    """
    core, clock, _ = env
    pid = new_pregnancy(core, clock)
    client = TestClient(create_app(core, llm=RecordingLLM()))
    catalog = client.get("/v1/forms").json()
    assert catalog["profile"] == "pregnancy" and len(catalog["forms"]) == 20
    assert {c["form"] for c in KB.calculators.values()} <= {r["id"] for r in catalog["forms"]}
    out = client.post(f"/v1/pregnancies/{pid}/consilium", json={
        "question": "Просто выслушай", "signals": signals(request="listen").model_dump()})
    assert out.status_code == 200 and out.json()["reasoning_plan"]["action"] == "listen"
    assert client.post(f"/v1/pregnancies/{pid}/consilium", json={
        "signals": signals().model_dump() | {"subject": "fake"}}).status_code == 422


def test_urgent_api_does_not_require_configured_llm(env: tuple) -> None:
    """Срочный ответ доступен при отсутствии настроенного генератора.

    :param env: тестовое ядро
    :return: None
    """
    core, clock, _ = env
    pid = new_pregnancy(core, clock)
    client = TestClient(create_app(core))
    assert client.post(f"/v1/pregnancies/{pid}/consilium", json={}).json()["generation"] == "deterministic_fallback"
    core.ingest(pid, [obs("bp", {"sys": 165, "dia": 110}, clock, "bp-urgent", hours_ago=0)])
    response = client.post(f"/v1/pregnancies/{pid}/consilium", json={})
    assert response.status_code == 200 and response.json()["generation"] == "clinical_template"


@pytest.mark.parametrize("changes", [{"available": "false"}, {"declined_suggestion": 1},
                                     {"diagnosis": "depression"}, {"safety_route": "safe"},
                                     {"emotions": ["diagnosis"]}])
def test_signal_contract_rejects_ambiguous_types_and_unknown_fields(changes: dict) -> None:
    """Не допускать тихое превращение произвольного вывода модели в план.

    :param changes: некорректный анализ
    :return: None
    """
    with pytest.raises(ValidationError):
        signals(**changes)


def test_week_shortcut_cannot_swallow_a_symptom_or_a_supplied_safety_route(env):
    core, clock, _ = env
    ctx = core.get_context(new_pregnancy(core, clock))
    request = "Что на этой неделе?"
    plain = consilium.run(ctx, None, question=request)
    assert plain["zone"]["priority"] == ctx["zone"]["priority"]
    assert plain["outputs"]["summarizer"] == ctx["week_summary"]
    extra = consilium.run(ctx, None, question=request + " Появилась боль")
    assert any(reason["code"] == "message_not_assessed" for reason in extra["zone"]["reasons"])
    assert "требует оценки специалиста" in extra["outputs"]["summarizer"]
    routed = consilium.run(ctx, None, question=request, signals=signals(safety_route="urgent"))
    assert routed["generation"] == "clinical_template" and routed["zone"]["priority"] == "urgent"


def test_urgent_template_never_waits_for_a_pending_measurement():
    ctx = context()
    ctx["safety"]["alerts"] = [{"rule_id": "high", "level": "urgent", "text": "Обратитесь сейчас."}]
    ctx["safety"]["pending_checks"] = [{"rule_id": "check", "text": "Измерьте давление."}]
    out = consilium.run(ctx, None, question="Что на этой неделе?")
    assert out["outputs"]["summarizer"] == "Обратитесь сейчас."
    assert out["reasoning_plan"]["clinical_rule_ids"] == ["high", "check"]
