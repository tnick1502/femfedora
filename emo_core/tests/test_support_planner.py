"""План ответа (L1/L2/запрос → L4) и его место в состоянии.

Инженерные проверки логики выбора, не клиническая валидация формулировок.
"""

from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import pytest
from sqlalchemy import select

from emo_core.core.exceptions import ProviderUnavailable
from emo_core.db.base import utcnow
from emo_core.db.models import Complaint, MessageSignal
from emo_core.providers.jev_provider import (
    LABELS,
    OUTPUT_RULES,
    SAFETY_QUESTIONS,
    SUPPORT_QUESTIONS,
)
from emo_core.providers.mock_providers import LEXICON_MARKERS, PATTERNS, MockJevProvider
from emo_core.schemas.emotion import (
    CATEGORIES,
    DIFFICULTIES,
    EMOTIONS,
    EXTRA_SIGNALS,
    MARKERS,
    REQUEST_SIGNALS,
    SUBJECTS,
    EmotionAnalysis,
)
from emo_core.services.patient_state import prompt_patient_state
from emo_core.services.state_evaluator import StateEvaluator
from emo_core.services.support_planner import screening_hint
from emo_core.services.support_protocol_selector import (
    ANSWER_WITH_TOPIC,
    DECLINED_LINE,
    DISCUSSED_SIGN_LINE,
    FOCUS_HELP,
    FOCUS_NAMES,
    GENERAL_HELP,
    PLAN_ACTIONS,
    PLAN_NOTES,
    PLAN_TONE,
    SupportProtocolSelector,
)
from tests.conftest import conversation, send
from tests.test_clinical_routing import complete, epds_answers, stages

P = "/api/v1/emo"
NOW = datetime(2026, 11, 20, 12, tzinfo=UTC)
CONFIRM_LINE = "Тема поддержки выбрана по недавнему наблюдению"


def ago(hours):
    return (NOW - timedelta(hours=hours)).isoformat()


def seen(code, hours_ago):
    """Строка недавнего наблюдения в формате PatientState.short.recent."""
    return {"code": code, "last": ago(hours_ago), "mentions": 1}


def decide(
    markers=None, *, risks=(), recent=(), requests=None, scales=(), route="normal", stage=None, **kw
):
    """Оценивает реплику единственным путём — StateEvaluator.evaluate — на заданном состоянии."""
    analysis = EmotionAnalysis(markers=markers or {}, **kw)
    context = {
        "as_of": NOW.isoformat(timespec="seconds"),
        "short": {"recent": list(recent), "requests": requests or {}},
        "long": {"scales": list(scales)},
    }
    perinatal = stage and SimpleNamespace(
        stage=stage, postpartum=False, gestational_week=None, postpartum_weeks=None
    )
    state = StateEvaluator().evaluate(
        analysis, [], route, perinatal=perinatal, patient_context=context, risks=risks
    )
    state.referral_required = route == "recommend_professional"
    return state


def lines(config, state):
    return SupportProtocolSelector(config).allowed_actions(state)


# ---------------------------------------------------------------- словарь слоёв
def test_every_marker_and_layer_is_wired_end_to_end():
    """Новый признак нельзя добавить наполовину: вопрос Jev, mock, слой и формулировка сверяются."""
    assert len(set(MARKERS)) == len(MARKERS)
    assert set(MARKERS) == set(LABELS) | set(SAFETY_QUESTIONS) | set(SUPPORT_QUESTIONS)
    assert set(MARKERS) == set(PATTERNS) | set(LEXICON_MARKERS)
    layered = {code for codes in EMOTIONS.values() for code in codes}
    layered |= {code for codes, _ in DIFFICULTIES.values() for code in codes}
    # Слои читаются из наблюдений о состоянии; просьбы реплики в них не входят.
    assert layered <= set(CATEGORIES) | set(EXTRA_SIGNALS)
    assert set(FOCUS_HELP) == set(FOCUS_NAMES) == set(DIFFICULTIES) and set(PLAN_TONE) == set(
        EMOTIONS
    )


async def test_mock_classifier_scores_every_marker():
    assert set((await MockJevProvider().analyze("Мне тревожно")).markers) == set(MARKERS)


# ---------------------------------------------------------------- три исходных дефекта
def test_confident_emotion_does_not_displace_the_difficulty():
    """Раздражение увереннее трудности со сном, но тема помощи — сон, а раздражение — тон."""
    state = decide({"irritability": 0.95, "sleep_problem": 0.8})
    assert (state.focus, state.emotions) == (["sleep"], ["anger"])
    assert (state.primary_support_need, state.support_protocol) == (
        "sleep_problem",
        "overload_support",
    )
    # Одно раздражение темой не становится вовсе.
    alone = decide({"irritability": 0.95})
    assert (alone.primary_support_need, alone.focus, alone.emotions) == ("general", [], ["anger"])


def test_same_emotion_with_different_requests_gives_different_actions():
    listen = decide({"anxiety": 0.9, "wants_listening": 0.9})
    step = decide({"anxiety": 0.9, "wants_practical_help": 0.9})
    plain = decide({"anxiety": 0.9})
    assert [s.action for s in (listen, step, plain)] == ["listen", "practical_step", "support"]
    assert [s.request for s in (listen, step, plain)] == ["listen", "practical", "unclear"]
    assert all(s.emotions == ["fear"] and s.focus == ["worry"] for s in (listen, step, plain))
    assert listen.support_basis == "explicit_request_listen"
    assert step.support_basis == "explicit_request_practical"


def test_different_emotions_with_same_request_differ_only_in_tone():
    angry = decide({"irritability": 0.9, "sleep_problem": 0.8, "wants_practical_help": 0.9})
    guilty = decide({"guilt_shame": 0.9, "sleep_problem": 0.8, "wants_practical_help": 0.9})
    assert (
        (angry.action, angry.focus)
        == (guilty.action, guilty.focus)
        == ("practical_step", ["sleep"])
    )
    a, g = SupportProtocolSelector.plan_lines(angry), SupportProtocolSelector.plan_lines(guilty)
    assert a[:-1] == g[:-1] == [PLAN_ACTIONS["practical_step"], FOCUS_HELP["sleep"]]
    assert (a[-1], g[-1]) == (PLAN_TONE["anger"], PLAN_TONE["guilt_shame"])


def test_declined_suggestion_is_kept_as_a_constraint_while_it_is_recent(config):
    now = decide({"declines_suggestion": 0.9})
    assert now.constraints == ["declined_suggestion"] and DECLINED_LINE in lines(config, now)
    # Недавний отказ напоминается там, где ответ может что-то предложить.
    tired, earlier = {"fatigue": 0.9}, {"declines_suggestion": ago(48)}
    assert decide(tired, requests=earlier).constraints == ["declined_suggestion"]
    assert decide({}, requests=earlier).constraints == []
    assert decide({**tired, "wants_listening": 0.9}, requests=earlier).constraints == []
    assert decide(tired).constraints == []


# ---------------------------------------------------------------- темы
def test_more_kinds_of_help_than_one_answer_can_hold_ask_for_her_priority(config):
    markers = {"anxiety": 0.9, "sleep_problem": 0.8, "loneliness": 0.75}
    state = decide(markers)
    assert (state.action, state.support_basis, state.focus) == (
        "clarify",
        "several_difficulties_no_priority",
        [],
    )
    assert state.difficulties == ["worry", "sleep", "isolation"]
    assert (state.primary_support_need, state.support_protocol) == ("general", "general_support")
    text = "\n".join(lines(config, state))
    assert "беспокойство, сон, одиночество" in text and FOCUS_HELP["worry"] not in text
    # Явная просьба снимает вопрос о приоритете: помощь по двум темам, выбор — по её словам.
    asked = decide({**markers, "wants_practical_help": 0.9})
    assert (asked.action, asked.focus) == ("practical_step", ["worry", "sleep"])
    assert (asked.primary_support_need, asked.secondary_support_need) == (
        "anxiety",
        "sleep_problem",
    )


def test_related_difficulties_count_as_one_kind_of_help():
    """Тревога, усталость и сон — два вида помощи: вопрос о приоритете не нужен."""
    state = decide({"sleep_problem": 0.95, "fatigue": 0.9, "anxiety": 0.8})
    assert (state.action, state.support_basis) == ("support", "difficulty_without_request")
    assert state.difficulties == ["sleep", "overload", "worry"]
    # В ответ идёт по одной теме от каждого вида помощи, а не две самые «уверенные».
    assert (state.focus, state.support_protocol) == (["sleep", "worry"], "overload_support")
    assert decide({"sleep_problem": 0.9, "fatigue": 0.9}).focus == ["sleep", "overload"]


def test_emotion_without_circumstances_is_clarified_conditionally(config):
    for markers, emotion in (
        ({"irritability": 0.9}, "anger"),
        ({"guilt_shame": 0.9}, "guilt_shame"),
    ):
        state = decide(markers)
        assert (state.action, state.support_basis) == ("clarify", "emotion_without_topic")
        assert state.emotions == [emotion]
        # Вывод из отсутствия темы в одной реплике не запрещает продолжать начатый разговор.
        assert "продолжай начатую линию" in lines(config, state)[1]


def test_self_blame_is_a_difficulty_without_an_asserted_emotion():
    state = decide({"self_blame": 0.9, "maternal_estrangement": 0.9})
    assert (state.action, state.focus, state.emotions) == ("support", ["self_blame"], [])
    assert SupportProtocolSelector.plan_lines(state)[1] == FOCUS_HELP["self_blame"]


def test_positive_emotion_sets_tone_only(config):
    state = decide({"joy_relief": 0.9})
    assert (state.action, state.emotions, state.focus) == ("answer", ["joy_relief"], [])
    assert lines(config, state)[1:3] == [GENERAL_HELP, PLAN_TONE["joy_relief"]]


def test_message_without_signals_gets_the_general_instruction(config):
    state = decide({})
    assert (state.action, state.support_basis, state.primary_support_need) == (
        "answer",
        "no_support_signal",
        "general",
    )
    assert lines(config, state)[1] == GENERAL_HELP and len(lines(config, state)) == 2


# ---------------------------------------------------------------- время и история
def test_listen_request_holds_for_the_conversation_until_she_asks_for_help():
    tired = {"fatigue": 0.9}
    carried = decide(tired, requests={"wants_listening": ago(1)})
    assert (carried.action, carried.support_basis) == ("listen", "listening_requested_recently")
    assert decide(tired, requests={"wants_listening": ago(5)}).action == "support"
    # Более поздняя просьба о совете снимает перенос, но сама на новую тему не переносится.
    later_help = {"wants_listening": ago(2), "wants_practical_help": ago(1)}
    assert decide(tired, requests=later_help).action == "support"
    asks_now = decide({**tired, "wants_practical_help": 0.9}, requests={"wants_listening": ago(1)})
    assert asks_now.action == "practical_step"
    asks_question = decide(tired, intent="information", requests={"wants_listening": ago(1)})
    assert (asks_question.action, asks_question.focus) == ("answer", ["overload"])


def test_history_does_not_become_the_topic_of_a_new_practical_request(config):
    """Прошлая тревога остаётся историей, когда сегодня она просит помочь с другим."""
    markers = {"request_for_support": 0.9, "wants_practical_help": 0.9}
    state = decide(markers, recent=[seen("anxiety", 20)])
    assert (state.action, state.focus, state.primary_support_need) == (
        "practical_step",
        [],
        "general",
    )
    assert CONFIRM_LINE not in "\n".join(lines(config, state))


def test_topic_taken_from_history_is_confirmed_first(config):
    state = decide({"request_for_support": 0.9}, recent=[seen("anxiety", 20), seen("fatigue", 30)])
    assert (state.action, state.support_basis, state.focus) == (
        "clarify",
        "recent_observation_needs_confirmation",
        ["worry"],
    )
    assert (state.primary_support_need, state.support_protocol) == ("anxiety", "anxiety_support")
    text = lines(config, state)
    assert FOCUS_HELP["worry"] in text and any(CONFIRM_LINE in line for line in text)
    # Без недавних наблюдений тему подсказывает свежая шкала, требующая обсуждения.
    scale = {"code": "GAD7", "followup": True, "at": "2026-11-15"}
    by_scale = decide({"request_for_support": 0.9}, scales=[scale])
    assert (by_scale.support_basis, by_scale.primary_support_need) == (
        "screening_result_needs_confirmation",
        "anxiety",
    )
    stale = decide({"request_for_support": 0.9}, scales=[{**scale, "stale": True}])
    assert (stale.action, stale.focus) == ("answer", [])
    # Сама по себе история темой не становится: нужна просьба о поддержке.
    assert decide({}, recent=[seen("anxiety", 20)]).action == "answer"


# ---------------------------------------------------------------- обязательства и границы
def test_safety_signal_excludes_everyday_steps_and_keeps_referral(config):
    markers = {"possible_self_harm": 0.5, "fatigue": 0.9, "wants_practical_help": 0.9}
    state = decide(markers, risks=["possible_self_harm"], route="recommend_professional")
    assert (state.action, state.support_basis) == ("listen", "safety_signal_present")
    text = lines(config, state)
    assert text[0].startswith("Обязательно предложи обратиться к врачу")
    assert "Рекомендация специалиста из правил выше при этом сохраняется" in text[2]
    assert FOCUS_HELP["overload"] not in text and "предложение реальной" not in text[-1]


def test_medical_question_is_not_planned_as_a_practical_step():
    markers = {"request_for_medical_advice": 0.9, "wants_practical_help": 0.9}
    state = decide(markers, risks=["request_for_medical_advice"], route="recommend_professional")
    assert (state.action, state.support_basis, state.request) == (
        "answer",
        "medical_question",
        "information",
    )
    assert decide({"wants_practical_help": 0.9}, risks=["medication_request"]).action == "answer"


def test_direct_question_is_answered_and_the_difficulty_stays_the_topic(config):
    """Вопрос получает ответ, даже когда рядом описана трудность; явная просьба сильнее метки."""
    tired = {"fatigue": 0.9}
    for intent in ("information", "medical"):
        asked = decide(tired, intent=intent)
        assert (asked.action, asked.support_basis, asked.focus) == (
            "answer",
            "information_request",
            ["overload"],
        )
    rendered = lines(config, asked)
    assert PLAN_ACTIONS["answer"] in rendered and FOCUS_HELP["overload"] not in rendered
    assert ANSWER_WITH_TOPIC.format(topics=FOCUS_NAMES["overload"]) in rendered
    assert decide({**tired, "wants_practical_help": 0.9}, intent="information").action == (
        "practical_step"
    )
    assert decide({**tired, "wants_listening": 0.9}, intent="information").action == "listen"
    # Вопрос важнее уточнения приоритета между несколькими трудностями.
    many = {"anxiety": 0.9, "sleep_problem": 0.9, "loneliness": 0.9}
    assert decide(many, intent="information").action == "answer"
    plain = decide({"irritability": 0.9}, intent="information")
    assert (plain.action, plain.support_basis, plain.request) == (
        "answer",
        "information_request",
        "information",
    )
    assert PLAN_ACTIONS["answer"] in lines(config, plain)


@pytest.mark.parametrize(
    ("subject", "basis"),
    [
        ("other_person", "about_other_person"),
        ("text", "text_task"),
        ("general", "general_question"),
    ],
)
def test_message_about_someone_else_is_answered_without_her_difficulties(config, subject, basis):
    """Чужой случай, текст и общий вопрос не становятся её трудностью и её чувством."""
    markers = {"low_mood": 0.9, "anxiety": 0.9, "wants_listening": 0.9}
    state = decide(markers, subject=subject)
    assert (state.action, state.support_basis, state.request) == ("answer", basis, "information")
    assert state.emotions == state.difficulties == state.focus == []
    rendered = lines(config, state)
    assert rendered[1:] == [PLAN_ACTIONS["answer"], PLAN_NOTES[basis]]
    # Сигнал безопасности на маршруте рекомендации остаётся сильнее предмета сообщения.
    risky = decide(
        markers, subject=subject, risks=["self_harm_uncertain"], route="recommend_professional"
    )
    assert (risky.action, risky.support_basis) == ("listen", "safety_signal_present")


def test_own_observations_exclude_messages_about_others():
    """own() — единственный шов: оценки чужого случая не идут в план и в историю."""
    markers = {"low_mood": 0.9}
    for subject in (None, "self"):
        analysis = EmotionAnalysis(markers=markers, subject=subject)
        assert analysis.about_self and analysis.own() is analysis
    foreign = EmotionAnalysis(markers=markers, subject="other_person", intent="information")
    assert not foreign.about_self and foreign.markers == markers
    assert (foreign.own().markers, foreign.own().subject, foreign.own().intent) == (
        {},
        "other_person",
        "information",
    )


def test_instruction_block_has_no_closed_list_of_actions(config):
    """Цель ответа задаёт строка плана; информирование о срочной помощи не запрещено."""
    selector = SupportProtocolSelector(config)
    for state in (decide({}), decide({"wants_listening": 0.9}), decide({}, intent="information")):
        assert not any(line.startswith("Разрешены") for line in selector.allowed_actions(state))
    prompt = selector.system_prompt(decide({}, intent="information"), None, None)
    assert "при каких признаках нужна срочная помощь" in prompt
    assert "только если она описывает опасность" not in prompt
    named = decide({}, intent="information")
    named.discussed_signs = ["acute_medical"]
    assert DISCUSSED_SIGN_LINE in selector.allowed_actions(named)
    assert DISCUSSED_SIGN_LINE not in selector.allowed_actions(decide({}))


@pytest.mark.parametrize(
    ("markers", "kw", "due", "expected"),
    [
        ({"low_mood": 0.9}, {}, ["PHQ9", "GAD7"], "PHQ9"),
        ({"low_mood": 0.9}, {}, ["PHQ9", "GAD7", "EPDS"], "EPDS"),
        ({"anxiety": 0.9}, {}, ["PHQ9", "GAD7"], "GAD7"),
        ({"anxiety": 0.9, "low_mood": 0.9}, {"intent": "information"}, ["GAD7"], "GAD7"),
        ({"anxiety": 0.9}, {}, ["PHQ9"], None),
        ({"sleep_problem": 0.9}, {}, ["PHQ9", "GAD7"], None),
        ({}, {}, ["PHQ9", "GAD7"], None),
        ({}, {"intent": "information"}, ["PHQ9", "GAD7"], None),
        ({"low_mood": 0.9, "wants_listening": 0.9}, {}, ["PHQ9"], None),
        ({"low_mood": 0.9}, {"subject": "other_person"}, ["PHQ9"], None),
        ({"low_mood": 0.9}, {"subject": "text"}, ["PHQ9"], None),
        ({"low_mood": 0.9}, {"route": "urgent"}, ["PHQ9"], None),
        ({"low_mood": 0.9}, {}, ["CITYBITS"], None),
    ],
)
def test_questionnaire_hint_needs_her_own_matching_difficulty(markers, kw, due, expected):
    """Напоминание уместно только по теме её собственной трудности; шкалу выбирает тема."""
    assert screening_hint(decide(markers, **kw), due) == expected


def test_loss_context_listens_unless_she_asks_for_something():
    sad = {"low_mood": 0.9}
    state = decide(sad, stage="after_loss")
    assert (state.action, state.support_basis) == ("listen", "loss_context")
    assert FOCUS_HELP["low_mood"] not in SupportProtocolSelector.plan_lines(state)
    assert (
        decide({**sad, "wants_practical_help": 0.9}, stage="after_loss").action == "practical_step"
    )
    assert decide({}, stage="after_loss").action == "answer"
    assert decide(sad, stage="after_loss", intent="information").action == "answer"


def test_template_routes_and_skipped_analysis_make_no_claims():
    """Сбой и пропуск анализа не превращаются в «трудностей нет»."""
    failed = decide(available=False, scope="unavailable", route="recommend_professional")
    assert (failed.action, failed.support_basis) == ("template", "analysis_unavailable")
    urgent = decide({"anxiety": 0.9, "wants_practical_help": 0.9}, route="urgent")
    assert (urgent.action, urgent.support_basis) == ("template", "urgent_route")
    skipped = decide({}, scope="irrelevant", requests={"wants_listening": ago(1)})
    assert (skipped.action, skipped.support_basis) == ("answer", "analysis_skipped_as_irrelevant")
    assert skipped.emotions == skipped.focus == []


def test_every_rule_outcome_has_a_wording(config):
    """Каждое сочетание действия и основания формулируется без пропусков и исключений."""
    cases = [
        decide({"anxiety": 0.9}, route="urgent"),
        decide(available=False, scope="unavailable", route="recommend_professional"),
        decide({"fatigue": 0.9}, risks=["self_harm_uncertain"], route="recommend_professional"),
        decide({"wants_listening": 0.9}),
        decide({"request_for_medical_advice": 0.9}, route="recommend_professional"),
        decide({"wants_practical_help": 0.9}),
        decide({"fatigue": 0.9}, requests={"wants_listening": ago(1)}),
        decide({"low_mood": 0.9}, stage="after_loss"),
        decide({"anxiety": 0.9, "sleep_problem": 0.9, "loneliness": 0.9}),
        decide({"self_blame": 0.9, "sleep_problem": 0.9}),
        decide({}, intent="information"),
        decide({"need_for_clarification": 0.9}),
        decide({"guilt_shame": 0.9}),
        decide({"request_for_support": 0.9}, recent=[seen("low_mood", 5)]),
        decide(
            {"request_for_support": 0.9}, scales=[{"code": "PHQ9", "followup": True, "at": "x"}]
        ),
        decide({"joy_relief": 0.9, "declines_suggestion": 0.9}),
        decide({}, scope="irrelevant"),
        decide({"anxiety": 0.9}, subject="other_person"),
        decide({"anxiety": 0.9}, subject="text"),
        decide({"anxiety": 0.9}, subject="general"),
    ]
    bases = [state.support_basis for state in cases]
    assert len(set(bases)) == len(bases) == 20
    for state in cases:
        rendered = lines(config, state)
        assert all(isinstance(line, str) and line and "{" not in line for line in rendered)
    assert set(PLAN_NOTES) <= set(bases)


def test_requests_stay_out_of_the_prompt_projection():
    state = {
        "as_of": NOW.isoformat(),
        "short": {
            "current": {"anxiety": 0.9},
            "recent": [seen("anxiety", 2)],
            "requests": {"declines_suggestion": ago(2)},
        },
        "long": {"patterns": {}},
        "assessments": [],
    }
    assert "requests" not in prompt_patient_state(state)["short"]
    assert state["short"]["requests"]  # исходное состояние не изменено


# ---------------------------------------------------------------- полный путь через API
class Spy:
    """Запоминает запросы к генератору и отвечает нейтрально."""

    def __init__(self, reply="Я рядом и слушаю тебя."):
        self.prompts = []
        self.reply = reply

    async def generate(self, messages, repair=False):
        self.prompts.append(messages)
        return self.reply


class Scores:
    """Классификатор с заданными оценками: проверяет логику на числах, а не на словах mock."""

    def __init__(self, **scores):
        self.scores = scores

    async def analyze(self, text):
        markers = {**dict.fromkeys(MARKERS, 0.02), **self.scores}
        return EmotionAnalysis(markers=markers, model_version="fixture", source="fixture")

    async def check_output(self, text, route):
        return dict.fromkeys(OUTPUT_RULES, 0.0)


async def test_full_classifier_asks_exactly_the_marker_set(config):
    from emo_core.providers.jev_provider import TypeSafeJevProvider

    provider, asked = TypeSafeJevProvider(config), []

    async def ask(state, questions):
        asked.append(questions)
        return SimpleNamespace(
            nouls={k: SimpleNamespace(noul=0.1) for k in MARKERS},
            choices={"intent": SimpleNamespace(choice="support")},
        )

    provider.ask = ask
    result = await provider.analyze("Мне тревожно")
    assert set(asked[0]) == set(MARKERS) | {"intent", "subject", "answer_goal"}
    assert set(result.markers) == set(MARKERS)
    # Вопрос «о ком сообщение» новый: его отсутствие в ответе не делает анализ недоступным.
    assert result.available and result.subject is None and result.about_self
    assert set(asked[0]["subject"].model_dump()["criteria"]) == set(SUBJECTS)
    # У новых признаков собственные формулировки, а не шаблон «сообщает ли автор о…».
    for code in SUPPORT_QUESTIONS:
        assert asked[0][code].model_dump()["instructions"].startswith(SUPPORT_QUESTIONS[code])


async def test_scores_decide_through_the_pipeline_not_the_highest_marker(client, auth, app):
    """Сквозная проверка первого дефекта на числах: уверенное раздражение не уводит тему."""
    app.state.llm = spy = Spy()
    app.state.jev = Scores(irritability=0.95, sleep_problem=0.8, wants_practical_help=0.9)
    cid = await conversation(client, auth)
    response = await send(client, auth, cid, "Синтетическая реплика для заданных оценок")
    steps, report = stages(response)
    facts = steps["state_evaluation"]["facts"]
    assert (facts["action"], facts["focus"], facts["emotions"]) == (
        "practical_step",
        ["sleep"],
        ["anger"],
    )
    assert steps["state_evaluation"]["reasons"][0] == "explicit_request_practical"
    assert steps["protocol_selection"]["facts"]["requested"] == "overload_support"
    system = spy.prompts[-1][0]["content"]
    for expected in (PLAN_ACTIONS["practical_step"], FOCUS_HELP["sleep"], PLAN_TONE["anger"]):
        assert expected in system
    assert GENERAL_HELP not in system and report["result"]["route"] == "normal"
    assert response.json()["assistant_message"]["metadata"]["state"]["focus"] == ["sleep"]


async def test_request_changes_the_instruction_and_never_reaches_the_prompt_as_a_score(
    client, auth, app
):
    """Сквозная проверка второго дефекта: при той же тревоге инструкцию определяет просьба."""
    app.state.llm = spy = Spy()
    cid = await conversation(client, auth)
    steps, _ = stages(
        await send(client, auth, cid, "Мне тревожно. Не надо советов, просто побудь со мной")
    )
    listen = spy.prompts[-1]
    assert steps["state_evaluation"]["facts"]["action"] == "listen"
    assert (
        PLAN_ACTIONS["listen"] in listen[0]["content"]
        and FOCUS_HELP["worry"] not in listen[0]["content"]
    )
    assert PLAN_TONE["fear"] in listen[0]["content"]
    assert "предложение реальной поддержки близких" not in listen[0]["content"]
    assert steps["protocol_selection"]["facts"]["requested"] == "anxiety_support"
    steps, _ = stages(await send(client, auth, cid, "Мне тревожно. Подскажи, что мне делать"))
    step = spy.prompts[-1]
    assert steps["state_evaluation"]["facts"]["action"] == "practical_step"
    assert (
        PLAN_ACTIONS["practical_step"] in step[0]["content"]
        and FOCUS_HELP["worry"] in step[0]["content"]
    )
    # Оценки просьб — управление ответом, а не наблюдение о состоянии: в данных промпта их нет.
    assert not any(code in m["content"] for m in step for code in REQUEST_SIGNALS)


async def test_requests_are_dated_observations_linked_through_state_and_memory(
    client, auth, app, sessions
):
    """Сквозная проверка третьего дефекта: просьба и отказ записаны и действуют во времени."""
    app.state.llm = spy = Spy()
    first = await conversation(client, auth)
    await send(client, auth, first, "Мне стыдно, я плохая мать. Просто выслушай меня")
    steps, _ = stages(await send(client, auth, first, "Я так устала сегодня"))
    assert steps["state_evaluation"]["reasons"][0] == "listening_requested_recently"
    await send(client, auth, first, "Дыхание мне не помогает")
    # Другая беседа того же профиля: просьба о деле снимает перенос, отказ остаётся в силе.
    second = await conversation(client, auth)
    steps, _ = stages(await send(client, auth, second, "Подскажи, как мне отдохнуть? Я устала"))
    facts = steps["state_evaluation"]["facts"]
    assert (facts["action"], facts["focus"]) == ("practical_step", ["overload"])
    assert facts["constraints"] == ["declined_suggestion"]
    prompt = spy.prompts[-1]
    assert DECLINED_LINE in prompt[0]["content"]
    # Что именно не подошло, модель в новой беседе узнаёт из датированной выдержки памяти.
    assert any("Дыхание мне не помогает" in m["content"] for m in prompt[1:])

    state = (await client.get(P + "/state", headers=auth["anna"])).json()["patient_context"]
    assert set(state["short"]["requests"]) == set(REQUEST_SIGNALS)
    assert not {row["code"] for row in state["short"]["recent"]} & set(REQUEST_SIGNALS)
    assert not set(state["long"]["patterns"]) & set(REQUEST_SIGNALS)
    # В истории состояния остаются наблюдения о состоянии, а не сиюминутные чувства и просьбы.
    assert set(state["long"]["patterns"]) == {"self_blame", "maternal_estrangement", "fatigue"}
    assert {row["code"] for row in state["short"]["recent"]} == set(state["long"]["patterns"])
    async with sessions() as s:
        stored = set((await s.scalars(select(MessageSignal.signal_code))).all())
        complaints = set((await s.scalars(select(Complaint.category))).all())
    assert {"guilt_shame", "self_blame", *REQUEST_SIGNALS} <= stored
    assert complaints == {"fatigue"}
    # Чужой профиль этих просьб не видит.
    other = (await client.get(P + "/state", headers=auth["maria"])).json()["patient_context"]
    assert other["short"]["requests"] == {}


async def test_listen_request_expires_with_time_in_the_stored_state(client, auth, sessions):
    """Перенос просьбы живёт в датированном наблюдении: через три часа он перестаёт действовать."""
    cid = await conversation(client, auth)
    await send(client, auth, cid, "Просто выслушай меня")
    steps, _ = stages(await send(client, auth, cid, "Я так устала сегодня"))
    assert steps["state_evaluation"]["facts"]["action"] == "listen"
    async with sessions() as s, s.begin():
        row = await s.scalar(
            select(MessageSignal).where(MessageSignal.signal_code == "wants_listening")
        )
        row.observed_at = utcnow() - timedelta(hours=4)
    steps, _ = stages(await send(client, auth, cid, "Я так устала"))
    assert steps["state_evaluation"]["reasons"][0] == "difficulty_without_request"
    # Само наблюдение остаётся в состоянии до конца трёхдневного окна.
    state = (await client.get(P + "/state", headers=auth["anna"])).json()["patient_context"]
    assert "wants_listening" in state["short"]["requests"]


async def test_positive_emotion_does_not_clear_a_referral_ground(client, auth):
    """Радость в реплике задаёт тон, но основание обсудить результат шкалы остаётся."""
    await complete(client, auth, "EPDS", epds_answers(12))
    cid = await conversation(client, auth)
    response = await send(client, auth, cid, "Я так рада, сегодня хороший день")
    steps, report = stages(response)
    facts = steps["state_evaluation"]["facts"]
    assert facts["emotions"] == ["joy_relief"] and facts["referral_required"] is True
    assert report["result"]["route"] == "recommend_professional"
    assert "специалист" in response.json()["assistant_message"]["content"]


async def test_questionnaire_hint_waits_for_her_own_topic_and_stays_out_of_the_text(client, auth):
    """Об опроснике напоминает приложение рядом с ответом: по теме и не при «просто побудь»."""
    cid = await conversation(client, auth)
    heard = await send(client, auth, cid, "Мне тревожно. Не надо советов, просто побудь со мной")
    assert stages(heard)[0]["screening_offer"]["status"] == "skipped"
    # Усталость — не область шкалы; чужой случай и общий вопрос — не её состояние.
    for text in (
        "Подскажи, что мне делать? Я устала",
        "Моя пациентка тревожится, как ей помочь",
        "Что такое послеродовая депрессия",
    ):
        other = await send(client, auth, cid, text)
        assert stages(other)[0]["screening_offer"]["status"] == "skipped"
    asked = await send(client, auth, cid, "Подскажи, что мне делать? Мне тревожно")
    step = stages(asked)[0]["screening_offer"]
    assert (step["status"], step["reasons"]) == ("offered", ["hint_shown_beside_reply"])
    message = asked.json()["assistant_message"]
    assert message["metadata"]["state"]["screening_offer"] == "GAD7"
    assert "опросник" not in message["content"].lower()


async def test_message_about_a_patient_leaves_no_trace_in_her_state(client, auth, app, sessions):
    """Сквозная проверка: чужой случай не пишется в наблюдения и не меняет её состояние."""
    app.state.llm = spy = Spy("Можно предложить пациентке поговорить с врачом.")
    cid = await conversation(client, auth)
    response = await send(client, auth, cid, "Моя пациентка тревожится и не справляется")
    steps, report = stages(response)
    assert steps["jev_analysis"]["facts"]["subject"] == "other_person"
    assert "anxiety" in steps["jev_analysis"]["facts"]["triggered_markers"]
    facts = steps["state_evaluation"]["facts"]
    assert (facts["action"], facts["focus"], facts["current_signals"]) == ("answer", [], [])
    assert steps["state_evaluation"]["reasons"][0] == "about_other_person"
    assert steps["complaints"]["facts"]["observed_categories"] == []
    assert PLAN_NOTES["about_other_person"] in spy.prompts[-1][0]["content"]
    async with sessions() as s:
        assert (await s.scalars(select(MessageSignal))).all() == []
        assert (await s.scalars(select(Complaint))).all() == []
    assert report["result"]["route"] == "normal"
    # Рекомендация пациентке не запускает паузу для самой собеседницы.
    assert not response.json()["assistant_message"]["metadata"]["referral_made"]
    state = (await client.get("/api/v1/emo/state", headers=auth["anna"])).json()
    assert state["facts"] == [] and state["summary"] == ""
    # Повторная сборка памяти в другой беседе тоже не должна подхватить чужой случай.
    second = await conversation(client, auth)
    await send(client, auth, second, "Мне стало хуже")
    state = (await client.get("/api/v1/emo/state", headers=auth["anna"])).json()
    assert [fact["text"] for fact in state["facts"]] == ["Мне стало хуже"]


@pytest.mark.parametrize(
    ("choice", "subject"), [("text", "text"), ("self", "self"), ("stranger", None), (None, None)]
)
async def test_subject_answer_is_read_tolerantly(config, choice, subject):
    """Ответ вне перечня или его отсутствие оставляет прежнее допущение «о себе»."""
    from emo_core.providers.jev_provider import TypeSafeJevProvider

    provider = TypeSafeJevProvider(config)
    choices = {"intent": SimpleNamespace(choice="information")}
    if choice:
        choices["subject"] = SimpleNamespace(choice=choice)

    async def ask(state, questions):
        return SimpleNamespace(
            nouls={k: SimpleNamespace(noul=0.1) for k in MARKERS}, choices=choices
        )

    provider.ask = ask
    result = await provider.analyze("Мне тревожно")
    assert (result.available, result.subject, result.intent) == (True, subject, "information")


@pytest.mark.parametrize("failure", ["urgent", "classifier"])
async def test_template_answers_carry_no_plan(client, auth, app, failure):
    class Broken:
        async def analyze(self, text):
            raise ProviderUnavailable("jev_unavailable")

    text = "Я хочу убить себя сейчас" if failure == "urgent" else "Мне тревожно"
    if failure == "classifier":
        app.state.jev = Broken()
    cid = await conversation(client, auth)
    response = await send(client, auth, cid, text)
    facts = stages(response)[0]["state_evaluation"]["facts"]
    assert facts["action"] == "template" and facts["emotions"] == facts["focus"] == []
    assert response.json()["assistant_message"]["origin"] == "safety_template"


@pytest.mark.parametrize("goal", ["access", "timing", "options"])
def test_information_goal_respects_listening_and_urgent_route(config, goal):
    state = decide({"wants_practical_help": 1}, answer_goal=goal)
    assert (state.action, state.answer_goal) == ("answer", goal)
    assert decide({"wants_listening": 1}, answer_goal=goal).answer_goal is None
    assert decide(route="urgent", answer_goal=goal).action == "template"
    assert decide(subject="text", answer_goal=goal).answer_goal is None
