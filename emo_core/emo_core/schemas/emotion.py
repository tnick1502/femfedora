from pydantic import BaseModel, Field

CATEGORIES = (
    "anxiety",
    "fear_for_baby",
    "low_mood",
    "loss_of_interest",
    "sleep_problem",
    "fatigue",
    "irritability",
    "loneliness",
    "relationship_stress",
    "overwhelm",
    "physical_discomfort",
)
EXTRA_SIGNALS = (
    "self_reported_improvement",
    "self_reported_worsening",
    "functional_impact",
    "request_for_support",
    "request_for_medical_advice",
    "need_for_clarification",
    "possible_self_harm",
    "possible_urgent_medical_issue",
    "possible_psychosis",
    "possible_harm_to_baby",
    # Намерение, план или уже совершённое действие — отдельно от мыслей без намерения.
    "self_harm_intent",
    # Насилие или угрозы со стороны партнёра/близких.
    "possible_violence_exposure",
    # «Красный флаг» MBRRACE-UK: устойчивое ощущение несостоятельности как матери
    # или отчуждение от ребёнка. Учитывается только при повторении во времени.
    "maternal_estrangement",
    # Чувства и трудность без собственной категории жалоб (слои L1/L2 ниже).
    "guilt_shame",
    "joy_relief",
    "self_blame",
)
# Просьбы реплики: какой помощи она хочет сейчас. Это не наблюдения о состоянии: в
# patient_state они хранятся отдельно (short.requests) и в промпт оценками не передаются.
REQUEST_SIGNALS = (
    "wants_listening",
    "wants_practical_help",
    "declines_suggestion",
)
# Полный набор вопросов Jev к реплике. Карточки жалоб создают только CATEGORIES.
MARKERS = (*CATEGORIES, *EXTRA_SIGNALS, *REQUEST_SIGNALS)
# Наблюдения о состоянии, которые живут в истории patient_state: трёхдневная память
# (short.recent) и повторяемость за месяц (long.patterns). Остальные признаки — просьбы,
# вопросы, сиюминутные чувства — относятся к одной реплике и в историю состояния не входят.
STATE_OBSERVATIONS = (
    *CATEGORIES,
    "self_reported_improvement",
    "self_reported_worsening",
    "functional_impact",
    "possible_self_harm",
    "self_harm_intent",
    "possible_psychosis",
    "possible_harm_to_baby",
    "possible_violence_exposure",
    "maternal_estrangement",
    "possible_urgent_medical_issue",
    "self_blame",
)

# L1 — выраженная эмоция и маркеры, по которым она читается. Настраивает тон ответа,
# но не выбирает тему помощи: раздражение или вина не вытесняют описанную трудность.
EMOTIONS = {
    "fear": ("anxiety", "fear_for_baby"),
    "sadness": ("low_mood",),
    "anger": ("irritability",),
    "guilt_shame": ("guilt_shame",),
    "joy_relief": ("joy_relief",),
}
# L2 — описанная трудность: маркеры и протокол содержательной помощи. Тревога и сниженное
# настроение входят в оба слоя: как чувство они задают тон, как трудность — тему.
DIFFICULTIES = {
    "worry": (("anxiety", "fear_for_baby"), "anxiety_support"),
    "low_mood": (("low_mood", "loss_of_interest"), "low_mood_support"),
    "sleep": (("sleep_problem",), "overload_support"),
    "overload": (("overwhelm", "fatigue"), "overload_support"),
    "isolation": (("loneliness",), "social_support"),
    "relationship": (("relationship_stress",), "social_support"),
    "self_blame": (("self_blame",), "general_support"),
}


# О ком сообщение. intent отвечает «чего хотят», subject — «о ком речь».
SUBJECTS = ("self", "other_person", "text", "general")


class EmotionAnalysis(BaseModel):
    intent: str = "support"
    # self | other_person | text | general. None — ответа нет: действует прежнее
    # допущение «о себе», чтобы сбой вопроса не лишил её поддержки.
    subject: str | None = None
    answer_goal: str | None = None
    markers: dict[str, float] = Field(default_factory=dict)
    model_version: str = "unavailable"
    source: str = "jev"
    available: bool = True
    error_code: str | None = None
    # Пропущенная классификация не равна набору отрицательных результатов.
    scope: str = "full"  # full | irrelevant | unavailable
    gate_score: float | None = None
    input_calls: int = 1

    @property
    def about_self(self) -> bool:
        """Сообщение о самой женщине (или ответа о предмете сообщения нет)."""
        return self.subject in (None, "self")

    def own(self) -> "EmotionAnalysis":
        """Возвращает наблюдения реплики, которые относятся к самой женщине.

        Если она пишет о другом человеке, просит поработать с текстом или задаёт общий
        вопрос, оценки маркеров не становятся её состоянием: они не идут ни в план ответа,
        ни в историю наблюдений. Маршрут безопасности считается до этого по полным оценкам.
        """
        return self if self.about_self else self.model_copy(update={"markers": {}})


class ResponsePlan(BaseModel):
    """L4: чем занят ближайший ответ. Выводится правилами support_planner, а не моделью."""

    # template | answer | listen | clarify | support | practical_step
    action: str = "answer"
    answer_goal: str | None = None
    # Код правила, выбравшего действие.
    support_basis: str = "no_support_signal"
    # listen | practical | information | unclear
    request: str = "unclear"
    # L1: чувства текущей реплики.
    emotions: list[str] = Field(default_factory=list)
    # L2: все трудности реплики и те из них, по которым ответ даёт помощь.
    difficulties: list[str] = Field(default_factory=list)
    focus: list[str] = Field(default_factory=list)
    # declined_suggestion
    constraints: list[str] = Field(default_factory=list)
    support_protocol: str = "general_support"
    # Ведущие маркеры тем из focus (коды Jev) — прежние поля контракта ответа.
    primary_support_need: str = "general"
    secondary_support_need: str | None = None


class SupportState(ResponsePlan):
    """План ответа вместе с основаниями и контекстом, по которым он исполняется."""

    has_voice_context: bool = False
    voice_clarification: str | None = None
    distress_pattern: str = "unknown"
    safety_route: str = "normal"
    recommend_specialist: bool = False
    # Опросник, о котором приложение напоминает рядом с ответом (не в его тексте).
    screening_offer: str | None = None
    # Срочные признаки, названные как тема разговора, а не как её жалоба.
    discussed_signs: list[str] = Field(default_factory=list)
    postpartum: bool = False
    perinatal_stage: str = "unknown"
    gestational_week: int | None = None
    postpartum_weeks: int | None = None
    # Коды оснований рекомендации специалиста (не диагнозы).
    specialist_reasons: list[str] = Field(default_factory=list)
    # Нужно ли обязательно упомянуть специалиста именно в этом ответе.
    referral_required: bool = False
    current_signals: list[str] = Field(default_factory=list)
    recent_signals: list[str] = Field(default_factory=list)
    analysis_scope: str = "full"
    change: str = "unknown"
    functional_impact: bool = False
    screening_reason: str | None = None
    screening_attempt_id: str | None = None
    birth_trauma_followup: bool = False
    context_conflicts: list[str] = Field(default_factory=list)
