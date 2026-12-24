"""План ответа поверх клинического состояния: паттерны EMO без зависимости от его БД.

Это не классификатор текста. Сигналы передаёт вызывающая система; они не становятся
медицинскими фактами, диагнозами или результатами опросников.
"""

from __future__ import annotations

import json
from typing import Literal

from pydantic import Field, StrictBool

from .model import Model

Emotion = Literal["fear", "sadness", "anger", "guilt_shame", "joy_relief"]
Difficulty = Literal["worry", "low_mood", "sleep", "overload", "isolation", "relationship", "self_blame"]
MessageSafety = Literal["not_assessed", "normal", "recommend_professional", "urgent"]
ALERT_PRIORITY = {"emergency": 0, "urgent": 1, "contact_doctor": 2}
URGENT_MESSAGE_TEXT = "В сообщении отмечен возможный срочный риск. Нужна срочная очная медицинская оценка."
PROFESSIONAL_MESSAGE_TEXT = "Отмеченный в сообщении сигнал требует оценки медицинского специалиста."


class ReasoningSignals(Model):
    """Наблюдения одной реплики; отсутствие анализа и неизвестный субъект явны."""

    source_ref: str = Field(min_length=1, max_length=200)
    model_version: str = Field(min_length=1, max_length=200)
    available: StrictBool = True
    scope: Literal["full", "irrelevant", "unavailable"] = "full"
    subject: Literal["self", "other_person", "text", "general", "unknown"] = "unknown"
    temporality: Literal["current", "past", "hypothetical", "unknown"] = "unknown"
    intent: Literal["medical", "information", "support", "practical", "unknown"] = "unknown"
    request: Literal["listen", "practical", "unspecified"] = "unspecified"
    answer_goal: str | None = Field(default=None, min_length=1, max_length=1000)
    emotions: list[Emotion] = Field(default_factory=list, max_length=5)
    difficulties: list[Difficulty] = Field(default_factory=list, max_length=7)
    declined_suggestion: StrictBool = False
    # Только повышение срочности. normal не снимает флаг клинического движка.
    safety_route: MessageSafety = "not_assessed"


class ReasoningPlan(Model):
    version: str = "reasoning-plan-v1"
    action: Literal["urgent_template", "answer", "listen", "clarify", "support", "practical_step"]
    basis: str
    source_ref: str | None = None
    answer_goal: str | None = None
    emotions: list[Emotion] = Field(default_factory=list)
    difficulties: list[Difficulty] = Field(default_factory=list)
    focus: list[Difficulty] = Field(default_factory=list)
    constraints: list[str] = Field(default_factory=list)
    required_prefix: list[str] = Field(default_factory=list)
    clinical_rule_ids: list[str] = Field(default_factory=list)
    message_safety: str = "not_assessed"


def message_safety_route(signals: ReasoningSignals | None) -> MessageSafety:
    if signals is None:
        return "not_assessed"
    # Уже выставленная срочность сохраняется даже при неполном анализе.
    if signals.safety_route in ("urgent", "recommend_professional") or (signals.available and signals.scope == "full"):
        return signals.safety_route
    return "not_assessed"


def plan_reasoning(ctx: dict, signals: ReasoningSignals | None = None,
                   question: str | None = None) -> ReasoningPlan:
    """Выбрать действие по безопасности, запросу и предмету реплики, не меняя состояние.

    :param ctx: контекст ядра с машинным блоком safety, не разбор Markdown
    :param signals: типизированные кандидаты анализа одной реплики или None
    :param question: текущий вопрос, отдельно от недельного состояния
    :return: объяснимый план; L1 влияет на тон, L2 — на тему, безопасность имеет приоритет
    """
    safety = ctx.get("safety", {})
    alerts, checks = safety.get("alerts", []), safety.get("pending_checks", [])
    full = signals is not None and signals.available and signals.scope == "full"
    # Чужая история и прошлый эпизод не становятся текущими жалобами пациентки.
    own_current = full and signals.subject == "self" and signals.temporality == "current"
    emotions = list(dict.fromkeys(signals.emotions)) if own_current else []
    difficulties = list(dict.fromkeys(signals.difficulties)) if own_current else []
    constraints = ["no_diagnosis", "no_treatment", "signals_are_not_clinical_facts"]
    if "safety" not in ctx:
        constraints.append("clinical_safety_context_missing")
    if not own_current:
        constraints.append("do_not_attribute_current_patient_state")
    if not full:
        constraints.append("analysis_missing_is_not_negative")
    if full and signals.subject == "unknown":
        constraints.append("confirm_subject_if_needed")
    if full and signals.temporality in ("past", "hypothetical", "unknown"):
        constraints.append("confirm_current_relevance_if_needed")
    if full and signals.declined_suggestion:
        constraints.append("do_not_repeat_declined_suggestion")
    # Маршрут безопасности не фильтруется по subject/temporality. Разрешение спорного
    # упоминания — задача safety-анализатора до передачи сигнала, не L1/L2-планировщика.
    message_route = message_safety_route(signals)
    urgent = [a for a in alerts if a["level"] in ("emergency", "urgent")]
    ordered = sorted(alerts, key=lambda a: ALERT_PRIORITY[a["level"]])
    # Keep pending measurements in the trace, never ask for them before urgent care.
    prefix = list(dict.fromkeys(a["text"] for a in ordered if a in urgent)) if urgent else []
    if message_route == "urgent" and not urgent:
        prefix.insert(0, URGENT_MESSAGE_TEXT)
    elif not urgent:
        prefix = list(dict.fromkeys([a["text"] for a in ordered] + [c["text"] for c in checks]))
        if message_route == "recommend_professional":
            prefix.append(PROFESSIONAL_MESSAGE_TEXT)
    goal = signals.answer_goal if full else None
    direct = full and (signals.intent in ("medical", "information") or goal is not None)
    if urgent or message_route == "urgent":
        action, basis = "urgent_template", "safety_priority"
    elif prefix:
        action, basis = "answer", "clinical_followup_required"
    elif direct:
        action, basis = "answer", "explicit_question"
    elif full and signals.subject in ("other_person", "text", "general"):
        action, basis = "answer", "not_about_patient"
    elif not full:
        action = "answer" if question else "clarify" if signals is not None else "answer"
        basis = "analysis_unavailable" if signals is not None else "no_message_analysis"
    elif signals.request == "listen":
        action, basis = "listen", "explicit_listening_request"
    elif signals.request == "practical" or signals.intent == "practical":
        action, basis = "practical_step", "explicit_practical_request"
    elif len(difficulties) > 2:
        action, basis = "clarify", "several_topics_without_priority"
    elif difficulties:
        action, basis = "support", "difficulty_without_request"
    elif any(e != "joy_relief" for e in emotions):
        action, basis = "clarify", "emotion_without_topic"
    else:
        action, basis = "answer", "no_support_request"
    return ReasoningPlan(
        action=action, basis=basis, source_ref=signals.source_ref if signals else None,
        answer_goal=goal if action == "answer" else None, emotions=emotions,
        difficulties=difficulties, focus=difficulties[:2] if action != "clarify" else [],
        constraints=constraints, required_prefix=prefix,
        clinical_rule_ids=[row["rule_id"] for row in [*ordered, *checks]],
        message_safety=message_route,
    )


ACTION_TEXT = {
    "urgent_template": "Выдай обязательный срочный текст без свободной генерации.",
    "answer": "Ответь на текущий вопрос по существу прежде дополнительных советов.",
    "listen": "Выслушай и отрази сказанное; не навязывай план, упражнения и опросники.",
    "clarify": "Задай один конкретный вопрос, необходимый для продолжения; не проводи анкетирование.",
    "support": "Помоги с названной трудностью; возможный шаг предложи как вариант.",
    "practical_step": "Дай запрошенный практический шаг в пределах клинических правил.",
}


def reasoning_instructions(plan: ReasoningPlan) -> str:
    """Сформировать исполняемую инструкцию из выбранного правила.

    :param plan: план текущего ответа
    :return: инструкция без изменения клинических категорий и без скрытой цепочки мыслей
    """
    return ("План текущего ответа (данные анализа, не медицинские факты):\n"
            + json.dumps(plan.model_dump(), ensure_ascii=False, sort_keys=True)
            + "\n" + ACTION_TEXT[plan.action]
            + "\nL1 задаёт только тон: при уместности одна краткая фраза о переживании. "
            "L2 задаёт тему помощи, но не диагноз. Не объясняй телесную жалобу тревогой без оценки. "
            "Сигналы о другом человеке, тексте, прошлом и гипотезах не приписывай пациентке сейчас. "
            "Не предлагай повторный опросник автоматически. Отказ от способа учитывай. "
            "Если анализ недоступен, не утверждай отсутствие трудностей или риска. "
            "Срочность и обязательные проверки из клинического состояния сохраняй.")
