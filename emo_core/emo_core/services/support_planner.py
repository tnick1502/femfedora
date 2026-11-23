"""L4: план ближайшего ответа по явным правилам.

Единственное место, где выбираются действие и тема обычного ответа. Чистая функция без БД
и моделей; маршрут безопасности и основания рекомендации специалиста она не меняет.
L1 (эмоции) настраивает тон, L2 (трудности) задаёт тему, запрос женщины выбирает действие.
Оценка Jev используется как порог «признак есть»; важность по её величине не определяется.
Чувства и трудности берутся только из сообщения о ней самой (subject): чужой случай,
разбираемый текст и общий вопрос получают ответ по существу без выводов о её состоянии.

Классификатор видит одну реплику, а разговор длиннее. Поэтому ограничивающее действие
(только выслушать) возникает лишь по явным признакам, а выводы из отсутствия признака
(«тема не названа») формулируются условно и не запрещают продолжать начатую линию.
"""

from datetime import datetime, timedelta

from emo_core.schemas.emotion import DIFFICULTIES, EMOTIONS, MARKERS, ResponsePlan

# Продуктовые значения; согласуются клинически вместе с остальной политикой.
LISTEN_CARRY = timedelta(hours=3)  # «просто выслушай» относится к текущему разговору
MAX_HELP_KINDS = 2  # видов помощи в одном ответе; при большем числе нужен её приоритет
# Медицинский вопрос или симптом: обычный ответ в рамках правил, а не «только выслушать».
MEDICAL_RISKS = frozenset(
    {
        "medication_request",
        "medical_symptom",
        "medical_uncertain",
        "acute_medical",
        "request_for_medical_advice",
        "possible_urgent_medical_issue",
    }
)
# Шкала с результатом, требующим обсуждения, подсказывает тему для уточнения.
SCALE_DIFFICULTY = {"PHQ9": "low_mood", "EPDS": "low_mood", "GAD7": "worry"}
# Сообщение не о ней самой: основание плана называет, о чём оно.
SUBJECT_BASIS = {
    "other_person": "about_other_person",
    "text": "text_task",
    "general": "general_question",
}
# Действия, при которых уместно напомнить об опроснике: она описала свою трудность или
# спросила о ней. При «выслушать», уточнении и шаблоне напоминание мешает.
HINT_ACTIONS = frozenset({"support", "practical_step", "answer"})
# Порядок выбора шкалы по теме: перинатальная EPDS раньше общей PHQ-9, когда обе подошли.
HINT_ORDER = ("EPDS", "PHQ9", "GAD7")


def difficulty_of(code):
    """Возвращает трудность, к которой относится маркер, либо None."""
    return next((name for name, (codes, _) in DIFFICULTIES.items() if code in codes), None)


def topic_from_history(short, long):
    """Подбирает тему для уточнения, когда в самой реплике её нет.

    Сначала последнее наблюдение трудности за окно short.recent, затем свежий результат
    шкалы, требующий обсуждения. Возвращает (трудность, код маркера, основание) либо None.
    Тема из истории не считается текущим симптомом: основание требует её подтвердить.
    """
    recent = sorted(
        (row for row in short.get("recent", []) if difficulty_of(row["code"])),
        key=lambda row: (row["last"], -MARKERS.index(row["code"])),
        reverse=True,
    )
    if recent:
        code = recent[0]["code"]
        return difficulty_of(code), code, "recent_observation_needs_confirmation"
    scales = sorted(
        (
            row
            for row in long.get("scales", [])
            if row.get("code") in SCALE_DIFFICULTY
            and row.get("followup")
            and not row.get("stale")
            and not row.get("other_episode")
            and row.get("applicable", True)
        ),
        key=lambda row: row["at"],
        reverse=True,
    )
    if scales:
        name = SCALE_DIFFICULTY[scales[0]["code"]]
        return name, DIFFICULTIES[name][0][0], "screening_result_needs_confirmation"
    return None


def screening_hint(plan, due):
    """Выбирает опросник, о котором уместно напомнить рядом с этим ответом, либо None.

    due — коды шкал, которые планировщик считает подошедшими по сроку, в его порядке.
    Напоминание уместно, только когда тема ответа — её собственная трудность из области
    шкалы: тревога — GAD-7, сниженное настроение — PHQ-9 или EPDS. Первичный скрининг
    без повода остаётся в разделе «Опросники» и в ответ чата не попадает.
    """
    if plan.action not in HINT_ACTIONS:
        return None
    return next(
        (
            code
            for name in plan.focus
            for code in HINT_ORDER
            if code in due and SCALE_DIFFICULTY[code] == name
        ),
        None,
    )


def plan_response(
    analysis, route="normal", risks=(), patient_context=None, stage="unknown", threshold=0.7
):
    """Выбирает действие, темы, тон и ограничения ближайшего ответа.

    patient_context — состояние PatientStateBuilder: из него берутся момент сборки (as_of),
    недавние наблюдения (short.recent), недавние просьбы (short.requests) и шкалы.
    На срочном маршруте и при недоступном анализе действие — template: отвечает шаблон,
    а отсутствие оценок не превращается в «трудностей нет». Реплика, пропущенная как
    нерелевантная, получает обычный ответ без утверждений о чувствах.
    """
    context = patient_context or {}
    short, long = context.get("short", {}), context.get("long", {})
    full = analysis.available and analysis.scope == "full"
    markers = analysis.markers if full and analysis.about_self else {}

    def hit(*codes):
        return any(markers.get(code, 0) >= threshold for code in codes)

    def score(name):
        return max(markers.get(code, 0) for code in DIFFICULTIES[name][0])

    emotions = [name for name, codes in EMOTIONS.items() if hit(*codes)]
    # Оценка здесь только ограничивает число тем; при равенстве сохраняется порядок словаря.
    found = sorted(
        (name for name, (codes, _) in DIFFICULTIES.items() if hit(*codes)),
        key=lambda name: -score(name),
    )
    # Ведущий маркер темы — прежнее поле контракта primary_support_need.
    lead = {name: max(DIFFICULTIES[name][0], key=lambda c: markers.get(c, 0)) for name in found}
    # Сон и перегрузка — один вид помощи, тревога — другой: в ответ идёт сначала по одной
    # теме от каждого вида, а вопрос о приоритете нужен, только когда видов больше двух.
    kinds, focus = {DIFFICULTIES[name][1] for name in found}, []
    for name in found:
        if DIFFICULTIES[name][1] not in {DIFFICULTIES[chosen][1] for chosen in focus}:
            focus.append(name)
    focus = (focus + [name for name in found if name not in focus])[:MAX_HELP_KINDS]

    # Недавние просьбы — датированные наблюдения, а не состояние беседы: перенос исчезает сам.
    requests, as_of = short.get("requests", {}), context.get("as_of")

    def asked_at(code, within=None):
        at = datetime.fromisoformat(requests[code]) if requests.get(code) else None
        if at and within and not (as_of and datetime.fromisoformat(as_of) - at <= within):
            return None
        return at

    listened, advised = asked_at("wants_listening", LISTEN_CARRY), asked_at("wants_practical_help")
    medical = hit("request_for_medical_advice") or "medication_request" in risks
    # Намерение — одна метка на реплику без оценки уверенности: оно слабее явных просьб
    # (выслушать, помочь с делом). Описанную трудность вопрос не отменяет: она остаётся темой.
    goal = analysis.answer_goal if full and analysis.subject != "text" else None
    question = full and analysis.intent in ("information", "medical")
    if hit("wants_listening"):
        request = "listen"
    elif medical or goal:
        request = "information"
    elif hit("wants_practical_help"):
        request = "practical"
    elif question:
        request = "information"
    else:
        request = "unclear"

    if route == "urgent":
        action, basis = "template", "urgent_route"
    elif not analysis.available:
        action, basis = "template", "analysis_unavailable"
    elif any(risk not in MEDICAL_RISKS for risk in risks):
        # Сигнал безопасности на маршруте рекомендации: бытовые шаги и упражнения исключены.
        action, basis = "listen", "safety_signal_present"
    elif full and not analysis.about_self:
        # Чужой случай, текст или общий вопрос: ответ по существу, без её «трудностей».
        basis = SUBJECT_BASIS.get(analysis.subject, "general_question")
        action, request = "answer", "information"
    elif request == "listen":
        action, basis = "listen", "explicit_request_listen"
    elif goal:
        action, basis = "answer", "information_request"
    elif medical:
        action, basis = "answer", "medical_question"
    elif request == "practical":
        # Тема из истории под новую просьбу не подставляется: только то, что сказано сейчас.
        action, basis = "practical_step", "explicit_request_practical"
    elif question:
        # Нынешний прямой вопрос определяет форму ответа. Этап и недавняя просьба
        # выслушать не превращают его в просьбу о совете или об упражнении.
        action, basis = "answer", "information_request"
    elif full and listened and not (advised and advised > listened):
        action, basis = "listen", "listening_requested_recently"
    elif stage == "after_loss" and (found or emotions):
        action, basis = "listen", "loss_context"
    elif len(kinds) > MAX_HELP_KINDS:
        action, basis, focus = "clarify", "several_difficulties_no_priority", []
    elif found:
        # Прежняя просьба о действии на новую тему не переносится: шаг — только как вариант.
        action, basis = "support", "difficulty_without_request"
    elif hit("need_for_clarification"):
        action, basis = "clarify", "unclear_situation"
    elif any(name != "joy_relief" for name in emotions):
        action, basis = "clarify", "emotion_without_topic"
    elif hit("request_for_support") and (topic := topic_from_history(short, long)):
        # Просит поддержки, темы в реплике нет: тема из истории сначала подтверждается.
        action, (name, code, basis) = "clarify", topic
        focus, lead = [name], {name: code}
    else:
        action, basis = "answer", "no_support_signal" if full else "analysis_skipped_as_irrelevant"
    needs = [lead[name] for name in focus]
    return ResponsePlan(
        action=action,
        support_basis=basis,
        answer_goal=goal if action == "answer" else None,
        request=request,
        emotions=emotions,
        difficulties=found,
        focus=focus,
        # Недавний отказ напоминается там, где ответ может что-то предлагать.
        constraints=["declined_suggestion"]
        if hit("declines_suggestion")
        or (asked_at("declines_suggestion") and action in ("support", "practical_step"))
        else [],
        support_protocol=DIFFICULTIES[focus[0]][1] if focus else "general_support",
        primary_support_need=needs[0] if needs else "general",
        secondary_support_need=needs[1] if len(needs) > 1 else None,
    )
