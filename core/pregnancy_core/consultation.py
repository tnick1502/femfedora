"""Small, de-identified evidence set for the weekly consultation.

Clinical facts and the patient's plan come from the already evaluated state.
A language model can select a relevant discussion point, never author an order.
"""

from .ga import fmt_ga
from .model import PregnancyState


def next_antibody_check(s: PregnancyState) -> str | None:
    if (s.antenatal_closed or not s.timeline_v1_1 or s.value("person.rh") != "negative"
            or s.value("lab.rh_antibodies") != "not_detected"):
        return None
    upcoming = [p for p in s.timeline_v1_1.positions if p.item_id.startswith("kr288.anti_rh.")
                and p.timing == "future" and p.applicability == "applicable"
                and p.fulfillment == "not_done" and p.start_day is not None and p.end_day is not None]
    if not upcoming:
        return None
    next_test = min(upcoming, key=lambda p: p.start_day)
    term = fmt_ga(next_test.start_day)
    if next_test.end_day != next_test.start_day:
        term += "–" + fmt_ga(next_test.end_day)
    return term


def discussion_points(s: PregnancyState, zone) -> list[str]:
    """Only patient-safe questions that apply to this snapshot. No new indications."""
    if s.urgent() or s.pending_checks or s.safety_followups:
        return []
    calendar = s.timeline_v1_1
    refs = {r.ref for r in zone.reasons}
    if not calendar:
        return []
    if s.antenatal_closed:
        if calendar.phase == "pregnancy_loss":
            if "review_rh_sensitizing_event" in refs:
                return ["Как с учётом моего резус-фактора сейчас уточнить дальнейшую тактику и сроки осмотра?"]
            return ["Когда нужен контрольный осмотр и куда обращаться при ухудшении самочувствия?"]
        if calendar.phase != "delivery":
            return []
        if s.latest.get("form.calculate_epds"):
            return ["С кем я могу обсудить своё состояние и как получить поддержку в ближайшее время?"]
        return ["Какие изменения самочувствия после родов требуют немедленной помощи?",
                "Когда мне нужен следующий осмотр после родов?"]
    if not calendar.week or not s.week or s.dating.unresolved:
        return ["Какая дата родов принята для дальнейшего наблюдения и на каком исследовании она основана?"]
    points = []
    if "review_gbs_for_delivery" in refs:
        points.append("Где отметить результат на стрептококк группы B, чтобы его учли в роддоме?")
    if "review_detected_rh_antibodies" in refs:
        points.append("Какие именно антитела обнаружены и когда нужен следующий контроль?")
    if "review_elevated_fasting_glucose" in refs or "review_late_booking_glucose" in refs:
        points.append("Какие результаты по глюкозе уже учтены и каков мой дальнейший план контроля?")
    if s.lab_review.get("lab.ogtt") in ("high", "low", "prior"):
        points.append("Какое значение в пробе с глюкозой требует внимания и как это меняет план наблюдения?")
    if s.lab_review.get("lab.hb") == "low":
        points.append("Как уточнить причину снижения гемоглобина и когда его проверить повторно?")
    elif s.lab_review.get("lab.hb") in ("verify", "scope"):
        points.append("Какую версию лабораторного заключения и какие данные о пробе нужно уточнить?")
    if s.dating.biometry_note:
        points.append("Как врач оценивает размеры ребёнка на УЗИ в динамике с учётом установленного срока?")
    if s.value("anamnesis.chronic_hypertension") is True or "calc.preeclampsia_history" in refs:
        points.append("Как вести дневник давления и при каких показателях мне обращаться за помощью?")
    if s.value("pregnancy.plurality") == 2:
        points.append("Определены ли хориальность и амниальность двойни и как от них зависит график УЗИ?")
    if zone.priority in ("none", "insufficient_data"):
        upcoming_ctg = any(p.item_id == "kr288.ctg" and p.applicability == "applicable"
                           and p.timing == "future" and p.start_day is not None
                           and 0 < p.start_day - s.week.ga_days <= 14 for p in calendar.positions)
        for position in calendar.positions:
            if position.applicability != "applicable":
                continue
            if position.fulfillment in ("declined", "deferred"):
                continue
            key = position.item_id
            if (key == "kr288.gbs" and position.timing == "future" and position.start_day is not None
                    and 0 < position.start_day - s.week.ga_days <= 14):
                points.append("Когда и где сдать мазок на стрептококк группы B и как узнать результат?")
            if (key == "kr288.ctg" and position.start_day is not None
                    and 0 < position.start_day - s.week.ga_days <= 14):
                points.append("Когда и где мне пройти ближайшую КТГ и как узнать заключение?")
            if (key == "kr288.ogtt" and position.fulfillment == "not_done" and not s.value("lab.ogtt")
                    and position.end_day is not None and 0 <= s.week.ga_days - position.end_day <= 7):
                points.append("Как сверить дату забора и результат пробы с глюкозой, если она уже проводилась?")
                continue
            if position.timing != "due":
                continue
            if key == "kr288.ctg" and position.fulfillment == "satisfied" and not upcoming_ctg:
                points.append("Как узнать заключение по КТГ и уточнить срок следующего исследования?")
            if key == "kr288.gbs" and position.fulfillment == "not_done":
                points.append("Когда будет доступен результат мазка на стрептококк группы B и как его передать в роддом?")
            if key == "ru.t1_combined.completed":
                if position.fulfillment == "partial":
                    points.append("Где получить итоговое заключение скрининга и как его обсудить с врачом?")
                elif position.fulfillment == "satisfied":
                    points.append("Что означает итоговое заключение скрининга для дальнейшего наблюдения?")
            if key == "kr288.ogtt" and position.fulfillment == "not_done" and not s.value("lab.ogtt"):
                if not {"review_glucose_method", "review_low_glucose"}.intersection(calendar.required_action_ids):
                    points.append("Нужен ли мне ПГТТ в этом окне и как к нему подготовиться?")
        if s.value("person.rh") == "negative":
            if term := next_antibody_check(s):
                points.append(f"Подходит ли мне плановый срок {term} для следующего анализа на антитела?")
            else:
                points.append("Какие результаты по антителам уже есть в карте и когда нужен контроль?")
        if s.dating.method == "ivf":
            points.append("Какие ближайшие обследования запланированы с учётом даты переноса?")
        if s.week.week >= 36:
            points.append("Когда и куда обращаться при начале родов?")
    if not points:
        points.append("Какие записи стоит взять на следующий приём, чтобы избежать повторных обследований?")
    if len(points) == 1:
        points.append("Когда нужен следующий контакт с врачом и что к нему подготовить?")
    return list(dict.fromkeys(points))[:4]


def brief(s: PregnancyState, kb, sections: dict, zone, summary: str) -> dict:
    """Retain the evidence relevant to decisions, not the entire backlog of intake items."""
    urgent = bool(s.urgent())
    lines = [sections["pregnancy"], sections["symptoms"]]
    if s.antenatal_closed:
        lines.append("Беременность завершена. Оценивай только состояние женщины после события.")
    if s.antenatal_closed and not s.has_postnatal_observations:
        lines.append("Дородовые измерения не подтверждают текущее состояние матери.")
    if s.safety_followups:
        lines.append("Это прошлые сигналы с неизвестным исходом. Прошлое давление не является текущим.")
    if s.timeline_v1_1 and "known_glucose_disorder" in s.timeline_v1_1.required_action_ids:
        lines.append("Врач уже отметил нарушение обмена. Рутинный ПГТТ исключён.")
        if s.fasting_glucose and s.fasting_glucose.ga:
            lines.append(f"Максимальная глюкоза натощак относится к пробе на сроке {s.fasting_glucose.ga}.")
    if not s.antenatal_closed:
        for code, fact in sorted(s.latest.items()):
            if (code.startswith("anamnesis.") and fact.value is True) or code in (
                    "pregnancy.plurality", "person.rh", "pregnancy.ivf"):
                lines.append(f"{kb.concepts[code]['label']} — {fact.value} [o:{fact.obs_id}]")
    if not urgent and not s.antenatal_closed:
        # Antibody results below already include the actual sample dates. Past
        # booking windows could be mistaken for the next blood draw.
        lines.extend(line for line in sections["timeline"].splitlines()
                     if line.startswith("- [calendar:") and "kr288.anti_rh." not in line)
        if s.value("person.rh") == "negative":
            if not s.value("lab.rh_antibodies"):
                lines.append("Результат анализа на антитела неизвестен. Проводился ли анализ, нужно уточнить.")
            else:
                lines.append("Сроки отмеченных в карте исследований на антитела относятся к уже взятым пробам. "
                             "Не переноси прежние сроки на следующую проверку.")
    lines.append(sections["measurements"])
    for card in s.visible_risks():
        if card.component_id in ("calc.ogtt_who", "calc.anaemia_who"):
            continue  # explicit sample-time assessment below, without the name of a disease
        if (card.category or card.category_floor) and card.category not in ("criteria_not_met", "INFO"):
            value = f", баллы {card.value}" if card.component_id == "calc.epds" and card.value is not None else ""
            level = card.category or f"как минимум {card.category_floor}"
            lines.append(f"{card.title} — {level}{value}")
    if not urgent:
        for code, label in (("lab.hb", "Hb"), ("lab.ogtt", "ПГТТ")):
            if code in s.lab_review:
                status = {"no_trigger": "по проверенным порогам нет оснований требовать повтор или отдельный контроль",
                          "verify": "нужна проверка методики", "scope": "вне диапазона автоматической проверки",
                          "prior": "есть более раннее отклонение", "low": "снижено", "high": "достигнут верхний порог"}
                lines.append(f"{label} на дату пробы — {status[s.lab_review[code]]}.")
    if zone.priority == "insufficient_data":
        lines.extend(r.text for r in zone.reasons if r.code in ("clinical_data_missing", "dating_missing"))
    return {"evidence": "\n".join(lines), "plan": summary, "priority": zone.priority,
            "questions": discussion_points(s, zone)}
