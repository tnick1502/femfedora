"""Minimal, time-scoped clinical evidence for the three weekly reviewers.

No history IDs, free text, questionnaire answers, or patient-facing summary.
Local record numbers exist for one consultation only.
"""

from datetime import datetime

from .ga import fmt_ga
from .timeline_spec import trimester_at
from .week_plan import GBS_PENDING_NOTE, OGTT_LAST_CHECK, OGTT_MISSED_CHECK, SCREEN, SCREEN_PARTS


def _samples(s, kb):
    for code, assessment in s.lab_review.items():
        f = s.latest[code]
        if s.antenatal_closed or f.source not in ("lab", "doctor"):
            continue
        if assessment == "no_trigger" and s.week and f.ga_days is not None and s.week.ga_days - f.ga_days >= 7:
            continue
        if s.urgent() and not any(f.obs_id in a.evidence for a in s.urgent()):
            continue
        term = f"забор в {f.ga}" if f.ga else "срок забора неизвестен"
        if f.corrected:
            term += ", исправление записи, не новая проба"
        policy = kb.policy["lab_review"]
        if code == "lab.hb":
            item = f"Гемоглобин {f.value:g} г/л, {term}"
            tri = trimester_at(f.ga_days)
            if tri and assessment in ("low", "no_trigger"):
                limit = policy["hb_min_g_l"][tri - 1]
                comparison = "ниже" if assessment == "low" else "не ниже"
                item += f" ({tri}-й триместр, {comparison} порога {limit} г/л)"
            yield item
        elif code == "lab.ogtt":
            if f.ga:
                term = f"срок при заборе {f.ga} нед."
            parts = []
            for key, label in (("g0", "натощак"), ("g60", "через час"), ("g120", "через два часа")):
                if (value := f.value.get(key)) is not None:
                    point = label + " " + str(value).replace(".", ",") + " ммоль/л"
                    if assessment == "high" and value >= policy["ogtt_upper_mmol_l"][key]:
                        point += " (достигнут порог)"
                    parts.append(point)
            note = ". Верхние пороги в этой пробе не достигнуты" if assessment == "no_trigger" else ""
            yield f"ПГТТ, {term}. " + ". ".join(parts) + note


def _observations(s, kb):
    """Include the trigger, not unrelated old measurements or other parts of a form."""
    def relevant(fact):
        return not s.antenatal_closed or (s.ended_at and datetime.fromisoformat(fact.observed_at) > s.ended_at)

    if form := s.latest.get("form.calculate_epds"):
        if relevant(form):
            scores = [form.value.get(f"item_scores_{i:02}") for i in range(1, 11)]
            card = s.risk("calc.epds")
            total = "анкета неполная, суммы нет"
            if all(type(v) is int for v in scores):
                total = f"сумма {card.value} баллов" if card and card.value is not None else "сумма не рассчитана"
            signal = ("положительный" if scores[-1] else "отрицательный") if type(scores[-1]) is int else "не заполнен"
            yield f"EPDS, {total}. Отдельно пункт 10 — {signal}."
    for symptom in s.symptoms:
        if s.antenatal_closed and (not s.ended_at or datetime.fromisoformat(symptom.reported_at) <= s.ended_at):
            continue
        text = kb.concepts[f"symptom.{symptom.code}"]["label"]
        if (temp := symptom.measurements.get("temperature_c")) is not None:
            text += f" {temp} °C"
        if symptom.severity is not None:
            text += f" (степень выраженности симптома {symptom.severity})"
        yield text
    if any(p.rule_id == "rf.headache_after_20w" for p in s.pending_checks):
        yield "После начала головной боли в карте нет достаточного измерения давления."
    elif s.urgent() or s.safety_followups:
        readings = [f for f in (s.last_partial_bp, s.latest.get("bp")) if f and relevant(f)]
        for fact in sorted(readings, key=lambda f: datetime.fromisoformat(f.observed_at), reverse=True):
            current = any(fact.obs_id in a.evidence for a in s.urgent())
            if s.urgent() and not current:
                continue
            if not current and not any(fact.obs_id in a.evidence for a in s.safety_followups):
                continue
            sys, dia = fact.value.get("sys"), fact.value.get("dia")
            bp = f"АД {sys}/{dia}" if sys and dia else (
                f"отдельное диастолическое АД {dia}" if dia else f"отдельное систолическое АД {sys}")
            yield ("Зафиксировано " if current else "Ранее, исход неизвестен — ") + bp + " мм рт. ст."
            break


def clinical_record(s, kb, zone, events):
    items = []

    def add(kind, detail):
        row = {"kind": kind, "detail": detail}
        if row not in items:
            items.append(row)

    cal = s.timeline_v1_1
    if s.antenatal_closed:
        phase = {"delivery": "После родов", "pregnancy_loss": "После потери беременности"}.get(
            cal.phase if cal else None, "Беременность завершена")
        if cal and cal.phase == "delivery":
            phase = next((detail for kind, detail in events if kind == "этап"), phase)
        elif cal and cal.ga_days is not None and cal.ga_days >= 0 and not s.dating.unresolved:
            phase += f" (срок на дату события {fmt_ga(cal.ga_days)})"
        add("этап", phase)
    elif s.week and not s.dating.unresolved:
        stage = (f"Текущий срок беременности по принятой датировке — {s.week.label}."
                 if s.dating.biometry_note else f"Беременность {s.week.label}.")
        if s.week.trimester:
            stage += f" Сейчас {s.week.trimester}-й триместр."
        if s.dating.method in ("ivf", "established"):
            basis = "по дате переноса эмбриона при ЭКО" if s.dating.method == "ivf" else "установлена врачом"
            stage += f" ПДР {s.dating.edd} {basis}."
        add("этап", stage)
    else:
        add("этап", "Срок не установлен.")
        if not s.urgent():
            for conflict in s.dating.conflicts:
                add("расхождение", f"Датировки расходятся на {abs(conflict['diff_days'])} дн.")
    for detail in _observations(s, kb):
        add("наблюдение", detail)
    for detail in _samples(s, kb):
        add("проба", detail)
    if s.urgent() or s.pending_checks:
        for a in s.urgent() or s.pending_checks:
            add("безопасность", a.text)
        if not s.urgent():
            for kind, detail in events:
                if kind in ("действие", "допплер"):
                    add(kind, detail)
        return items
    if s.value("person.rh") == "negative" and (not s.antenatal_closed or (cal and cal.phase == "pregnancy_loss")):
        add("факт", "У матери отрицательный резус-фактор (RhD−).")
        if not s.antenatal_closed and not s.value("lab.rh_antibodies"):
            add("уточнить", "Результат на антирезусные антитела неизвестен. Сверить наличие с врачом.")
    if not s.antenatal_closed:
        if s.value("anamnesis.chronic_hypertension") is True:
            add("анамнез", "Хроническая артериальная гипертензия.")
        if s.value("pregnancy.plurality") == 2:
            add("факт", "Двойня.")
        if cal:
            done = {p.item_id for p in cal.positions if p.fulfillment == "satisfied"}
            due = {p.item_id for p in cal.positions if p.timing == "due" and p.fulfillment == "satisfied"}
            if SCREEN_PARTS.keys() <= done and SCREEN not in done and any(
                    p.item_id == SCREEN and p.timing == "due" and p.fulfillment == "partial" for p in cal.positions):
                add("получено", "Скрининг I триместра. Подтверждены УЗИ и оба маркера крови.")
                add("не хватает", "Итогового заключения скрининга в карте пока нет. Уточните у врача его получение.")
            if "kr288.ctg" in due:
                add("получено", "Текущая КТГ выполнена. Заключение здесь не оценивается.")
            if "kr288.gbs" in due and s.value("lab.gbs") == "negative":
                add("получено", "Мазок на стрептококк группы B отрицательный.")
            if s.gbs_pending:
                add("уточнить", "Мазок на стрептококк группы B предварительный. Уточнить подтверждение результата.")
            if "known_glucose_disorder" in cal.required_action_ids:
                add("факт", "Стандартный ПГТТ в этом случае не планируется.")
        if any(reason.code == "clinical_data_missing" for reason in zone.reasons):
            add("ограничение", "Недостаточно наблюдений для оценки состояния женщины.")
    # Keep narrow windows together and separate from the booking backlog.
    focus = any(kind in ("действие", "антитела", "допплер", "окончилось") for kind, _ in events)
    for kind, detail in events:
        if kind in ("этап", "контекст", "архив", "проба"):
            continue
        if focus and kind in ("первый приём", "период", "предстоит", "до родов"):
            continue
        if kind == "период" and any(k in ("окно", "последний день ПГТТ") for k, _ in events):
            continue
        if kind == "последний день ПГТТ":
            add("окно", "Сегодня последний день окна ПГТТ. Окно ещё открыто. Дата выполнения неизвестна. В карте нет результата.")
            add("действие", OGTT_LAST_CHECK)
            continue
        if kind == "окончилось":
            add(kind, detail.removesuffix(OGTT_MISSED_CHECK) + "Подтверждённого результата в карте нет.")
            add("действие", OGTT_MISSED_CHECK)
            continue
        if kind == "до родов":
            add("предстоит", "Если беременность продолжается, " + detail.removeprefix("Предстоящий период. "))
            continue
        if s.dating.biometry_note and detail.startswith(s.dating.biometry_note):
            add("биометрия", s.dating.biometry_note)
            add("действие", f"Срок беременности остаётся {s.week.label}. Обсудите динамику роста с врачом.")
            continue
        if kind == "действие" and "если его ещё не проводили" in detail:
            add("сверка статуса", "Обсудите с врачом сроки скрининга первого триместра и уточните, есть ли уже результаты.")
            continue
        # A preliminary result is already a separate, citable fact above.
        add(kind, detail.removesuffix(GBS_PENDING_NOTE))
    if len(items) == 1:
        for kind, detail in events:
            if kind in ("контекст", "архив"):
                add(kind, detail)
    return items
