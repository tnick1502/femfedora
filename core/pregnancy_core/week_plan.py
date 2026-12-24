"""Short patient calendar, using only the already evaluated public occurrences."""

from .calendar_view import displayed_positions


SCREEN = "ru.t1_combined.completed"
SCREEN_PARTS = {"kr288.us_t1": "УЗИ", "kr288.screen_t1_bio": "анализ крови"}
OGTT = "kr288.ogtt"
OGTT_LAST_CHECK = "Если проба уже взята, уточните дату забора и выдачи результата."
OGTT_MISSED_CHECK = "Сверьте с врачом дату забора и дальнейший план."
GBS_PENDING_NOTE = " Результат предварительный. Уточните у врача, когда будет готов окончательный результат."
RECENT = {SCREEN: "итоговое заключение скрининга I триместра", "kr288.us_t2": "отметка о выполнении УЗИ II триместра",
          OGTT: "результат ПГТТ", "kr288.us_t3": "отметка о выполнении УЗИ III триместра",
          "kr288.gbs": "результат мазка на стрептококк группы B"}


def _title(row, completed):
    key = row["check_id"]
    if key == SCREEN:
        parts = [title for code, title in SCREEN_PARTS.items() if code not in completed]
        return "Скрининг I триместра (" + ", ".join([*parts, "итоговое заключение"]) + ")"
    return row["title"]


def _names(rows):
    """Keep initialisms such as ECG in capitals when joining patient labels."""
    titles = dict.fromkeys(row["title"].removeprefix("Повторный ") for row in rows)
    return ", ".join(t if t[:2].isupper() else t[0].lower() + t[1:] for t in list(titles)[:3])


def _window(row, present):
    title = _title(row, present)
    start, end = row["start_date"], row["end_date"]
    if row["days_until_end"] == 0:
        period = f"сегодня, {end}" if start == end else f"сегодня, {end}, последний день планового окна"
    else:
        period = start if start == end else f"с {start} по {end}"
    note = " Часть результатов уже есть." if row["fulfillment"] == "partial" else ""
    if row["check_id"] == OGTT and row["days_until_end"] == 0:
        note += " Результата пока нет в карте. " + OGTT_LAST_CHECK
    future = "Предстоящий период. " if (row["days_until_start"] or 0) > 0 else ""
    return f"{future}{title} — {period}.{note}"


def week_events(s, kb) -> list[tuple[str, str]]:
    """Keep narrow windows visible without turning a record gap into a new order."""
    calendar = s.timeline_v1_1
    if not calendar or calendar.scope != "antenatal" or s.antenatal_closed or s.urgent():
        return []
    rows = displayed_positions(s, kb)
    present = {e["check_id"] for e in rows if e["status"] == "present"}
    combined = any(e["check_id"] == SCREEN for e in rows)
    by_id = {p.occurrence_id: p for p in calendar.positions if p.occurrence_id}
    signed_ogtt = any(e["check_id"] == OGTT and by_id[e["id"]].order_id for e in rows)
    windows, booking, broad, gaps, lines = [], [], [], [], []
    for row in rows:
        key, status = row["check_id"], row["status"]
        if row["category"] == "optional" or (combined and key in SCREEN_PARTS):
            continue
        if status not in {"missing", "planned", "missed_window", "overdue"}:
            continue
        position = by_id[row["id"]]
        if key == OGTT and status == "missed_window" and signed_ogtt and not position.order_id:
            continue
        if status == "planned" and row["days_until_start"] > 14 and not (key == OGTT and position.order_id):
            continue
        kind = position.schedule_kind
        if kind == "first_visit":
            if row["kind"] in {"lab", "us"} and status == "missing":
                if key == "kr288.abo_rh" and row["fulfillment"] == "partial":
                    missing = position.missing_evidence_codes
                    row = {**row, "title": "Группа крови" if "lab.abo_group" in missing else "Резус-фактор"}
                booking.append(row)
        elif kind == "each_visit":
            continue
        elif status in {"missed_window", "overdue"}:
            if status == "missed_window" or kind == "target_day":
                gaps.append(row)
        elif kind in {"trimester", "ongoing"}:
            broad.append(row)
        else:
            if key == OGTT:
                label = ("ПГТТ по отдельному назначению врача" if position.order_id
                         else "Глюкозотолерантный тест (ПГТТ)")
                row = {**row, "title": label}
            windows.append(row)

    # Current and upcoming occurrences can be two intervals of the same CTG series.
    seen = set()
    for row in sorted(windows, key=lambda e: (e["status"] == "planned", e["end_day"], e["start_day"])):
        if row["check_id"] not in seen:
            kind = "предстоит" if row["status"] == "planned" else "окно"
            if kind == "предстоит" and s.dating.edd and row["end_date"] >= s.dating.edd:
                kind = "до родов"
            if row["check_id"] == OGTT and row["days_until_end"] == 0:
                kind = "последний день ПГТТ"
            text = _window(row, present)
            if row["check_id"] == "kr288.gbs" and s.gbs_pending:
                text += GBS_PENDING_NOTE
            lines.append((kind, text))
            seen.add(row["check_id"])
    missed = []
    for row in sorted(gaps, key=lambda e: -e["end_day"]):
        key = row["check_id"]
        if key in seen:
            continue
        seen.add(key)
        if key == OGTT:
            lines.insert(0, ("окончилось", f"Окно ПГТТ закончилось {row['end_date']}. " + OGTT_MISSED_CHECK))
        else:
            if key == SCREEN:
                row = {**row, "title": "Итог скрининга I триместра" if SCREEN_PARTS.keys() <= present
                       else "Скрининг I триместра"}
            elif key == "kr288.us_t2":
                row = {**row, "title": "УЗИ II триместра"}
            missed.append(row)
    if booking:
        first = sorted(booking, key=lambda e: (e["category"] != "indicated", e["check_id"]))
        lines.append(("первый приём", f"Сверьте с врачом записи первого приёма ({_names(first)})."))
    if missed:
        lines.append(("архив", f"В карте не хватает данных о прошлых обследованиях ({_names(missed)}). Сверьте их с врачом."))
    if broad and len(lines) < 3:
        broad.sort(key=lambda e: (e["end_day"], e["category"] != "indicated", e["kind"] != "lab", e["check_id"]))
        first = broad[0]
        group = [e for e in broad if (e["start_day"], e["end_day"]) == (first["start_day"], first["end_day"])]
        if len(group) > 1:
            title = _names(group)
            first = {**first, "title": title[0].upper() + title[1:]}
        lines.append(("период", _window(first, present)))
    if len(lines) < 4:
        completed = [RECENT[e["check_id"]] for e in rows if e["check_id"] in RECENT
                     and (e["check_id"] != OGTT or s.lab_review.get("lab.ogtt") == "no_trigger")
                     and (e["check_id"] != "kr288.gbs" or s.value("lab.gbs") == "negative")
                     and e["status"] == "present" and e["when"] == "now"]
        if completed:
            lines.append(("получено", f"В календаре есть {completed[-1]}."))
    if not lines:
        # A quiet week between windows should still explain what comes next.
        later = [e for e in rows if e["status"] == "planned" and e["category"] != "optional"
                 and 14 < e["days_until_start"] <= 21 and e["check_id"] in RECENT]
        if later:
            row = min(later, key=lambda e: e["start_day"])
            if row["check_id"] == OGTT:
                row = {**row, "title": "Глюкозотолерантный тест (ПГТТ)"}
            lines.append(("предстоит" if row["status"] == "planned" else "окно", _window(row, present)))
    return lines[:4]


def week_plan(s, kb) -> list[str]:
    return [text for _, text in week_events(s, kb)]
