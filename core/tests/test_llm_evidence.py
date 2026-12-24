"""Clinical facts retained in the two protected Markdown views, without raw payloads."""

from datetime import timedelta

import pytest

from test_weekly_timeline import pregnancy, result, write


def context(env, pid):
    core = env[0]
    md = core.get_context(pid)["context_md"]
    assert md == core.get_context(pid, "clinician")["context_md"]
    assert "item_scores" not in md and "private-id" not in md and "тяжесть None" not in md
    return md


@pytest.mark.parametrize("kind,day,label", [("delivery", 237, "родов 33+6"),
                                            ("pregnancy_loss", 74, "потери беременности 10+4")])
def test_outcome_has_fixed_term_and_local_elapsed_days(env, kind, day, label):
    pid = pregnancy(env, day)
    write(env, pid, "timeline.delivery", {"delivery_id": "private-id", "kind": kind}, "outcome")
    env[1].advance(days=2)
    write(env, pid, "symptom.fever", {"temperature_c": 38.2}, "private-id", source="app")
    md = context(env, pid)
    assert label in md and "прошло дней — 2" in md
    assert "38.2 °C" in md and "ТРЕВОГА urgent" in md
    assert env[0].get_patient_view(pid)["week"] is None


def test_unresolved_dating_never_supplies_a_term_at_outcome(env):
    pid = pregnancy(env, 81)
    write(env, pid, "dating.us", {"exam_date": env[1]().date().isoformat(), "ga_days": 65}, "scan", source="app")
    write(env, pid, "timeline.delivery", {"delivery_id": "private-id", "kind": "pregnancy_loss"}, "outcome")
    md = context(env, pid)
    assert "прошло дней — 0" in md and "срок на дату" not in md


@pytest.mark.parametrize("symptom,details,phrase", [
    ("reduced_fetal_movements", {"after_established": True}, "привычные шевеления уже ощущались — да"),
    ("regular_contractions", {}, "Регулярные схватки"),
    ("vomiting", {"episodes_last_24h": 5, "cannot_keep_fluids": False}, "невозможно удержать жидкость — нет"),
])
def test_symptom_details_are_structured_and_have_no_fabricated_severity(env, symptom, details, phrase):
    pid = pregnancy(env, 189, profile=False)
    write(env, pid, f"symptom.{symptom}", details, "private-id", source="app")
    assert phrase in context(env, pid)


def test_hb_history_and_report_date_are_distinct_from_revisions(env):
    pid = pregnancy(env, 235, profile=False)
    result(env, pid, "lab.hemoglobin", 107, "previous", unit="g/L", ago=35, source="lab")
    result(env, pid, "lab.hemoglobin", 68, "current", unit="g/L", ago=10,
           reported_at=env[1]().isoformat(), source="lab")
    md = context(env, pid)
    assert "не хватает: lab.hb" not in md and "подтверждения поправки на высоту" in md
    assert "68 g/L" in md and "срок 32+1" in md and "отчёт выдан 2026-11-03" in md
    assert "107 (" in md and "→ 68 (" in md
    assert "исправленная запись" not in md
    todo = md.split("## Что сделать")[-1]
    assert "срочной оценки" in todo and "методику" not in todo and "Анамнез" not in todo
    corrected = result(env, pid, "lab.hemoglobin", 125, "current", unit="g/L", ago=10,
                       reported_at=env[1]().isoformat(), source="lab")
    assert corrected["corrected"] == 1
    md = context(env, pid)
    assert "125 g/L" in md and "исправленная запись" in md
    assert "68 g/L" not in md and "→ 68 (" not in md and "ТРЕВОГА urgent" not in md


def test_epds_shares_only_completion_and_safety_signal(env):
    pid = pregnancy(env, 273)
    write(env, pid, "timeline.delivery", {"delivery_id": "private-id"}, "delivery")
    env[1].advance(days=42)
    form = {f"item_scores_{i:02}": value for i, value in enumerate([2] * 5 + [0] * 5, 1)}
    write(env, pid, "form.calculate_epds", form, "complete", source="app")
    first = context(env, pid)
    assert "EPDS (2026-12-15" in first and "анкета полная, пункт 10 отрицательный" in first
    assert "значение 10" in first
    env[1].advance(days=1)
    write(env, pid, "form.calculate_epds", {"item_scores_10": 1}, "partial", source="app")
    second = context(env, pid)
    assert "EPDS (2026-12-16" in second and "анкета неполная, пункт 10 положительный" in second
    assert "значение 10" not in second and "ТРЕВОГА urgent" in second


def test_no_competing_dating_task_during_an_emergency(env):
    pid = pregnancy(env, None, profile=False)
    write(env, pid, "bp", {"sys": 168, "dia": 105}, "private-id", source="app", unit="mmHg")
    todo = context(env, pid).split("## Что сделать")[-1]
    assert "скорую помощь" in todo and "менструации" not in todo
    assert todo.count("[0]") == 1


@pytest.mark.parametrize("source", ["app", "doctor"])
def test_late_biometry_is_an_observation_and_never_a_new_due_date(env, source):
    core, clock, _ = env
    pid = pregnancy(env, None, profile=False)
    transfer = (clock().date() - timedelta(days=151)).isoformat()
    write(env, pid, "dating.ivf", {"transfer_date": transfer, "embryo_age_days": 5}, "transfer", ago=151)
    original = core.get_state(pid).dating.edd
    write(env, pid, "dating.us", {"exam_date": clock().date().isoformat(), "ga_days": 163}, "us", source=source)
    ctx = core.get_context(pid)
    assert core.get_state(pid).dating.edd == original
    assert "24+2" in ctx["week_summary"] and original in ctx["week_summary"]
    for text in (ctx["consultation"]["evidence"], ctx["week_summary"]):
        assert ("размеры соответствовали сроку 23+2" in text) == (source == "doctor")
    clock.advance(days=7)
    assert "размеры соответствовали" not in core.get_context(pid)["week_summary"]
