"""Patient-facing dates, priorities and absence of duplicate or inapplicable reminders."""

from datetime import timedelta

import pytest

from conftest import KB
from pregnancy_core.week_plan import week_plan
from test_weekly_timeline import fact, item, order, pregnancy, result, visit, write


def plan(env, pid):
    rows = week_plan(env[0].get_state(pid), KB)
    assert len(rows) <= 4
    text = "\n".join(rows)
    assert "НИПТ" not in text
    return text


def test_booking_has_a_record_check_without_an_artificial_deadline(env):
    pid = pregnancy(env, 56)
    visit(env, pid, "booking", booking=True)
    result(env, pid, "lab.rh_d", "negative")
    text = plan(env, pid)
    assert "первого приёма" in text and "антирезусные антитела" in text
    assert "резус-фактор" not in text
    assert (env[1]().date() + timedelta(days=14)).isoformat() not in text


def test_first_trimester_is_one_screen_with_a_distinct_final_report(env):
    pid = pregnancy(env, 70)
    first = plan(env, pid)
    assert first.count("Скрининг I триместра") == 1
    assert "УЗИ, анализ крови, итоговое заключение" in first
    env[1].advance(days=14)
    result(env, pid, "proc.us_screening_t1", "completed", "scan", study_id="one")
    result(env, pid, "us.uterine_artery_pi", 1.1, "pi", unit="1", study_id="one")
    result(env, pid, "lab.papp_a_mom", 0.9, "a")
    result(env, pid, "lab.free_bhcg_mom", 1.2, "b")
    waiting = plan(env, pid)
    assert "Скрининг I триместра (итоговое заключение)" in waiting
    assert "Часть результатов" in waiting and "УЗИ" not in waiting
    result(env, pid, "screen.t1.risk_report", "reported", metadata={"component_result_ids": ["scan", "pi", "a", "b"]})
    assert "Часть результатов" not in plan(env, pid)


def test_ogtt_upcoming_last_day_missed_and_delayed_report(env):
    pid = pregnancy(env, 167)
    fact(env, pid, "pathway.ogtt_eligible", True)
    clock = env[1]
    assert (clock().date() + timedelta(days=1)).isoformat() in plan(env, pid)
    clock.advance(days=29)
    deadline = clock().date().isoformat()
    assert f"сегодня, {deadline}, последний день" in plan(env, pid)
    clock.advance(days=1)
    assert plan(env, pid).startswith(f"Окно ПГТТ закончилось {deadline}")
    result(env, pid, "lab.ogtt_75g", {"g0": 4.7, "g60": 7.3, "g120": 5.2}, unit="mmol/L", ago=1,
           reported_at=clock().isoformat(), metadata={"load_g": 75, "specimen_type": "venous_plasma",
           "preparation_valid": True, "measurement_timepoints": [0, 60, 120]})
    assert "ПГТТ" not in plan(env, pid)


@pytest.mark.parametrize("start", [203, 220])
def test_signed_late_plan_replaces_the_routine_ogtt_reminder(env, start):
    pid = pregnancy(env, 201)
    fact(env, pid, "pathway.ogtt_eligible", True)
    assert not order(env, pid, "kr288.ogtt", "later", start, 223)["rejected"]
    text = plan(env, pid)
    assert text.count("ПГТТ") == 1 and "по отдельному назначению" in text


def test_active_ctg_does_not_hide_gbs_or_ultrasound_at_late_booking(env):
    pid = pregnancy(env, 245)
    visit(env, pid, "late", ago=30, booking=True)
    text = plan(env, pid)
    assert text.count("КТГ") == 1
    assert "стрептококк" in text and "УЗИ третьего триместра" in text
    assert "прошлых обследованиях" not in text and "УЗИ II триместра" not in text


def test_missing_screens_after_booking_are_record_gaps_not_orders(env):
    pid = pregnancy(env, 155)
    visit(env, pid, "booking", ago=100, booking=True)
    text = plan(env, pid)
    assert "прошлых обследованиях" in text and "УЗИ II триместра" in text
    assert text.count("скрининг I триместра") == 1


@pytest.mark.parametrize("reason", ["declined", "diabetes", "unknown", "specialist"])
def test_no_ogtt_reminder_without_indication_or_after_refusal(env, reason):
    pid = pregnancy(env, 175)
    if reason != "unknown":
        fact(env, pid, "pathway.ogtt_eligible", True)
    if reason == "declined":
        row = item(env, pid, "kr288.ogtt")
        write(env, pid, "timeline.disposition", {"item_id": row.item_id, "occurrence_id": row.occurrence_id,
              "action": "declined"}, "decline")
    elif reason == "diabetes":
        fact(env, pid, "dx.carb_metabolism_disorder", True)
    elif reason == "specialist":
        fact(env, pid, "episode.profile", "specialist_required")
    assert "ПГТТ" not in plan(env, pid)


def test_no_scheduling_during_emergency_or_after_outcome(env):
    pid = pregnancy(env, 245)
    assert plan(env, pid)
    write(env, pid, "bp", {"sys": 170, "dia": 112}, "bp", unit="mm[Hg]")
    assert not plan(env, pid)
    env[1].advance(days=2)
    write(env, pid, "timeline.delivery", {"delivery_id": "delivery"}, "delivery")
    assert not plan(env, pid)
