"""Observed symptoms and pending results retain their actual status across views."""

import json

import pytest

from pregnancy_core import consilium
from test_pending_gbs import GBS
from test_weekly_timeline import item, pregnancy, result, visit, write


def test_heavy_bleeding_already_reported(env):
    core, _, _ = env
    pid = pregnancy(env, 74)
    write(env, pid, "timeline.delivery", {"delivery_id": "loss", "kind": "pregnancy_loss"}, "loss")
    write(env, pid, "symptom.bleeding", {"severity": 3}, "current", source="app")
    view = core.get_patient_view(pid)
    assert view["zone"]["priority"] == "emergency"
    assert "Немедленно вызовите скорую помощь" in view["week_summary"]
    assert "При обильном" not in view["week_summary"]


@pytest.mark.parametrize(("day", "symptom", "value", "evidence"), [
    (189, "reduced_fetal_movements", {"after_established": True}, "шевеления"),
    (235, "regular_contractions", {}, "регулярные схватки"),
    (None, "regular_contractions", {}, "регулярные схватки"),
])
def test_urgent_signal_is_an_observation_with_an_immediate_action(env, day, symptom, value, evidence):
    core, _, _ = env
    pid = pregnancy(env, day)
    write(env, pid, f"symptom.{symptom}", value, "current", source="app")
    patient = core.get_patient_view(pid)
    text = patient["week_summary"]
    assert patient["zone"]["priority"] == "urgent"
    assert evidence in text and "Немедленно свяжитесь с акушерским стационаром" in text
    assert "Не ждите следующего дня." in text
    assert not any(word in text.lower() for word in ("если", "неизвестн", "до 37", "роды начались"))
    decision = consilium.run(core.get_context(pid), None)
    assert decision["generation"] == "clinical_template" and decision["outputs"]["summarizer"] == text


@pytest.mark.parametrize("value", ["positive", "negative"])
def test_pending_gbs_shares_a_window_with_the_note_and_never_reveals_its_value(env, value):
    core, clock, _ = env
    pid = pregnancy(env, 245)
    visit(env, pid, "late", ago=30, booking=True)
    result(env, pid, "lab.gbs", value, "swab", source="lab", metadata=GBS, confirmation="candidate")
    text = core.get_patient_view(pid)["week_summary"]
    assert item(env, pid, "kr288.gbs").fulfillment == "not_done"
    assert text.count("Мазок на стрептококк группы B") == text.count("Результат предварительный.") == 1
    assert "окончательный результат" in text and "КТГ" in text and "УЗИ третьего триместра" in text
    assert not any(word in text.lower() for word in ("положительн", "отрицательн", "обнаружен", "в роддом"))
    ctx = core.get_context(pid)
    assert sum("предварительный" in note["detail"] for note in ctx["consultation"]["round"]) == 1
    assert consilium.run(ctx, None)["outputs"]["summarizer"] == text
    clock.advance(days=2)
    result(env, pid, "lab.gbs", value, "swab", source="lab", metadata=GBS, ago=2, reported_at=clock().isoformat())
    confirmed = core.get_patient_view(pid)["week_summary"]
    assert "Результат предварительный" not in confirmed and "окончательный результат" not in confirmed
    assert ("Обнаружен стрептококк" in confirmed) == (value == "positive")


def test_archived_replay_rejects_an_edited_alert():
    from tools import build_consilium_review as audit

    data = json.loads(audit.ARCHIVE.read_text(encoding="utf-8"))
    edited = next(r for r in data["rows"] if r["id"] == "twins" and r["shadow"])
    edited["delivered"] = edited["plan"] = "Изменённый текст без исходной маршрутизации."
    with pytest.raises(ValueError, match="changed delivered"):
        audit.verify_replay(data)
