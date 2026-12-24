"""Boundary checks for the hand-off from the clinical record to optional experts."""
from types import SimpleNamespace

import pytest

from conftest import new_pregnancy, obs
from pregnancy_core import consilium
from pregnancy_core.panel_prompt import coverage_feedback, reference_feedback
from pregnancy_core.risk import HISTORY_REVIEW
from test_ml_experts import history


@pytest.mark.parametrize("positive", [*[(c,) for c in HISTORY_REVIEW],
                                      ("anamnesis.family_history_pe", "anamnesis.pregnancy_interval_over_10y"),
                                      ("anamnesis.family_history_pe",), ()])
def test_unrelated_conflict_does_not_remove_pe_review(env, positive):
    core, clock, calls = env
    pid = new_pregnancy(core, clock)
    history(pid, core, clock)
    calls.clear()
    rows = [obs(k, True, clock, k, source="doctor", hours_ago=0)
            for k in ("anamnesis.nulliparous", *positive)]
    assert core.ingest(pid, rows)["accepted"] == len(rows)
    state = core.get_state(pid)
    assert state.risk("calc.preeclampsia_history").status == "MANUAL_REVIEW"
    zone = core.get_zone(pid)
    assert "data_conflict" in {r.code for r in zone.reasons}
    should_review = len(positive) == 2 or any(k in HISTORY_REVIEW for k in positive)
    assert zone.priority == ("review" if should_review else "insufficient_data")
    assert ("профилактику" in core.get_patient_view(pid)["week_summary"]) == should_review
    assert all(c["value"] is None for c in core.get_expert_panel(pid)["experts"])
    assert not calls


@pytest.mark.parametrize("bad", ["repeated", "date", "contract", "wrong_day", "missing", "order", "nan"])
def test_corrupt_shadow_cards_are_rejected_before_llm(env, bad):
    core, clock, _ = env
    pid = new_pregnancy(core, clock)
    history(pid, core, clock)
    panel = core.get_expert_panel(pid)
    ctx = core.get_context(pid)
    consilium.research_context(ctx, panel)
    first = panel["experts"][0]
    assert first["status"] == "OK"
    if bad == "repeated":
        panel["experts"].append(first)
    elif bad == "date":
        panel["as_of_date"] = "1900-01-01"
    elif bad == "contract":
        first["version"] = "other"
    elif bad == "wrong_day":
        first["details"]["as_of_ga_days"] += 1
    elif bad == "missing":
        first["details"]["before_34"] = None
    elif bad == "order":
        first["details"]["next_4_weeks"] = .9
    else:
        first["value"] = float("nan")
    with pytest.raises(ValueError):
        consilium.research_context(ctx, panel)


def test_invalid_provider_encoding_isolated(env, monkeypatch):
    core, clock, _ = env
    pid = new_pregnancy(core, clock)
    history(pid, core, clock)
    ptb = next(c for c in core.components if c.id == "ml.preterm_woman")
    monkeypatch.setattr(ptb, "_predict", lambda _: {
        "input_contract_version": ptb.version, "status": "MODEL_ERROR", "reasons": ["\ud800"]})
    panel = core.get_expert_panel(pid)
    assert panel["experts"][0]["status"] == "COMPONENT_ERROR"
    assert panel["experts"][1]["component_id"] == "ml.hdp_history"


def test_window_is_not_a_test_result_and_today_is_not_onset():
    rows = [{"kind": "окно", "detail": "Дата выполнения неизвестна. В карте нет результата."},
            {"kind": "действие", "detail": "Врач отметил нарушение углеводного обмена."}]
    panel = dict(research_experts=[], round=rows, plan="", evidence="", priority="review")
    plan = SimpleNamespace(required_prefix=[])
    for text in ("Проба не выполнена.", "УЗИ третьего триместра проводится сейчас."):
        assert consilium.opinion_issue(text, panel, plan) == "unsupported_completion"
    assert consilium.opinion_issue("Нарушение обнаружено во втором триместре.", panel, plan) == "unsupported_schedule"
    assert consilium.opinion_issue("В строке 1 указан результат.", panel, plan) == "inline_reference"
    assert consilium.opinion_issue(rows[0]["detail"], panel, plan) is None
    assert coverage_feedback(rows[:1], "Проба не выполнена.", None, research=True)
    assert not coverage_feedback(rows[:1], rows[0]["detail"], None, research=True)


def test_references_need_both_finding_and_action():
    rows = [{"kind": "наблюдение"}, {"kind": "безопасность"}]
    assert len(reference_feedback(rows, None)) == 2
    assert reference_feedback(rows, [1])[0].startswith("Строка 2.")
    assert reference_feedback(rows, [2])[0].startswith("Строка 1.")
    assert not reference_feedback(rows, [2, 1])


def test_discussion_of_bp_plan_cannot_create_treatment_or_daily_measurements():
    action = "Обсудите с врачом профилактику и план контроля давления."
    panel = dict(research_experts=[], round=[dict(kind="действие", detail=action)],
                 plan=action, evidence="", priority="review")
    plan = SimpleNamespace(required_prefix=[])
    for text in ("План контроля включает ежедневный мониторинг.", "Нужна консультация для коррекции терапии.",
                 "Необходимо регулярно измерять давление."):
        assert consilium.opinion_issue(text, panel, plan) == "unsupported_plan"
    assert consilium.opinion_issue(action, panel, plan) is None


def test_unavailable_partial_screen_preserves_conflict_and_independent_signal(env, monkeypatch):
    core, clock, _ = env
    pid = new_pregnancy(core, clock)
    pe = next(c for c in core.components if c.id == "calc.preeclampsia_history")

    def broken(*args):
        raise RuntimeError("internal provider error")

    monkeypatch.setattr(pe, "independent_pe_factors", broken)
    r = core.ingest(pid, [obs("anamnesis.nulliparous", True, clock, "parity", hours_ago=0),
                          obs("anamnesis.chronic_hypertension", True, clock, "chronic", hours_ago=0)])
    assert r["state_status"] == "fresh"
    assert core.get_state(pid).risk(pe.id).status == "MANUAL_REVIEW"
    assert core.get_zone(pid).priority == "review"
    assert "профилактику" in core.get_patient_view(pid)["week_summary"]
