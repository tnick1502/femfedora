"""Only research callers may consult ML. The clinical path does not consume scores."""
import json
from types import SimpleNamespace

from conftest import KB, Clock, fake_predict, new_pregnancy, obs
from fastapi.testclient import TestClient
import pytest

from pregnancy_core import Core, HDPHistory, MLExpert, PretermWoman, consilium, default_components
from pregnancy_core.api import create_app
from pregnancy_core.panel_prompt import coverage_feedback
from pregnancy_core.risk import PRETERM_INPUTS


def history(pid, core, clock):
    data = [obs("dating.established", {"established_on": "2026-10-10", "edd": "2027-02-24"},
                clock, "confirmed-date", source="doctor")]
    assert core.ingest(pid, data)["accepted"] == 1


def response(score=.1456):
    return {"input_contract_version": HDPHistory.CONTRACT, "status": "OK", "model_version": "test-hdp",
            "probabilities": {"hdp_recorded": score}}


def test_paired_experiment_never_changes_patient_state_or_urgency(tmp_path):
    clock, calls = Clock(), []
    def hdp(inputs):
        calls.append(inputs)
        return response()
    core = Core(f"sqlite:///{tmp_path / 'check.db'}",
                KB, default_components(KB, preterm_predict=fake_predict([]), hdp_predict=hdp), clock=clock)
    try:
        pid = new_pregnancy(core, clock)
        history(pid, core, clock)
        before = core.get_patient_view(pid), core.get_zone(pid), core.outbox(pid)
        ctx = core.get_context(pid)
        original = json.dumps(ctx)
        panel = core.get_expert_panel(pid)
        assert [x["status"] for x in panel["experts"]] == ["OK", "OK"]
        assert set(calls[0]) == ((set(PRETERM_INPUTS) - {"prepregnancy_cigarettes_per_day"}) |
                                 {"pregnancy_ongoing", "singleton_confirmed", "dating_confirmed"})
        experiment = consilium.research_context(ctx, panel)
        assert json.dumps(ctx) == original
        assert before == (core.get_patient_view(pid), core.get_zone(pid), core.outbox(pid))
        assert "hdp_recorded" not in original and "0.1456" not in original
        for role in ("obstetrician", "therapist", "summarizer"):
            blocks = consilium.build_blocks(experiment, role, "обзор недели")
            assert "hdp_recorded" in blocks[-1]["text"] and "0.1456" in blocks[-1]["text"]
        assert consilium.opinion_issue("Прогноз модели 14,56 %", experiment["consultation"],
                                       consilium.plan_reasoning(ctx)) == "research_score"
        panel["experts"][1]["value"] = 2.8
        with pytest.raises(ValueError):
            consilium.research_context(ctx, panel)
        panel["experts"][1]["details"]["outcome"] = "unapproved"
        with pytest.raises(ValueError):
            consilium.research_context(ctx, panel)
        panel = core.get_expert_panel(pid)
        calls.clear()
        with TestClient(create_app(core, api_keys={"research": ["doctor"]}),
                        headers={"X-Api-Key": "research"}) as api:
            path = f"/v1/pregnancies/{pid}"
            for resource in ("state", "patient", "context", "outbox", "zone"):
                got = api.get(f"{path}/{resource}")
                assert got.status_code == 200 and "ml.hdp_history" not in got.text and "0.1456" not in got.text
            assert api.post(f"{path}/evaluate/ml.hdp_history").status_code == 404
            assert not calls
        core.ingest(pid, [obs("bp", {"sys": 165, "dia": 112}, clock, "danger")])
        with pytest.raises(ValueError):
            consilium.research_context(core.get_context(pid), panel)
        assert core.get_state(pid).urgent()
    finally:
        core.db.close()


def test_experts_never_delay_urgent_action(env):
    core, clock, calls = env
    pid = new_pregnancy(core, clock)
    core.ingest(pid, [obs("bp", {"sys": 165, "dia": 112}, clock, "danger")])
    history(pid, core, clock)
    assert core.get_state(pid).urgent() and not calls
    assert consilium.run(core.get_context(pid), None)["generation"] == "clinical_template"
    assert not calls
    assert core.get_expert_panel(pid)["experts"][0]["status"] == "OK"
    assert len(calls) == 1


def test_conflicting_parity_blocks_both_models(env):
    core, clock, _ = env
    pid = new_pregnancy(core, clock)
    history(pid, core, clock)
    core.ingest(pid, [obs("anamnesis.nulliparous", True, clock, "q-anamnesis.nulliparous", hours_ago=0)])
    cards = core.get_expert_panel(pid)["experts"]
    assert [c["status"] for c in cards] == ["MANUAL_REVIEW", "MANUAL_REVIEW"]
    assert all(c["value"] is None for c in cards)


def test_extra_expert_registration_minimal_input_and_failures(tmp_path):
    clock, calls = Clock(), []
    def predict(record):
        calls.append(record)
        return {"status": "OK", "input_contract_version": "age-v1", "model_version": "demo-1",
                "probabilities": {"example": 0.02}}
    extra = MLExpert(id="ml.example", title="Тест", contract="age-v1", outcome="example",
                     fields={"age": "derived.age_at_edd"}, predict=predict, model_version="demo-1")
    core = Core(f"sqlite:///{tmp_path / 'extra.db'}", KB,
                default_components(KB, extra_experts=iter([extra])), clock=clock)
    try:
        pid = new_pregnancy(core, clock)
        context = core.get_context(pid)
        panel = core.get_expert_panel(pid)
        assert calls == [{"age": 34}]
        assert panel["experts"][-1]["value"] == .02
        assert panel["experts"][-1]["mode"] == "SHADOW"
        assert "example" not in json.dumps(consilium.research_context(context, panel)["consultation"])
        extra._predict = lambda _: 1 / 0
        assert core.get_expert_panel(pid)["experts"][-1]["status"] == "MODEL_ERROR"
        assert core.get_context(pid)["context_hash"] == context["context_hash"]
    finally:
        core.db.close()


def test_provider_cannot_mutate_another_experts_measurement():
    def predict(values):
        values["bp"]["sys"] = 100
        return response()
    extra = MLExpert(id="ml.example", title="Тест", contract=HDPHistory.CONTRACT, outcome="hdp_recorded",
                     fields={"bp": "bp"}, predict=predict)
    record = {"bp": {"sys": 170, "dia": 110}}
    assert extra.compute(record, SimpleNamespace(ga_days=200))["status"] == "OK"
    assert record["bp"]["sys"] == 170


def _inputs(expert):
    return {**dict.fromkeys(expert.inputs, 1), "derived.dating_confidence": "high",
            "anamnesis.chronic_hypertension": False}


@pytest.mark.parametrize("score", [float("nan"), 1.01, -.1, True, None, "0.12"])
def test_bad_probability_is_unavailable(score):
    model = HDPHistory(lambda _: response(score))
    card = model.compute(_inputs(model), SimpleNamespace(ga_days=94))
    assert card["status"] == "MODEL_ERROR" and card["value"] is None


def test_reject_out_of_calendar_and_version_mismatch():
    model = HDPHistory(lambda _: {**response(), "input_contract_version": "other"})
    assert model.compute(_inputs(model), SimpleNamespace(ga_days=294))["status"] == "NOT_APPLICABLE"
    assert model.compute(_inputs(model), SimpleNamespace(ga_days=293))["status"] == "MODEL_ERROR"


@pytest.mark.parametrize("day", [196, 210, 224, 231, 238, 258])
def test_reject_inconsistent_horizon(day):
    def predict(snapshot):
        value = fake_predict([])(snapshot)
        p = value["probabilities"]
        if day in (224, 238):
            p["before_32_weeks"] = .001
        else:
            p["preterm_within_next_4_weeks"] = .001
        return value
    model = PretermWoman(predict)
    assert model.compute(_inputs(model), SimpleNamespace(ga_days=day))["status"] == "MODEL_ERROR"


def test_planned_investigation_is_not_proof_of_performance():
    future = [{"kind": "период", "detail": "Предстоящий период. Общий анализ крови."}]
    assert coverage_feedback(future, "Общий анализ крови проведён.", None)
    ctg = [{"kind": "получено", "detail": "Текущая КТГ выполнена."},
           {"kind": "предстоит", "detail": "КТГ с 2026-09-22 по 2026-10-05."}]
    assert coverage_feedback(ctg, "Текущая КТГ выполнена. УЗИ с 2026-09-22 по 2026-10-05.", None)


def test_research_review_retains_sample_time_and_comparison():
    sample = "Гемоглобин 107 г/л, забор в 27+6 (2-й триместр, не ниже порога 105 г/л)"
    rows = [{"kind": "проба", "detail": sample}]
    assert not coverage_feedback(rows, sample, None, research=True)
    for bad in (sample.replace("не ниже", "ниже"), sample.replace("27+6", "28+0"),
                sample.replace("27+6", "27+6 триместре"), sample.split("(")[0]):
        assert coverage_feedback(rows, bad, None, research=True)


def test_research_does_not_invent_or_disclose_an_inapplicable_outcome():
    panel = {"priority": "none", "plan": "", "evidence": "", "questions": [],
             "round": [{"kind": "окно", "detail": "Период с 2026-10-20 по 2026-11-02."}],
             "research_experts": [{"outcome": "hdp_recorded", "probability": .05}]}
    blocks = consilium.blocks_for(panel, "obstetrician", "", None)
    assert "hdp_recorded" in blocks[-1]["text"] and "before_37_weeks" not in blocks[-1]["text"]
    plan = SimpleNamespace(required_prefix=[])
    assert consilium.opinion_issue("Фоновая отметка по анамнезу.", panel, plan) == "research_score"
    assert consilium.opinion_issue("Требует немедленного уточнения.", panel, plan) == "urgency"
    assert not consilium.opinion_issue("Период с 20.10.2026 по 2.11.2026.", panel, plan)
    assert consilium.opinion_issue("Период с 20.10.2026 по 20.11.2026.", panel, plan) == "unsupported_number"
