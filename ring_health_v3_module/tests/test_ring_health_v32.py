"""Ring 3.2: missing answers and pending starts must not produce cycle forecasts."""

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from src.ring_health_v3 import adapter_core
from src.ring_health_v3.api import app
from src.ring_health_v3.engine import RingHealthV3, RingHealthV32
from src.ring_health_v3.schema import AnalyzeRequest31, AnalyzeRequest32, Profile32

VERSION = "ring-health-v3.2.0"
QUESTIONS = (
    "pregnant", "breastfeeding", "hormonal_contraception", "menopausal_hormone_therapy",
    "hysterectomy", "bilateral_oophorectomy",
)


@pytest.fixture(scope="module")
def eng():
    return RingHealthV32()


@pytest.fixture
def case():
    return json.loads((Path(__file__).parent / "fixtures/zabyla-otmetit.json").read_text())


def assert_pending(fertility, *, carried=False):
    """Allow only the question itself and the two safe status objects, including nested fields."""
    suggestions = fertility["unlogged_period_suggestions"]
    assert len(suggestions) == 1
    probability = suggestions[0]["probability"]
    if carried:
        assert probability is None
    else:
        assert 0 < probability <= 1
    illness = fertility["data_quality"]["possible_illness_nights_last14"]
    assert type(illness) is int and 0 <= illness <= 14
    assert fertility == {
        "status": "period_confirmation_required",
        "ovulation": {"status": "pending_confirmation", "date": None, "interval_80": None},
        "data_quality": {"confidence": "low", "possible_illness_nights_last14": illness},
        "unlogged_period_suggestions": [{
            "date": "2026-05-04", "probability": probability, "action": "ask_user_to_confirm_period_start",
        }],
    }


@pytest.mark.parametrize("field", QUESTIONS)
def test_missing_null_invalid_and_explicit_exclusion(eng, field):
    profile = {"age": 35, **dict.fromkeys(QUESTIONS, False)}
    q = {"as_of": "2026-05-19", "profile": profile}
    del profile[field]
    for missing in (dict(profile), {**profile, field: None}):
        result = eng.analyze({**q, "profile": missing})
        for module in ("fertility", "menopause"):
            assert result[module] == {"status": "profile_required", "needed": ["profile." + field]}
    for invalid in ("false", 0):
        with pytest.raises(ValidationError):
            Profile32.model_validate({**profile, field: invalid})
    profile[field] = True
    result = eng.analyze(q)
    assert result["fertility"]["status"] == result["menopause"]["status"] == "out_of_scope"


def test_defaults_and_order_are_distinct_from_31(eng):
    q = {"as_of": "2026-05-19", "profile": {"age": 35}}
    assert AnalyzeRequest31.model_validate(q).cycle.infer_unlogged is True
    typed = AnalyzeRequest32.model_validate(q)
    assert typed.cycle.infer_unlogged is False
    result = eng.analyze(typed)
    expected = {"status": "profile_required", "needed": ["profile." + field for field in QUESTIONS]}
    assert result["fertility"] == result["menopause"] == expected


def test_typed_requests_cannot_silently_change_version(case):
    engine = RingHealthV3()
    current = AnalyzeRequest32.model_validate(case)
    for older in (engine.analyze, engine.analyze_v31):
        with pytest.raises(ValueError):
            older(current)
    with pytest.raises(ValueError):
        engine.analyze_v32(AnalyzeRequest31.model_validate(case))
    assert_pending(engine.analyze_v32(current)["fertility"])


def test_unanswered_current_question_masks_both_modes_and_default(eng, case):
    old = eng.analyze_v31(case)
    assert old["fertility"]["ovulation"]["status"] == "detected"
    assert old["fertility"]["data_quality"]["confidence"] == "high"
    del case["cycle"]["infer_unlogged"]
    for override in ({}, {"infer_unlogged": False}, {"infer_unlogged": True}):
        payload = {**case, "cycle": {**case["cycle"], **override}}
        result = eng.analyze(payload)
        assert result["model_version"] == VERSION
        assert "menopause" not in result and result["recommendations"] == []
        assert_pending(result["fertility"])
        assert result["fertility"]["unlogged_period_suggestions"] == old["fertility"]["unlogged_period_suggestions"]
        assert result["fertility"]["data_quality"]["possible_illness_nights_last14"] == (
            old["fertility"]["data_quality"]["possible_illness_nights_last14"]
        )


@pytest.mark.parametrize("infer", [False, True])
def test_historical_question_does_not_block_after_confirmation(eng, case, infer):
    cycle = case["cycle"]
    cycle["infer_unlogged"] = infer
    cycle["period_starts"].remove("2026-03-06")
    # The model now has two questions. Only May concerns the current cycle.
    assert_pending(eng.analyze(case)["fertility"])
    cycle["period_starts"].append("2026-05-04")
    current = eng.analyze(case)["fertility"]
    assert current["status"] == "ok" and current["cycle_start_source"] == "logged"
    assert current["cycle_start"] == "2026-05-04"
    assert [s["date"] for s in current["unlogged_period_suggestions"]] == ["2026-03-06"]
    assert current["ovulation"]["interval_80"] and current["next_period"]["date"]


def test_denial_applies_to_exact_date_and_only_to_that_request(eng, case):
    case["cycle"].update(infer_unlogged=True, denied_starts=["2026-05-03"])
    assert_pending(eng.analyze(case)["fertility"])
    case["cycle"]["denied_starts"] = ["2026-05-04"]
    denied = eng.analyze(case)["fertility"]
    assert denied["status"] == "ok" and denied["cycle_start_source"] == "logged"
    assert denied["cycle_start"] == "2026-04-04" and not denied["unlogged_period_suggestions"]
    assert denied["ovulation"] == eng.analyze_v31(case)["fertility"]["ovulation"]
    del case["cycle"]["denied_starts"]
    assert_pending(eng.analyze(case)["fertility"])


def test_http_contract_and_module_isolation(monkeypatch, eng, case):
    monkeypatch.setenv("RING_HEALTH_API_KEY", "example")
    case["modules"].append("menopause")
    with TestClient(app) as client:
        assert client.post("/v3.2/analyze", json=case).status_code == 401
        client.headers.update({"Authorization": "Bearer example"})
        assert VERSION in client.get("/health/ready").json()["supported_versions"]
        result = client.post("/v3.2/analyze", json=case)
        assert result.status_code == 200 and result.json() == eng.analyze(AnalyzeRequest32.model_validate(case))
        assert_pending(result.json()["fertility"])
        assert result.json()["menopause"]["status"] == "ok"
        assert client.post("/v3.1/analyze", json=case).json()["fertility"]["ovulation"]["status"] == "detected"
        case["profile"].pop("hysterectomy")
        case["profile"]["pregnant"] = None
        missing = client.post("/v3.2/analyze", json=case).json()
        assert missing["fertility"] == missing["menopause"] == {
            "status": "profile_required", "needed": ["profile.pregnant", "profile.hysterectomy"],
        }
        case["profile"]["pregnant"] = "false"
        assert client.post("/v3.2/analyze", json=case).status_code == 422


def test_shadow_cards_do_not_publish_forecasts_while_waiting(case):
    values = {"nights": case["nights"], **case["cycle"]}
    ctx = {"as_of": case["as_of"], "profile": case["profile"]}
    fertility = adapter_core.RingFertilityComponent32()
    card = fertility.compute(values, ctx)
    assert card["mode"] == "SHADOW" and card["status"] == "insufficient_data"
    assert card["insufficient_data"] == ["cycle.period_start_confirmation"]
    assert_pending(card["result"])
    values["denied_starts"] = ["2026-05-04"]
    assert fertility.compute(values, ctx)["status"] == "ok"
    ctx["profile"].pop("breastfeeding")
    ctx["profile"]["bilateral_oophorectomy"] = None
    for component in (fertility, adapter_core.RingMenopauseComponent32()):
        card = component.compute(values, ctx)
        assert card["mode"] == "SHADOW" and card["status"] == "insufficient_data"
        assert card["insufficient_data"] == ["profile.breastfeeding", "profile.bilateral_oophorectomy"]
        assert card["result"] == {"status": "profile_required", "needed": card["insufficient_data"]}


def test_client_keeps_the_question_after_25_days_without_new_nights(eng, case):
    cycle = case["cycle"]
    cycle["pending_starts"] = ["2026-05-04"]
    current = eng.analyze(case)["fertility"]
    assert_pending(current)
    assert current["unlogged_period_suggestions"][0]["probability"] == .971

    case["as_of"] = "2026-06-13"
    cycle["pending_starts"] = []
    baseline = eng.analyze(case)["fertility"]
    assert baseline["status"] == "ok" and not baseline["unlogged_period_suggestions"]
    cycle["pending_starts"] = ["2026-03-05"]
    assert eng.analyze(case)["fertility"] == baseline
    cycle["pending_starts"].append("2026-05-04")
    assert_pending(eng.analyze(case)["fertility"], carried=True)
    cycle["denied_starts"] = ["2026-05-05"]
    assert_pending(eng.analyze(case)["fertility"], carried=True)
    cycle["denied_starts"] = ["2026-05-04"]
    assert eng.analyze(case)["fertility"] == baseline


@pytest.mark.parametrize("confirmed", ["2026-05-03", "2026-05-04", "2026-05-05"])
def test_client_question_resolved_by_calendar(eng, case, confirmed):
    cycle = case["cycle"]
    cycle["pending_starts"] = ["2026-05-04"]
    if confirmed == "2026-05-03":
        # A correction to an earlier date must explicitly close the later question.
        cycle["pending_starts"].clear()
    cycle["period_starts"].append(confirmed)
    result = eng.analyze(case)["fertility"]
    assert result["status"] == "ok" and result["cycle_start_source"] == "logged"
    assert result["cycle_start"] == confirmed and not result["unlogged_period_suggestions"]


def test_pending_starts_are_validated_and_forwarded_by_http_and_shadow(monkeypatch, case):
    case["as_of"] = "2026-06-13"
    case["cycle"]["pending_starts"] = ["2026-05-04"]
    monkeypatch.setenv("RING_HEALTH_API_KEY", "example")
    with TestClient(app, headers={"Authorization": "Bearer example"}) as client:
        response = client.post("/v3.2/analyze", json=case)
        assert response.status_code == 200
        assert_pending(response.json()["fertility"], carried=True)
        assert client.post("/v3.1/analyze", json=case).status_code == 422
        for invalid in (["20260504"], ["2026-02-30"], ["2026-05-04"] * 2, ["2026-06-14"], "2026-05-04"):
            bad = {**case, "cycle": {**case["cycle"], "pending_starts": invalid}}
            assert client.post("/v3.2/analyze", json=bad).status_code == 422

    values = {"nights": case["nights"], **case["cycle"]}
    ctx = {"as_of": case["as_of"], "profile": case["profile"]}
    card = adapter_core.RingFertilityComponent32().compute(values, ctx)
    assert card["status"] == "insufficient_data" and card["insufficient_data"] == ["cycle.period_start_confirmation"]
    assert card["result"] == response.json()["fertility"]
