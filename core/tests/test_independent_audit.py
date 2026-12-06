"""Независимые регрессии повторного аудита входа и доказательств, без LLM."""

from copy import deepcopy
from datetime import datetime, timezone
import math

import pytest

from conftest import KB, new_pregnancy, obs
from pregnancy_core.conditions import evaluate
from pregnancy_core.ga import parse_ga
from pregnancy_core.ingest import IngestError, normalize
from pregnancy_core.risk import Component, validate_components
from pregnancy_core.state import Ctx


@pytest.mark.parametrize("value", [math.nan, math.inf, -math.inf, 10**1000])
def test_nonfinite_clinical_numbers_are_rejected(value: float | int) -> None:
    """Отклонить числа, которые нельзя корректно сравнить с клиническим порогом.

    :param value: недопустимое числовое значение
    :return: None
    """
    now = datetime(2026, 12, 6, tzinfo=timezone.utc)
    with pytest.raises(IngestError):
        normalize({"concept": "lab.hb", "value": value, "unit": "g/L", "source_ref": "n",
                   "observed_at": now.isoformat()}, KB, now)


@pytest.mark.parametrize("value", [0, 1, 0.0, 1.0, "False", "true"])
def test_tristate_does_not_accept_boolean_lookalikes(value: object) -> None:
    """Различить клиническое да/нет от числа и строки.

    :param value: неоднозначное представление ответа
    :return: None
    """
    now = datetime(2026, 12, 6, tzinfo=timezone.utc)
    with pytest.raises(IngestError):
        normalize({"concept": "anamnesis.prev_preeclampsia", "value": value,
                   "source_ref": "t", "observed_at": now.isoformat()}, KB, now)


@pytest.mark.parametrize("value", [12, [], {}, "invalid-date"])
def test_invalid_observation_time_returns_input_error(value: object) -> None:
    """Не допускать падение всего пакета при ошибке времени одной записи.

    :param value: ошибочная метка времени
    :return: None
    """
    now = datetime(2026, 12, 6, tzinfo=timezone.utc)
    with pytest.raises(IngestError):
        normalize({"concept": "lab.hb", "value": 120, "unit": "g/L", "source_ref": "d",
                   "observed_at": value}, KB, now)


@pytest.mark.parametrize("value", ["24w7d", "24w9d", True, False, -1])
def test_gestational_literal_cannot_hide_invalid_day_or_boolean(value: object) -> None:
    """Разрешить в записи недель только остаток дней 0–6.

    :param value: некорректный срок
    :return: None
    """
    with pytest.raises(ValueError):
        parse_ga(value)


def test_partial_batch_rejections_keep_original_indices(env: tuple) -> None:
    """Вернуть индекс исходного пакета после отбрасывания предыдущей плохой записи.

    :param env: тестовое ядро
    :return: None
    """
    core, clock, _ = env
    pid = new_pregnancy(core, clock)
    out = core.ingest(pid, [{"concept": "bad"},
                            obs("lab.hb", None, clock, "missing", status="entered_in_error")])
    assert [row["index"] for row in out["rejected"]] == [0, 1]


def test_negative_fact_and_negation_keep_evidence() -> None:
    """Ссылка на явное отрицание должна сохраняться после not.

    :return: None
    """
    now = datetime(2026, 12, 6, tzinfo=timezone.utc)
    facts = [{"id": 71, "concept": "anamnesis.prev_preeclampsia", "value": False,
              "observed_at": now}]
    state = {"latest": {facts[0]["concept"]: {"value": False}}, "derived": {}, "risks": []}
    result = evaluate({"not": {"fact": facts[0]["concept"], "eq": True}},
                      Ctx(facts, state, now.date(), "Europe/Moscow"))
    assert result.value is True and result.evidence == [71]


def test_missing_field_in_recent_measurement_remains_unknown() -> None:
    """Неполное измерение не равно нормальному отрицательному результату.

    :return: None
    """
    now = datetime(2026, 12, 6, tzinfo=timezone.utc)
    facts = [{"id": 72, "concept": "bp", "value": {"dia": 80}, "observed_at": now}]
    ctx = Ctx(facts, {"latest": {}, "derived": {}, "risks": []}, now.date(), "Europe/Moscow")
    result = evaluate({"fact": "bp", "field": "sys", "within_days": 0, "gte": 140}, ctx)
    assert result.value is None


def test_shadow_result_cannot_drive_rule_even_when_category_exists() -> None:
    """Теневой сигнал изолирован не только от текста, но и от вычисления правил.

    :return: None
    """
    now = datetime(2026, 12, 6, tzinfo=timezone.utc)
    state = {"latest": {}, "derived": {}, "risks": [
        {"component_id": "ml.shadow", "mode": "SHADOW", "status": "OK", "category": "HIGH"}]}
    ctx = Ctx([], state, now.date(), "Europe/Moscow")
    assert evaluate({"risk": "ml.shadow", "category_in": ["HIGH"]}, ctx).value is None


def test_startup_rejects_clinical_rule_depending_on_shadow() -> None:
    """Ошибочная зависимость от теневой модели выявляется при старте.

    :return: None
    """
    kb = deepcopy(KB)
    kb.items["audit.rule"] = {"id": "audit.rule", "trigger": {"risk": "ml.shadow", "category_in": ["HIGH"]}}
    errors = validate_components([Component("ml.shadow", "1", "Shadow", "ml", mode="SHADOW")], kb)
    assert any("теневой компонент ml.shadow" in error for error in errors)


def test_component_exception_does_not_expose_raw_content(env: tuple) -> None:
    """Не включать текст исключения провайдера/калькулятора в клинический контекст.

    :param env: тестовое ядро
    :return: None
    """
    core, clock, _ = env
    pid = new_pregnancy(core, clock)

    def failed(v: dict, ctx: object) -> dict:
        """Смоделировать исключение с конфиденциальным содержимым.

        :param v: входы компонента
        :param ctx: расчётный контекст
        :return: результат отсутствует, выбрасывается исключение
        """
        raise RuntimeError("sensitive-provider-response-text")

    next(c for c in core.components if c.id == "calc.weight_gain").compute = failed
    core.ingest(pid, [obs("weight", 70, clock, "weight-audit")])
    result = core.get_state(pid).risk("calc.weight_gain")
    assert result.status == "COMPONENT_ERROR"
    assert result.reasons == ["component_failed", "RuntimeError"]
    assert "sensitive-provider-response-text" not in core.get_context(pid)["context_md"]
