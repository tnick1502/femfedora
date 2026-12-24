from types import SimpleNamespace

import pytest

from emo_core.core.exceptions import ProviderUnavailable
from emo_core.providers.jev_provider import TypeSafeJevProvider
from emo_core.providers.mock_providers import MockJevProvider
from emo_core.schemas.emotion import CATEGORIES, MARKERS
from tests.conftest import conversation, send


async def test_multiple_markers():
    """Проверяет одновременное распознавание нескольких категорий mock-классификатором."""
    result = await MockJevProvider().analyze("Мне тревожно и я устала. Плохо сплю")
    assert all(result.markers[k] == 1 for k in ("anxiety", "fatigue", "sleep_problem"))


async def test_real_adapter_contract(config):
    """Проверяет схему вопросов TypeSafe SDK, преобразование оценок и фиксацию версии Jev."""
    config.jev_gate_enabled = False
    provider = TypeSafeJevProvider(config)

    async def ask(state, questions):
        """Проверяет отправленные вопросы SDK и возвращает заранее заданные оценки."""
        assert set(MARKERS) <= questions.keys()
        assert all(questions[k].model_dump()["type"] == "noul" for k in CATEGORIES)
        return SimpleNamespace(
            nouls={k: SimpleNamespace(noul=0.9 if k == "anxiety" else 0.1) for k in MARKERS},
            choices={"intent": SimpleNamespace(choice="support")},
        )

    provider.ask = ask
    result = await provider.analyze("текст")
    assert result.markers["anxiety"] == 0.9
    assert result.model_version == "jev-1.14.0"


@pytest.mark.parametrize("value", [float("nan"), 2, -1])
def test_reject_invalid_jev(value):
    """Проверяет отказ от нечисловых, неполных или выходящих за диапазон оценок Jev."""
    with pytest.raises(ProviderUnavailable):
        TypeSafeJevProvider.read_nouls(
            SimpleNamespace(nouls={"a": SimpleNamespace(noul=value)}), ["a"]
        )


async def test_classifier_failure_has_no_fabricated_complaints(client, auth, app):
    """Проверяет отсутствие выдуманных жалоб при недоступном классификаторе."""

    class Broken:
        async def analyze(self, text):
            """Имитирует недоступность Jev без резервной mock-классификации."""
            raise ProviderUnavailable("unavailable")

    app.state.jev = Broken()
    cid = await conversation(client, auth)
    response = await send(client, auth, cid, "Мне тревожно")
    assert response.json()["assistant_message"]["metadata"]["analysis_available"] is False
    assert (await client.get("/api/v1/emo/complaints", headers=auth["anna"])).json()["items"] == []


async def test_long_message_keeps_every_safety_question_across_batches(config):
    provider = TypeSafeJevProvider(config)
    config.jev_gate_enabled = False
    message = "а" * 12_000
    seen = []

    async def ask(state, questions):
        assert state["message"] == message
        seen.extend(questions)
        return SimpleNamespace(
            nouls={k: SimpleNamespace(noul=0.8) for k in questions if k in MARKERS},
            choices={
                k: SimpleNamespace(choice=v)
                for k, v in {
                    "intent": "information",
                    "subject": "self",
                    "answer_goal": "access",
                }.items()
                if k in questions
            },
        )

    provider.ask = ask
    result = await provider.analyze(message)
    assert result.input_calls > 1 and len(seen) == len(set(seen))
    assert set(result.markers) == set(MARKERS)
    assert result.answer_goal == "access"


async def test_gate_cannot_start_full_analysis_after_consent_revocation(config):
    from unittest.mock import AsyncMock

    from emo_core.services.emotion_analyzer import EmotionAnalyzer

    provider = TypeSafeJevProvider(config)
    provider.ask = AsyncMock(
        return_value=SimpleNamespace(nouls={"clinical_relevance": SimpleNamespace(noul=1)})
    )
    result = await EmotionAnalyzer(provider).analyze(
        "Привет", consent_active=AsyncMock(return_value=False)
    )
    assert not result.available and result.error_code == "external_ai_consent_revoked"
    provider.ask.assert_awaited_once()
