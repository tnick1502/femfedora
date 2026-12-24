from emo_core.core.exceptions import ProviderUnavailable
from emo_core.providers.jev_provider import TypeSafeJevProvider
from emo_core.schemas.emotion import EmotionAnalysis


class EmotionAnalyzer:
    def __init__(self, provider):
        """Сохраняет провайдера анализа эмоциональных и защитных маркеров."""
        self.provider = provider

    async def analyze(
        self, text: str, previous_turns=None, *, consent_active=None
    ) -> EmotionAnalysis:
        """Запрашивает анализ текста или возвращает available=False при сбое провайдера.

        В ошибочном результате сохраняет только известный безопасный код ошибки;
        оценки маркеров при недоступности не придумывает.
        """
        try:
            if consent_active and isinstance(self.provider, TypeSafeJevProvider):
                return await self.provider.analyze_with_context(
                    text, previous_turns, consent_active=consent_active
                )
            contextual = getattr(self.provider, "analyze_with_context", None)
            if contextual and previous_turns:
                return await contextual(text, previous_turns)
            return await self.provider.analyze(text)
        except ProviderUnavailable as error:
            code = str(error)
            allowed = {
                "jev_unavailable",
                "jev_invalid_response",
                "external_ai_disabled",
                "external_ai_consent_revoked",
            }
            return EmotionAnalysis(
                available=False,
                scope="unavailable",
                error_code=code if code in allowed else "classifier_unavailable",
            )
