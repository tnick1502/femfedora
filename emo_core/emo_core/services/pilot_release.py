"""Приёмка конкретного комплекта правил для изолированных технических испытаний."""

import json
from hashlib import sha256
from pathlib import Path

from sqlalchemy import select

from emo_core.db.models import ModelRuntime, Questionnaire
from emo_core.services.policies import DEFAULT_DIR
from emo_core.services.questionnaire_materials import material_hash, questionnaire_view

VERSION = "2026-12-12.1"
EXPECTED_DIGEST = "94f71bde601f81cd2d961de93432073ed733ed05f4ea38eb07238c080127486d"


def material_digest(root: Path) -> str:
    """Учитываем имя и содержимое каждого материала, в том числе добавленные файлы."""
    digest = sha256()
    for folder in ("policies", "questionnaires"):
        for path in sorted((root / folder).rglob("*")):
            if path.is_file() and path.suffix in {".yaml", ".yml", ".md", ".json"}:
                digest.update(path.relative_to(root).as_posix().encode() + b"\0")
                digest.update(sha256(path.read_bytes()).digest())
    return digest.hexdigest()


def verify_pilot(settings) -> None:
    if not settings.pilot_release:
        return
    if settings.pilot_release != VERSION:
        raise ValueError("Неизвестная версия пилота")
    if (
        settings.app_env != "test"
        or settings.ai_mode != "mock"
        or settings.policy_dir
        or settings.external_ai_allowed
        or settings.voice_enabled
        or settings.demo_auth_enabled
        or settings.proactive_worker_enabled
        or settings.prompt_trace_enabled
        or not settings.jwt_jwks_url
        or not settings.emo_consent_url
        or not settings.emo_consent_token
    ):
        raise ValueError("Пилот разрешён только с изолированной тестовой конфигурацией")
    if material_digest(DEFAULT_DIR.parent) != EXPECTED_DIGEST:
        raise ValueError("Комплект политик и анкет не совпадает с версией пилота")


def compatible_runtime(row: ModelRuntime | None) -> bool:
    """Ранее сохранённые настройки не должны расширять возможности пилота."""
    return row is None or (row.ai_mode in (None, "mock") and not row.voice_enabled)


async def verify_registry(session) -> None:
    """Сверяем режим и активные редакции, допуская отключённые исторические записи."""
    if not compatible_runtime(await session.get(ModelRuntime, 1)):
        raise ValueError("Настройки моделей в БД несовместимы с версией пилота")
    files = (DEFAULT_DIR.parent / "questionnaires").glob("*.json")
    expected = sorted(material_hash(json.loads(path.read_text())) for path in files)
    active = await session.scalars(select(Questionnaire).where(Questionnaire.enabled.is_(True)))
    if sorted(questionnaire_view(row)["definition_hash"] for row in active) != expected:
        raise ValueError("Активные редакции в БД не совпадают с версией пилота")
