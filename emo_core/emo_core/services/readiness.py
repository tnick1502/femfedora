"""Проверка готовности без записи в БД и без внешних API."""

import asyncio
import shutil

from sqlalchemy import false, select, union_all

from emo_core.db.base import Base
from emo_core.services.model_registry import ModelRegistry

# Один запрос разрешает все имена таблиц и колонок. Ни одной строки с данными
# пациентов СУБД не читает и не передаёт приложению.
SCHEMA_PROBE = union_all(
    *(
        select(1).select_from(select(table).where(false()).subquery())
        for table in Base.metadata.sorted_tables
    )
)


def _voice_ready(voice, settings):
    """Проверяет доступность декодера и выбранного распознавателя без запуска ASR."""
    import imageio_ffmpeg

    backend = settings.voice_backend
    caps = voice.capabilities(settings.ai_mode, enabled=True, backend=backend)
    if not caps["backends"][backend] or not shutil.which(imageio_ffmpeg.get_ffmpeg_exe()):
        return False
    if backend == "gigaam":
        import numpy
        import sherpa_onnx

        return (
            callable(numpy.frombuffer)
            and callable(sherpa_onnx.OfflineRecognizer.from_nemo_ctc)
            and voice.gigaam.verified()
        )
    return True


async def ready(state):
    """Проверяет схему и эффективные настройки, затем без соединения БД проверяет голос."""
    async with state.sessions() as session:
        await session.execute(SCHEMA_PROBE)
        snapshot = await ModelRegistry(state.settings).resolve(session, read_only=True)
    return not snapshot.settings.voice_enabled or await asyncio.to_thread(
        _voice_ready, state.voice, snapshot.settings
    )
