import hashlib
from unittest.mock import Mock

import httpx
from sqlalchemy import event, text

from emo_core.audio import gigaam
from emo_core.db.models import ModelRuntime
from emo_core.services.model_registry import ModelRegistry


async def assert_unavailable(client):
    response = await client.get("/ready")
    assert response.status_code == 503
    assert response.json() == {"status": "unavailable"}
    assert response.headers["cache-control"] == "no-store"


async def test_ready_is_two_read_only_queries_without_user_or_model_initialization(
    client, sessions, app, monkeypatch
):
    monkeypatch.setattr(
        app.state.voice.gigaam, "installed", Mock(side_effect=AssertionError("voice disabled"))
    )
    engine = sessions.kw["bind"].sync_engine
    queries = []

    def capture(conn, cursor, statement, params, context, many):
        queries.append(statement)

    event.listen(engine, "before_cursor_execute", capture)
    try:
        response = await client.get("/ready")
    finally:
        event.remove(engine, "before_cursor_execute", capture)
    assert response.status_code == 200 and response.json() == {"status": "ok"}
    assert len(queries) == 2 and all(q.startswith("SELECT") for q in queries)
    async with sessions() as session:
        assert await session.get(ModelRuntime, 1) is None


async def test_ready_detects_incomplete_schema_even_when_health_responds(client, sessions):
    # Поле последней миграции. Эта фикстура использует отдельную расходуемую тестовую БД.
    async with sessions() as session, session.begin():
        await session.execute(text("ALTER TABLE emo_voice_inputs DROP COLUMN attempts"))
    assert (await client.get("/health")).status_code == 200
    await assert_unavailable(client)


async def test_ready_checks_effective_model_settings_and_masks_exceptions(
    client, sessions, monkeypatch, caplog
):
    async with sessions() as session, session.begin():
        session.add(ModelRuntime(id=1, ai_mode="live"))
    await assert_unavailable(client)
    async with sessions() as session, session.begin():
        (await session.get(ModelRuntime, 1)).ai_mode = "disabled"
    assert (await client.get("/ready")).status_code == 200

    async def unavailable(*args, **kwargs):
        raise RuntimeError("sensitive-provider-detail")

    monkeypatch.setattr(ModelRegistry, "resolve", unavailable)
    await assert_unavailable(client)
    assert "sensitive-provider-detail" not in caplog.text


async def test_ready_verifies_local_files_on_change_without_inference(
    client, app, sessions, tmp_path, monkeypatch
):
    model = app.state.voice.gigaam
    model.directory = tmp_path
    async with sessions() as session, session.begin():
        session.add(ModelRuntime(id=1, voice_enabled=True, voice_backend="gigaam"))
    await assert_unavailable(client)
    files = {"model.int8.onnx": b"test weights", "tokens.txt": b"test tokens"}
    checksums = {name: hashlib.sha256(data).hexdigest() for name, data in files.items()}
    monkeypatch.setattr(gigaam, "FILES", checksums)
    verify = Mock(wraps=gigaam.verify)
    monkeypatch.setattr(gigaam, "verify", verify)
    for name, data in files.items():
        (tmp_path / name).write_bytes(data)
    for _ in range(2):
        assert (await client.get("/ready")).status_code == 200
    assert verify.call_count == 1
    path = tmp_path / "model.int8.onnx"
    path.write_bytes(b"corrupt")
    await assert_unavailable(client)
    await assert_unavailable(client)
    assert verify.call_count == 2
    path.write_bytes(files[path.name])
    assert (await client.get("/ready")).status_code == 200
    assert verify.call_count == 3 and model.recognizer is None
    monkeypatch.setenv("IMAGEIO_FFMPEG_EXE", str(tmp_path / "absent"))
    await assert_unavailable(client)


async def test_ready_checks_deepgram_without_contacting_providers(
    client, config, sessions, monkeypatch
):
    async with sessions() as session, session.begin():
        session.add(ModelRuntime(id=1, voice_enabled=True, voice_backend="deepgram"))
    config.deepgram_api_key = "synthetic-only"
    await assert_unavailable(client)  # Режим mock не разрешает доступ к Deepgram.
    config.ai_mode = "live"
    config.external_ai_allowed = True
    config.llm_api_key = config.typesafe_api_key = "synthetic-only"
    config.llm_model = "test"
    config.ai_processing_region = "test"
    config.llm_base_url = "https://llm.example.invalid"
    config.allowed_llm_hosts = "llm.example.invalid"
    network = Mock(side_effect=AssertionError("unexpected external request"))
    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", network)
    assert (await client.get("/ready")).status_code == 200
    config.deepgram_api_key = ""
    await assert_unavailable(client)
    network.assert_not_called()
