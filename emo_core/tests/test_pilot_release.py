import shutil

import httpx
import pytest
from sqlalchemy import update

from emo_core.core.config import Settings
from emo_core.db.models import ModelRuntime, Questionnaire
from emo_core.main import create_app
from emo_core.services import pilot_release as pilot
from emo_core.services.policies import DEFAULT_DIR, policy


def pilot_config():
    return Settings(
        _env_file=None,
        app_env="test",
        ai_mode="mock",
        pilot_release=pilot.VERSION,
        prompt_trace_enabled=False,
        proactive_worker_enabled=False,
        jwt_jwks_url="http://bff:3001/api/internal/emo/jwks",
        emo_consent_url="http://bff:3001/api/internal/emo/consent",
        emo_consent_token="test-consent-fixture-01234567890123",
    )


def test_engineering_acceptance_does_not_change_clinical_status():
    settings = pilot_config()
    assert create_app(settings).state.settings.pilot_release == pilot.VERSION
    for filename in ("safety_rules.yaml", "screening_policy.yaml"):
        rules = policy(settings, filename)
        assert rules["clinical_review_status"] == "pending"
        assert not rules["reviewed_by"] and not rules["approval_reference"]


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("pilot_release", "next"),
        ("app_env", "production"),
        ("ai_mode", "live"),
        ("external_ai_allowed", True),
        ("demo_auth_enabled", True),
        ("voice_enabled", True),
        ("proactive_worker_enabled", True),
        ("prompt_trace_enabled", True),
        ("jwt_jwks_url", ""),
        ("emo_consent_url", ""),
        ("emo_consent_token", ""),
        ("policy_dir", "/other"),
    ],
)
def test_incompatible_modes_stop_startup(field, value):
    with pytest.raises(ValueError):
        create_app(pilot_config().model_copy(update={field: value}))


@pytest.mark.parametrize("filename", ["policies/safety_rules.yaml", "questionnaires/gad7.ru.json"])
def test_changed_materials_refuse_pilot(tmp_path, monkeypatch, filename):
    for name in ("policies", "questionnaires"):
        shutil.copytree(DEFAULT_DIR.parent / name, tmp_path / name)
    monkeypatch.setattr(pilot, "DEFAULT_DIR", tmp_path / "policies")
    assert pilot.material_digest(tmp_path) == pilot.EXPECTED_DIGEST
    (tmp_path / filename).write_text("")
    with pytest.raises(ValueError, match="Комплект политик"):
        create_app(pilot_config())


@pytest.mark.asyncio
async def test_runtime_registry_must_match_pinned_files(sessions):
    app = create_app(pilot_config(), sessions)
    async with app.router.lifespan_context(app):
        pass
    async with sessions() as session, session.begin():
        await session.execute(
            update(Questionnaire).where(Questionnaire.code == "GAD7").values(scoring_rules={})
        )
    with pytest.raises(ValueError, match="редакции в БД"):
        async with app.router.lifespan_context(app):
            pytest.fail("Подменённая версия допущена")


@pytest.mark.parametrize(
    "override", [{"ai_mode": "live"}, {"ai_mode": "disabled"}, {"voice_enabled": True}]
)
async def test_pilot_cannot_be_overridden_by_saved_runtime(sessions, override):
    app = create_app(pilot_config(), sessions)
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client,
    ):
        assert (await client.get("/health")).json() == {
            "status": "ok",
            "pilot_release": pilot.VERSION,
            "clinical_approval": False,
        }
        assert (await client.get("/ready")).status_code == 200
        for path in ("/dev/token", "/dev/jev/analyze", "/dev/worker/run"):
            assert (await client.post(path, json={})).status_code == 404
        async with sessions() as session, session.begin():
            session.add(ModelRuntime(id=1, **override))
        assert (await client.get("/ready")).status_code == 503
        async with sessions() as session:
            assert not (await app.state.voice.configuration(session))["server_enabled"]
    with pytest.raises(ValueError, match="Настройки моделей"):
        async with app.router.lifespan_context(app):
            pytest.fail("Неверный режим пилота допущен")
