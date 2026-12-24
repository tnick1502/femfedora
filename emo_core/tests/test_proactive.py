from datetime import UTC, datetime, time, timedelta
from unittest.mock import AsyncMock
from uuid import UUID

import pytest
from sqlalchemy import select

from emo_core.core.auth import DEMO_USERS
from emo_core.core.config import Settings
from emo_core.db.models import Message, NotificationOutbox, SafetyEvent, UserSettings
from emo_core.providers.notification_provider import GENERIC_PUSH
from emo_core.services.proactive_engine import ProactiveMessagingEngine
from emo_core.workers import proactive_worker
from emo_core.workers.proactive_worker import dispatch_outbox
from tests.conftest import conversation

NOW = datetime(2026, 11, 10, 12, tzinfo=UTC)


async def test_production_worker_checks_approval_before_scheduling(monkeypatch):
    settings = Settings(_env_file=None, app_env="production", jwt_jwks_url="https://id.test/jwks")
    monkeypatch.setattr(proactive_worker, "get_settings", lambda: settings)
    monkeypatch.setattr(
        proactive_worker,
        "ProactiveMessagingEngine",
        lambda *_: pytest.fail("worker started before policy approval"),
    )
    with pytest.raises(ValueError, match="documented approval"):
        await proactive_worker.main()


async def prepare(client, auth, sessions, now=NOW):
    """Создаёт профиль, беседу и исходные условия для цикла инициативных сообщений."""
    cid = await conversation(client, auth)
    await client.patch(
        "/api/v1/emo/settings",
        headers=auth["anna"],
        json={"proactive_enabled": True, "timezone": "UTC"},
    )
    async with sessions() as s, s.begin():
        user = await s.get(UserSettings, DEMO_USERS["anna"])
        user.created_at = now - timedelta(days=10)
    return UUID(cid)


async def test_consent_and_delivery_idempotence(client, auth, sessions, config):
    """Проверяет обязательное согласие и однократность отправки инициативного сообщения."""
    cid = await conversation(client, auth)
    worker = ProactiveMessagingEngine(config, sessions)
    assert (await worker.run_once(NOW))["sent"] == 0
    await client.patch(
        "/api/v1/emo/settings",
        headers=auth["anna"],
        json={"proactive_enabled": True, "timezone": "UTC"},
    )
    assert (await worker.run_once(NOW))["sent"] == 1
    assert (await worker.run_once(NOW))["sent"] == 0
    data = (
        await client.get(f"/api/v1/emo/conversations/{cid}/messages", headers=auth["anna"])
    ).json()["items"]
    assert len(data) == 1 and data[0]["origin"] == "proactive" and data[0]["role"] == "assistant"


@pytest.mark.parametrize("hour", [7, 9, 19, 23])
async def test_allowed_hours(client, auth, sessions, config, hour):
    """Проверяет запрет отправки вне разрешённого времени пользователя."""
    await prepare(client, auth, sessions)
    worker = ProactiveMessagingEngine(config, sessions)
    assert (await worker.run_once(NOW.replace(hour=hour)))["sent"] == 0


async def test_custom_quiet_hours(client, auth, sessions, config):
    """Проверяет запрет отправки в личные тихие часы."""
    await prepare(client, auth, sessions)
    await client.patch(
        "/api/v1/emo/settings",
        headers=auth["anna"],
        json={"quiet_hours_start": "11:00:00", "quiet_hours_end": "13:00:00"},
    )
    assert (await ProactiveMessagingEngine(config, sessions).run_once(NOW))["sent"] == 0


async def test_recent_activity_suppresses(client, auth, sessions, config):
    """Проверяет подавление инициативного контакта после недавней активности."""
    cid = await prepare(client, auth, sessions)
    async with sessions() as s, s.begin():
        s.add(
            Message(
                user_id=DEMO_USERS["anna"],
                conversation_id=cid,
                role="user",
                origin="user_input",
                content="Привет",
                created_at=NOW - timedelta(hours=3),
            )
        )
    assert (await ProactiveMessagingEngine(config, sessions).run_once(NOW))["sent"] == 0


async def test_unread_and_two_unanswered_pause(client, auth, sessions, config):
    """Проверяет ожидание прочтения и автоматическую паузу после двух контактов без ответа."""
    cid = await prepare(client, auth, sessions)
    worker = ProactiveMessagingEngine(config, sessions)
    assert (await worker.run_once(NOW))["sent"] == 1
    assert (await worker.run_once(NOW + timedelta(days=8)))["sent"] == 0
    # Reading is different from replying: second contact can be read yet unanswered.
    await client.post(f"/api/v1/emo/conversations/{cid}/read", headers=auth["anna"])
    assert (await worker.run_once(NOW + timedelta(days=8, hours=1)))["sent"] == 1
    await worker.run_once(NOW + timedelta(days=16))
    async with sessions() as s:
        user = await s.get(UserSettings, DEMO_USERS["anna"])
        assert user.proactive_paused_until == NOW + timedelta(days=46)


async def test_safety_suppresses_and_no_ordinary_followups(client, auth, sessions, config):
    """Проверяет подавление обычных инициативных сообщений после срочного маршрута."""
    await prepare(client, auth, sessions)
    async with sessions() as s, s.begin():
        s.add(
            SafetyEvent(
                user_id=DEMO_USERS["anna"],
                risk_type="possible_danger",
                risk_route="urgent",
                action_taken="urgent_template",
                policy_version="1",
                created_at=NOW,
            )
        )
    assert (await ProactiveMessagingEngine(config, sessions).run_once(NOW))["sent"] == 0


async def test_priority_and_push_outbox(client, auth, sessions, config):
    """Проверяет приоритет согласованного контакта и создание push-записи outbox."""
    cid = await prepare(client, auth, sessions)
    await client.patch("/api/v1/emo/settings", headers=auth["anna"], json={"push_enabled": True})
    worker = ProactiveMessagingEngine(config, sessions)
    async with sessions() as s, s.begin():
        await worker.enqueue(
            s,
            user_id=DEMO_USERS["anna"],
            conversation_id=cid,
            job_type="agreed_followup",
            deduplication_key="test-followup",
            scheduled_for=NOW,
            details={"explicit_consent": True},
        )
    assert (await worker.run_once(NOW))["sent"] == 1
    async with sessions() as s:
        m = await s.scalar(select(Message).where(Message.origin == "proactive"))
        assert m.details["job_type"] == "agreed_followup"
    assert (await worker.run_once(NOW))["sent"] == 0


async def test_agreed_followup_is_not_delayed_by_the_chat_it_was_agreed_in(
    client, auth, sessions, config
):
    """Реплика до договорённости не откладывает согласованный контакт, реплика после — да."""
    cid = await prepare(client, auth, sessions)
    worker = ProactiveMessagingEngine(config, sessions)

    def reply(at):
        return Message(
            user_id=DEMO_USERS["anna"],
            conversation_id=cid,
            role="user",
            origin="user_input",
            content="Синтетическая реплика",
            created_at=at,
        )

    async with sessions() as s, s.begin():
        s.add(reply(NOW - timedelta(hours=3)))
        await worker.enqueue(
            s,
            user_id=DEMO_USERS["anna"],
            conversation_id=cid,
            job_type="agreed_followup",
            deduplication_key="agreed-after-chat",
            scheduled_for=NOW,
            created_at=NOW - timedelta(hours=2),
            details={"explicit_consent": True},
        )
    # Недельный вопрос по-прежнему подавлен недавней активностью; уходит только согласованный.
    assert (await worker.run_once(NOW))["sent"] == 1
    async with sessions() as s:
        sent = await s.scalar(select(Message).where(Message.origin == "proactive"))
        assert sent.details["job_type"] == "agreed_followup"


async def test_agreed_followup_waits_when_user_wrote_after_agreeing(client, auth, sessions, config):
    """Активность после постановки задания подавляет контакт по общему правилу."""
    cid = await prepare(client, auth, sessions)
    worker = ProactiveMessagingEngine(config, sessions)
    async with sessions() as s, s.begin():
        await worker.enqueue(
            s,
            user_id=DEMO_USERS["anna"],
            conversation_id=cid,
            job_type="agreed_followup",
            deduplication_key="agreed-before-chat",
            scheduled_for=NOW,
            created_at=NOW - timedelta(hours=5),
            details={"explicit_consent": True},
        )
        s.add(
            Message(
                user_id=DEMO_USERS["anna"],
                conversation_id=cid,
                role="user",
                origin="user_input",
                content="Синтетическая реплика",
                created_at=NOW - timedelta(hours=1),
            )
        )
    assert (await worker.run_once(NOW))["sent"] == 0


async def test_gap_and_rate_limits(client, auth, sessions, config):
    """Проверяет минимальный интервал и ограничения числа инициативных сообщений."""
    cid = await prepare(client, auth, sessions)
    worker = ProactiveMessagingEngine(config, sessions)
    async with sessions() as s, s.begin():
        user = await s.get(UserSettings, DEMO_USERS["anna"])
        for day in [2, 5]:
            s.add(
                Message(
                    user_id=user.user_id,
                    conversation_id=cid,
                    role="assistant",
                    origin="proactive",
                    content="test",
                    created_at=NOW - timedelta(days=day),
                    read_at=NOW - timedelta(days=1),
                )
            )
        # Reply after both contacts avoids unanswered pause but older than activity suppression.
        s.add(
            Message(
                user_id=user.user_id,
                conversation_id=cid,
                role="user",
                origin="user_input",
                content="test",
                created_at=NOW - timedelta(hours=30),
            )
        )
    assert (await worker.run_once(NOW))["sent"] == 0


def test_timezone_dst_and_changes(config):
    """Проверяет локальные часы с учётом DST и смены часового пояса."""
    worker = ProactiveMessagingEngine(config, None)
    user = UserSettings(
        timezone="America/New_York", quiet_hours_start=time(20), quiet_hours_end=time(9)
    )
    assert worker.allowed_time(user, datetime(2026, 3, 8, 14, tzinfo=UTC))  # 10 EDT
    assert not worker.allowed_time(user, datetime(2026, 3, 7, 14, tzinfo=UTC))  # 9 EST
    assert worker.allowed_time(user, datetime(2026, 11, 1, 15, tzinfo=UTC))  # 10 EST
    user.timezone = "Asia/Tokyo"
    assert not worker.allowed_time(user, datetime(2026, 11, 1, 15, tzinfo=UTC))
    user.timezone = "invalid"
    assert not worker.allowed_time(user, NOW)


async def test_notification_failure_never_duplicates_message(client, auth, sessions, config):
    """Проверяет повтор доставки push без дублирования сообщения в беседе."""
    cid = await prepare(client, auth, sessions)
    await client.patch("/api/v1/emo/settings", headers=auth["anna"], json={"push_enabled": True})
    worker = ProactiveMessagingEngine(config, sessions)
    await worker.run_once(NOW)

    class Broken:
        async def send(self, user_id, text, idempotency_key):
            """Проверяет общий текст push и имитирует сбой внешней доставки."""
            assert text == "У вас новое сообщение в приложении"
            raise RuntimeError("secret provider body")

    await dispatch_outbox(sessions, Broken(), scheduler=worker, now=NOW)
    await dispatch_outbox(sessions, Broken(), scheduler=worker, now=NOW)
    async with sessions() as s:
        row = await s.scalar(select(NotificationOutbox))
        assert row.attempts == 2 and row.last_error == "notification_provider_failed"
    assert (await worker.run_once(NOW))["sent"] == 0
    assert (
        len(
            (
                await client.get(f"/api/v1/emo/conversations/{cid}/messages", headers=auth["anna"])
            ).json()["items"]
        )
        == 1
    )


@pytest.fixture
async def pending_push(client, auth, sessions, config):
    cid = await prepare(client, auth, sessions)
    await client.patch("/api/v1/emo/settings", headers=auth["anna"], json={"push_enabled": True})
    scheduler = ProactiveMessagingEngine(config, sessions)
    assert (await scheduler.run_once(NOW))["sent"] == 1
    return cid, scheduler, AsyncMock()


@pytest.mark.parametrize("flag", ["proactive_enabled", "push_enabled"])
async def test_revocation_cancels_pending_push_even_if_reenabled_before_dispatch(
    client, auth, sessions, pending_push, flag
):
    _, scheduler, provider = pending_push
    for enabled in (False, True):
        response = await client.patch(
            "/api/v1/emo/settings", headers=auth["anna"], json={flag: enabled}
        )
        assert response.status_code == 200
    await dispatch_outbox(sessions, provider, scheduler=scheduler, now=NOW)
    provider.send.assert_not_awaited()
    async with sessions() as session:
        row = await session.scalar(select(NotificationOutbox))
        assert (row.status, row.attempts) == ("cancelled", 0)
        assert await session.get(Message, row.message_id) is not None


@pytest.mark.parametrize("flag", ["proactive_enabled", "push_enabled"])
async def test_dispatch_rechecks_current_consent_under_profile_lock(sessions, pending_push, flag):
    _, scheduler, provider = pending_push
    async with sessions() as session, session.begin():
        setattr(await session.get(UserSettings, DEMO_USERS["anna"]), flag, False)
    await dispatch_outbox(sessions, provider, scheduler=scheduler, now=NOW)
    provider.send.assert_not_awaited()
    async with sessions() as session:
        row = await session.scalar(select(NotificationOutbox))
        assert (row.status, row.attempts) == ("cancelled", 0)


async def test_user_can_disable_push_without_affecting_other_profiles(
    client, auth, sessions, pending_push
):
    _, scheduler, provider = pending_push
    await conversation(client, auth, user="maria")
    response = await client.patch(
        "/api/v1/emo/settings",
        headers=auth["maria"],
        json={"timezone": "UTC", "proactive_enabled": True, "push_enabled": True},
    )
    assert response.status_code == 200
    assert (await scheduler.run_once(NOW, only_user=DEMO_USERS["maria"]))["sent"] == 1
    response = await client.patch(
        "/api/v1/emo/settings", headers=auth["anna"], json={"push_enabled": False}
    )
    assert response.json()["proactive_enabled"] is True
    await dispatch_outbox(sessions, provider, scheduler=scheduler, now=NOW)
    provider.send.assert_awaited_once()
    assert provider.send.await_args.args[0] == DEMO_USERS["maria"]


@pytest.mark.parametrize("reason", ["worker_disabled", "pause", "quiet_hours", "outside_window"])
async def test_temporary_pause_defers_push_without_burning_retries(
    client, auth, sessions, pending_push, reason
):
    _, scheduler, provider = pending_push
    if reason == "worker_disabled":
        scheduler.settings.proactive_worker_enabled = False
    elif reason == "pause":
        await client.patch(
            "/api/v1/emo/settings",
            headers=auth["anna"],
            json={"proactive_paused_until": (NOW + timedelta(hours=1)).isoformat()},
        )
    elif reason == "quiet_hours":
        await client.patch(
            "/api/v1/emo/settings",
            headers=auth["anna"],
            json={"quiet_hours_start": "11:00:00", "quiet_hours_end": "13:00:00"},
        )
    blocked = NOW.replace(hour=19) if reason == "outside_window" else NOW
    await dispatch_outbox(sessions, provider, scheduler=scheduler, now=blocked)
    provider.send.assert_not_awaited()
    async with sessions() as session:
        row = await session.scalar(select(NotificationOutbox))
        assert (row.status, row.attempts) == ("pending", 0)
    scheduler.settings.proactive_worker_enabled = True
    for _ in range(2):
        await dispatch_outbox(
            sessions, provider, scheduler=scheduler, now=NOW + timedelta(days=1, hours=1)
        )
    provider.send.assert_awaited_once_with(DEMO_USERS["anna"], GENERIC_PUSH, str(row.message_id))


@pytest.mark.parametrize("reason", ["read", "urgent"])
async def test_outdated_push_is_cancelled(client, auth, sessions, pending_push, reason):
    cid, scheduler, provider = pending_push
    if reason == "read":
        await client.post(f"/api/v1/emo/conversations/{cid}/read", headers=auth["anna"])
    else:
        async with sessions() as session, session.begin():
            session.add(
                SafetyEvent(
                    user_id=DEMO_USERS["anna"],
                    risk_type="possible_danger",
                    risk_route="urgent",
                    action_taken="urgent_template",
                    policy_version="1",
                    created_at=NOW,
                )
            )
    await dispatch_outbox(sessions, provider, scheduler=scheduler, now=NOW)
    provider.send.assert_not_awaited()
    async with sessions() as session:
        row = await session.scalar(select(NotificationOutbox))
        assert (row.status, row.attempts) == ("cancelled", 0)
