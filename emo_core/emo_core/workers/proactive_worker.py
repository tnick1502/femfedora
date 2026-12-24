import asyncio
import logging
from datetime import timedelta

from sqlalchemy import select

from emo_core.core.config import get_settings
from emo_core.core.logging import configure_logging
from emo_core.db.base import utcnow
from emo_core.db.models import Message, NotificationOutbox, SafetyEvent, UserSettings
from emo_core.db.session import Session, engine
from emo_core.providers.notification_provider import GENERIC_PUSH, InAppOnlyProvider
from emo_core.services.policies import require_approved_safety
from emo_core.services.proactive_engine import ProactiveMessagingEngine
from emo_core.services.retention import prune


async def dispatch_outbox(sessions, provider, *, scheduler=None, now=None):
    """Обрабатывает ожидающие push-уведомления с блокировкой профиля и записей outbox.

    Отзыв согласия отменяет доставку. Пауза и тихие часы откладывают её без
    расхода попытки. После прочтения сообщения или срочного обращения уведомление
    теряет актуальность. Провайдер получает общий текст и message_id как ключ повтора.
    """
    scheduler = scheduler or ProactiveMessagingEngine(get_settings(), sessions)
    if not scheduler.settings.proactive_worker_enabled:
        return
    async with sessions() as session:
        users = list(
            (
                await session.scalars(
                    select(NotificationOutbox.user_id)
                    .where(NotificationOutbox.status == "pending", NotificationOutbox.attempts < 5)
                    .distinct()
                )
            ).all()
        )
    for user_id in users:
        async with sessions() as session, session.begin():
            # Same lock order as chat, deletion and proactive delivery.
            user = await session.scalar(
                select(UserSettings)
                .where(UserSettings.user_id == user_id)
                .with_for_update(skip_locked=True)
            )
            if user is None:
                continue
            entries = list(
                (
                    await session.scalars(
                        select(NotificationOutbox)
                        .where(
                            NotificationOutbox.user_id == user_id,
                            NotificationOutbox.status == "pending",
                            NotificationOutbox.attempts < 5,
                        )
                        .with_for_update(skip_locked=True)
                        .limit(50)
                    )
                ).all()
            )
            if not entries:
                continue
            if user.deleted_at or not user.proactive_enabled or not user.push_enabled:
                for entry in entries:
                    entry.status, entry.last_error = "cancelled", "consent_disabled"
                continue
            current = now or utcnow()
            if user.proactive_paused_until and user.proactive_paused_until > current:
                continue
            if not scheduler.allowed_time(user, current):
                continue
            urgent = await session.scalar(
                select(SafetyEvent.id)
                .where(
                    SafetyEvent.user_id == user_id,
                    SafetyEvent.risk_route == "urgent",
                    SafetyEvent.created_at
                    >= current - timedelta(days=scheduler.urgent_cooldown_days),
                )
                .limit(1)
            )
            if urgent:
                for entry in entries:
                    entry.status, entry.last_error = "cancelled", "recent_urgent_route"
                continue
            unread = set(
                await session.scalars(
                    select(Message.id).where(
                        Message.user_id == user_id,
                        Message.id.in_([entry.message_id for entry in entries]),
                        Message.origin == "proactive",
                        Message.delivery_status == "delivered",
                        Message.read_at.is_(None),
                    )
                )
            )
            for entry in entries:
                if entry.message_id not in unread:
                    entry.status, entry.last_error = "cancelled", "message_not_pending"
                    continue
                entry.attempts += 1
                if isinstance(provider, InAppOnlyProvider):
                    entry.status = "not_configured"
                    continue
                try:
                    await provider.send(entry.user_id, GENERIC_PUSH, str(entry.message_id))
                    entry.status, entry.last_error = "sent", None
                except Exception:
                    entry.last_error = "notification_provider_failed"
                    if entry.attempts >= 5:
                        entry.status = "failed"


async def main():
    """Запускает периодический цикл планировщика и доставки outbox.

    Интервал задаёт proactive_poll_seconds. Ошибка цикла записывается без
    пользовательских данных; при выходе освобождает пул БД.
    """
    settings = get_settings()
    require_approved_safety(settings)
    configure_logging(settings.log_level)
    scheduler = ProactiveMessagingEngine(settings, Session)
    next_prune = 0
    try:
        while True:
            if asyncio.get_running_loop().time() >= next_prune:
                try:
                    await prune(
                        Session,
                        settings.retention_days,
                        prompt_days=settings.prompt_trace_retention_days,
                    )
                    next_prune = asyncio.get_running_loop().time() + 86400
                except Exception:
                    logging.getLogger(__name__).error("retention_cycle_failed")
            try:
                await scheduler.run_once()
                await dispatch_outbox(Session, InAppOnlyProvider(), scheduler=scheduler)
            except Exception:
                logging.getLogger(__name__).error("worker_cycle_failed")
            await asyncio.sleep(settings.proactive_poll_seconds)
    finally:
        await engine.dispose()


if __name__ == "__main__":
    asyncio.run(main())
