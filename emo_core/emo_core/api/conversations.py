import hashlib
from datetime import timedelta
from uuid import UUID

import anyio
from fastapi import APIRouter, Depends, HTTPException, Query, Request
from sqlalchemy import delete, select, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from emo_core.core.auth import current_user
from emo_core.core.consent import chat_consent
from emo_core.db import models as m
from emo_core.db.base import utcnow
from emo_core.db.models import Conversation, Message, PromptTrace
from emo_core.db.repositories import owned_conversation, public, tenant_read_session, tenant_session
from emo_core.providers.factory import providers
from emo_core.schemas.chat import ConversationCreate, MessageCreate
from emo_core.services.admission import capacity
from emo_core.services.chat_engine import ChatEngine
from emo_core.services.decision_report import describe_models
from emo_core.services.model_registry import ModelRegistry
from emo_core.services.prompt_trace import read_snapshot
from emo_core.services.safety_lexicon import assess

router = APIRouter()


def message_version(conversation_id, limit, offset, ids):
    return hashlib.sha256(
        f"{conversation_id}:{limit}:{offset}:".encode() + ",".join(str(mid) for mid in ids).encode()
    ).hexdigest()


@router.post("/conversations", status_code=201)
async def create(
    body: ConversationCreate,
    user_id: UUID = Depends(current_user),
    session: AsyncSession = Depends(tenant_session, scope="function"),
):
    """Создаёт беседу для владельца JWT и возвращает её сохранённые поля."""
    conversation = Conversation(user_id=user_id, **body.model_dump())
    session.add(conversation)
    await session.flush()
    return public(conversation)


@router.put("/conversations/{conversation_id}")
async def ensure_conversation(
    conversation_id: UUID,
    body: ConversationCreate,
    user_id: UUID = Depends(current_user),
    session: AsyncSession = Depends(tenant_session, scope="function"),
):
    """Идемпотентная привязка. UUID генерирует BFF до первого вызова."""
    if await session.get(m.RemovedConversation, (user_id, conversation_id)):
        raise HTTPException(410, "Беседа удалена")
    row = await session.scalar(
        select(Conversation).where(
            Conversation.user_id == user_id, Conversation.id == conversation_id
        )
    )
    if not row:
        row = Conversation(id=conversation_id, user_id=user_id, **body.model_dump())
        session.add(row)
        try:
            await session.flush()
        except IntegrityError:
            raise HTTPException(409, "Невозможно создать беседу") from None
    elif (row.title, row.pregnancy_id) != (body.title, body.pregnancy_id):
        raise HTTPException(409, "Изменились параметры беседы")
    return public(row)


@router.delete("/conversations/{conversation_id}", status_code=204)
async def purge_conversation(
    conversation_id: UUID,
    user_id: UUID = Depends(current_user),
    session: AsyncSession = Depends(tenant_session, scope="function"),
):
    if await session.get(m.RemovedConversation, (user_id, conversation_id)):
        return
    session.add(m.RemovedConversation(user_id=user_id, conversation_id=conversation_id))
    row = await session.scalar(
        select(Conversation).where(
            Conversation.user_id == user_id, Conversation.id == conversation_id
        )
    )
    if not row:
        return
    ids = select(Message.id).where(
        Message.user_id == user_id, Message.conversation_id == conversation_id
    )
    for model in (m.NotificationOutbox, m.SupportFeedback, m.SafetyEvent):
        await session.execute(
            delete(model).where(model.user_id == user_id, model.message_id.in_(ids))
        )
    # Сводка и извлечённые темы общие. Нельзя доказать отсутствие удалённого текста в них.
    await session.execute(delete(m.UserState).where(m.UserState.user_id == user_id))
    await session.execute(
        delete(m.Complaint).where(
            m.Complaint.user_id == user_id, m.Complaint.user_confirmed.is_(False)
        )
    )
    user = await session.get(m.UserSettings, user_id)
    user.ai_preferences = {k: v for k, v in user.ai_preferences.items() if k != "learned_names"}
    await session.delete(row)


@router.get("/conversations")
async def conversations(
    limit: int = Query(30, ge=1, le=100),
    offset: int = Query(0, ge=0),
    user_id: UUID = Depends(current_user),
    session: AsyncSession = Depends(tenant_read_session, scope="function"),
):
    """Возвращает страницу бесед владельца JWT, сначала недавно обновлённые."""
    rows = await session.scalars(
        select(Conversation)
        .where(Conversation.user_id == user_id)
        .order_by(Conversation.updated_at.desc(), Conversation.id)
        .offset(offset)
        .limit(limit)
    )
    return {"items": [public(r) for r in rows], "limit": limit, "offset": offset}


@router.get("/conversations/{conversation_id}/messages")
async def messages(
    conversation_id: UUID,
    limit: int = Query(50, ge=1, le=100),
    offset: int = Query(0, ge=0),
    known_version: str | None = Query(None, pattern=r"^[0-9a-f]{64}$"),
    user_id: UUID = Depends(current_user),
    session: AsyncSession = Depends(tenant_read_session, scope="function"),
):
    """Возвращает страницу сообщений собственной беседы в обратном порядке.

    items отсортированы от новых к старым; поле order равно newest_first.
    Перед чтением проверяется владелец беседы; чужой идентификатор даёт 404.
    """
    await owned_conversation(session, user_id, conversation_id)
    query = (
        select(Message)
        .where(Message.user_id == user_id, Message.conversation_id == conversation_id)
        .order_by(Message.created_at.desc(), Message.id.desc())
        .offset(offset)
        .limit(limit)
    )
    if known_version:
        ids = list((await session.scalars(query.with_only_columns(Message.id))).all())
        if message_version(conversation_id, limit, offset, ids) == known_version:
            return {
                "items": [],
                "unchanged": True,
                "version": known_version,
                "limit": limit,
                "offset": offset,
                "order": "newest_first",
            }
    rows = list((await session.scalars(query)).all())
    return {
        "items": [public(r) for r in rows],
        "limit": limit,
        "offset": offset,
        "order": "newest_first",
        "version": message_version(conversation_id, limit, offset, [row.id for row in rows]),
    }


@router.post("/conversations/{conversation_id}/messages", dependencies=[Depends(chat_consent)])
async def send(
    conversation_id: UUID,
    body: MessageCreate,
    request: Request,
    user_id: UUID = Depends(current_user),
):
    """Обрабатывает реплику с согласованным снимком общей конфигурации моделей.

    Снимок читается в короткой транзакции; ChatEngine сохраняет реплики
    и отчёт в своих транзакциях, освобождая соединение перед вызовом модели.
    client_message_id уникален для пользователя; смена текста или беседы
    при повторе этого ключа возвращает HTTP 409.
    """
    return await send_message(request, user_id, conversation_id, body)


async def send_message(request, user_id, conversation_id, body, *, voice_details=None):
    """Shared entry point. Only the audio adapter may supply trusted voice metadata."""
    if assess(body.content).route == "urgent":
        return await _send_message(
            request, user_id, conversation_id, body, voice_details=voice_details
        )
    async with capacity(
        request.app.state.chat_slots, "Подготовка ответа занята. Повторите через несколько секунд."
    ):
        return await _send_message(
            request, user_id, conversation_id, body, voice_details=voice_details
        )


async def _send_message(request, user_id, conversation_id, body, *, voice_details=None):
    sessions = request.app.state.sessions
    config = request.app.state.settings
    try:
        async with sessions() as session, session.begin():
            snapshot = await ModelRegistry(config).resolve(session)
    except HTTPException as error:
        if error.status_code not in (409, 503) or assess(body.content).route != "urgent":
            raise
        # Срочный шаблон не использует модели и не должен зависеть от их ключей.
        # В отчёте явно отмечаем отсутствие актуального снимка реестра.
        models = {**describe_models(config), "configuration_status": "unavailable"}
        return await ChatEngine(config, request.app.state.llm, request.app.state.jev, models).send(
            sessions, user_id, conversation_id, body, voice_details=voice_details
        )
    llm, jev = (
        providers(snapshot.settings)
        if snapshot.overridden
        else (request.app.state.llm, request.app.state.jev)
    )
    return await ChatEngine(snapshot.settings, llm, jev, snapshot.models).send(
        sessions, user_id, conversation_id, body, voice_details=voice_details
    )


@router.post("/conversations/{conversation_id}/read")
async def read(
    conversation_id: UUID,
    user_id: UUID = Depends(current_user),
    session: AsyncSession = Depends(tenant_session, scope="function"),
):
    """Отмечает временем UTC все непрочитанные ответы ассистента в собственной беседе."""
    await owned_conversation(session, user_id, conversation_id)
    await session.execute(
        update(Message)
        .where(
            Message.user_id == user_id,
            Message.conversation_id == conversation_id,
            Message.role == "assistant",
            Message.read_at.is_(None),
        )
        .values(read_at=utcnow())
    )
    return {"status": "read"}


@router.get("/conversations/{conversation_id}/messages/{message_id}/decision-report")
async def decision_report(
    conversation_id: UUID,
    message_id: UUID,
    user_id: UUID = Depends(current_user),
    session: AsyncSession = Depends(tenant_read_session, scope="function"),
):
    """Возвращает сохранённый отчёт обработки ответа ассистента владельцу беседы.

    Для чужой реплики, отсутствующей беседы и сообщения без отчёта возвращает
    HTTP 404. Исторические отчёты при чтении не вычисляются заново.
    """
    await owned_conversation(session, user_id, conversation_id)
    message = await session.scalar(
        select(Message).where(
            Message.user_id == user_id,
            Message.conversation_id == conversation_id,
            Message.id == message_id,
            Message.role == "assistant",
        )
    )
    if message is None or "decision_report" not in message.details:
        raise HTTPException(404, "Отчёт для этого сообщения отсутствует")
    return message.details["decision_report"]


@router.get("/conversations/{conversation_id}/messages/{message_id}/prompt")
async def prompt_snapshot(
    conversation_id: UUID,
    message_id: UUID,
    request: Request,
    user_id: UUID = Depends(current_user),
    session: AsyncSession = Depends(tenant_read_session, scope="function"),
):
    await owned_conversation(session, user_id, conversation_id)
    trace = await session.scalar(
        select(PromptTrace)
        .join(
            Message,
            (Message.id == PromptTrace.message_id) & (Message.user_id == PromptTrace.user_id),
        )
        .where(
            PromptTrace.user_id == user_id,
            Message.conversation_id == conversation_id,
            PromptTrace.message_id == message_id,
            PromptTrace.created_at
            >= utcnow()
            - timedelta(
                days=min(
                    request.app.state.settings.prompt_trace_retention_days,
                    request.app.state.settings.retention_days,
                )
            ),
            Message.role == "assistant",
        )
    )
    if trace is None:
        # Отчёт под ответом хранится дольше снимка: отличаем истёкший срок от отсутствия записи.
        message = await session.scalar(
            select(Message).where(
                Message.user_id == user_id,
                Message.conversation_id == conversation_id,
                Message.id == message_id,
                Message.role == "assistant",
            )
        )
        report = (message.details.get("decision_report") or {}) if message else {}
        if (report.get("prompt_trace") or {}).get("available"):
            raise HTTPException(404, "Снимок промпта удалён: срок его хранения истёк")
        raise HTTPException(404, "Снимок промпта для этого ответа не сохранён")
    try:
        return await anyio.to_thread.run_sync(read_snapshot, trace.compressed, trace.sha256)
    except (ValueError, UnicodeError):
        raise HTTPException(503, "Снимок промпта недоступен") from None
