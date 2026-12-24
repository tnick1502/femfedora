"""Действительность разрешения проверяется для каждого этапа без кэша."""

import re
from contextvars import ContextVar
from uuid import UUID

import httpx
from fastapi import Depends, HTTPException, Request

from emo_core.core.auth import current_user

_active = ContextVar("emo_consent", default=None)


def guarded() -> bool:
    return _active.get() is not None


async def checkpoint() -> None:
    check = _active.get()
    if check:
        await check()


async def _verify(settings, body):
    try:
        async with httpx.AsyncClient(timeout=3, follow_redirects=False, trust_env=False) as client:
            response = await client.post(
                settings.emo_consent_url,
                headers={"Authorization": f"Bearer {settings.emo_consent_token}"},
                json=body,
            )
        if response.status_code == 200 and response.json().get("allowed") is True:
            return
    except (httpx.HTTPError, ValueError, AttributeError):
        pass
    raise HTTPException(403, "Не подтверждено действующее согласие")


async def chat_consent(request: Request, user_id: UUID = Depends(current_user)):
    settings = request.app.state.settings
    if not settings.emo_consent_url:
        if settings.app_env == "production":
            raise HTTPException(503, "Не настроена проверка согласия")
        yield
        return
    claims = getattr(request.state, "verified_claims", {})
    channel = "voice" if request.url.path.endswith("/voice-messages") else "text"
    revision = claims.get("emo_revision")
    if (
        not isinstance(revision, str)
        or not re.fullmatch("[0-9a-f]{64}", revision)
        or claims.get("emo_channel") != channel
    ):
        raise HTTPException(403, "Требуется ревизия согласия для этого канала")
    try:
        session_id = UUID(str(claims.get("emo_session")))
    except ValueError:
        raise HTTPException(403, "Требуется сессия приложения") from None
    body = {
        "userId": str(user_id),
        "sessionId": str(session_id),
        "revision": revision,
        "channel": channel,
    }
    token = _active.set(lambda: _verify(settings, body))
    try:
        await checkpoint()
        yield
    finally:
        _active.reset(token)
