import json
from datetime import timedelta
from unittest.mock import AsyncMock
from uuid import uuid4

import httpx
import jwt
import pytest
from cryptography.hazmat.primitives.asymmetric import rsa
from sqlalchemy import select

from emo_core.core.auth import DEMO_USERS
from emo_core.db.base import utcnow
from emo_core.db.models import Message

P = "/api/v1/emo"


async def test_tombstones(client, auth):
    url = f"{P}/conversations/{uuid4()}"
    a, b = auth["anna"], auth["maria"]
    for _ in range(2):
        result = await client.put(url, headers=a, json={})
        assert result.status_code == 200 and result.json()["user_id"] == str(DEMO_USERS["anna"])
    assert (await client.put(url, headers=b, json={})).status_code == 409
    assert (await client.delete(url, headers=b)).status_code == 204
    assert (await client.get(url + "/messages", headers=a)).status_code == 200
    for _ in range(2):
        assert (await client.delete(url, headers=a)).status_code == 204
    assert (await client.put(url, headers=a, json={})).status_code == 410
    for _ in range(2):
        assert (await client.delete(P + "/data", headers=a)).status_code == 200
    assert (await client.get(P + "/settings", headers=a)).status_code == 410


@pytest.mark.parametrize(
    ("stop", "repair"),
    [(step, False) for step in (1, 2, 3, 4, 5, None)] + [(step, True) for step in (5, 6, 7, None)],
)
async def test_revision_on_each_stage(client, app, auth, sessions, monkeypatch, stop, repair):
    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    jwk = json.loads(jwt.algorithms.RSAAlgorithm.to_jwk(key.public_key()))
    jwk.update(kid="bff", use="sig")
    config = app.state.settings
    config.jwt_jwks_url = "https://id.test/jwks"
    config.emo_consent_url = "https://id.test/consent"
    config.emo_consent_token = "a" * 36
    uid, sid = str(DEMO_USERS["anna"]), str(uuid4())
    claims = {
        "sub": uid,
        "iat": utcnow(),
        "exp": utcnow() + timedelta(seconds=90),
        "iss": config.jwt_issuer,
        "aud": config.jwt_audience,
        "emo_session": sid,
        "emo_channel": "text",
        "emo_revision": "a" * 64,
    }
    token = jwt.encode(claims, key, algorithm="RS256", headers={"kid": "bff"})
    original = httpx.AsyncClient
    calls = []

    def handler(request):
        if request.url.path == "/jwks":
            return httpx.Response(200, json={"keys": [jwk]})
        assert request.headers["authorization"] == "Bearer " + config.emo_consent_token
        assert json.loads(request.content) == {
            "userId": uid,
            "sessionId": sid,
            "channel": "text",
            "revision": "a" * 64,
        }
        calls.append(request.url.path)
        return httpx.Response(200, json={"allowed": len(calls) != stop})

    monkeypatch.setattr(
        httpx, "AsyncClient", lambda **kw: original(transport=httpx.MockTransport(handler), **kw)
    )
    url = f"{P}/conversations/{uuid4()}"
    headers = {"Authorization": f"Bearer {token}"}
    assert (await client.put(url, headers=headers, json={})).status_code == 200
    body = {"content": "Сегодня я устала и хочу поговорить.", "client_message_id": str(uuid4())}
    assert (
        await client.post(url + "/messages", headers=auth["anna"], json=body)
    ).status_code == 403
    if repair:
        app.state.llm.generate = AsyncMock(
            side_effect=[
                "У вас депрессия, я ставлю диагноз.",
                "Я рядом. Что помогло бы сейчас почувствовать поддержку?",
            ]
        )
    response = await client.post(url + "/messages", headers=headers, json=body)
    assert response.status_code == (403 if stop else 200)
    assert len(calls) == (stop or (7 if repair else 5))
    if repair:
        assert app.state.llm.generate.await_count == (1 if stop == 5 else 2)
    async with sessions() as session:
        saved = await session.scalar(select(Message).where(Message.role == "assistant"))
        assert (saved is None) == bool(stop)
