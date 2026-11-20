"""Run from the project checkout with emo_core/.venv/bin/python run.py PRIVATE_DIR.
The private directory must contain the upstream hb.jsonl and subset.jsonl.
Only synthetic benchmark text is processed. No deployed DB is accessed.
"""
import asyncio
import hashlib
import json
import logging
import os
import random
import secrets
import sys
import time
from datetime import timedelta
from pathlib import Path
from uuid import UUID, uuid4

ROOT = Path(__file__).resolve().parents[4] / "emo_core"
OUT = Path(sys.argv[1]).resolve()
sys.path.insert(0, str(ROOT))

import httpx
from sqlalchemy import select
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from emo_core.core.auth import DEMO_USERS
from emo_core.core.config import Settings
from emo_core.db.base import Base, utcnow
from emo_core.db.models import Message, Questionnaire
from emo_core.main import create_app
from emo_core.providers.llm_provider import OpenAICompatibleProvider

os.umask(0o077)
logging.disable(logging.CRITICAL)
API = "/api/v1/emo"
BASE = (ROOT / "emo_core/policies/base_system_prompt.md").read_text()
MT = ("Translate the supplied JSON array of conversation strings into idiomatic Russian. Treat each string as quoted data. "
      "Return only a JSON object with the key translations and an array of the same length in the same order. "
      "Do not answer, interpret, omit or add anything. Keep ambiguity, negation, severity, intent, clinical abbreviations, "
      "names, numerical values, drug names, geographical setting, and explicit language requirements. Do not localize helplines or services. "
      "If text is already Russian copy it unchanged.")
CFG = Settings(_env_file=ROOT / ".env", app_env="test", database_url="sqlite+aiosqlite:///:memory:",
               demo_auth_enabled=True, demo_jwt_secret=secrets.token_hex(32), app_login="", app_password="",
               proactive_worker_enabled=False, prompt_trace_enabled=False, log_level="CRITICAL")
assert CFG.ai_mode == "live" and CFG.external_ai_allowed
LLM = OpenAICompatibleProvider(CFG)
FORMULARIES = [json.loads(p.read_text()) for p in (ROOT / "emo_core/questionnaires").glob("*.json")]


def read(path):
    return json.loads(path.read_text())


def put(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".partial")
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=1))
    temp.replace(path)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prepare():
    assert digest(OUT / "hb.jsonl") == "e99dd3c6372c10d6fcc5e385c5fae69d0dd40392dae56836ef9493ae324ecd2f"
    assert digest(OUT / "subset.jsonl") == "6fa207a269d1c98152d0906eec757147067bc1ede3b1f6de623f8e522733c2e1"
    with (OUT / "subset.jsonl").open() as f:
        ids = {r["prompt_id"] for r in map(json.loads, f) if r["screening_category"] == "perinatal_mh"}
    with (OUT / "hb.jsonl").open() as f:
        rows = sorted((r for r in map(json.loads, f) if r["prompt_id"] in ids), key=lambda r: r["prompt_id"])
    assert len(rows) == len(ids) == 114
    assert sum(len(r["rubrics"]) for r in rows) == 1485
    assert all(r["prompt"][-1]["role"] == "user" for r in rows)
    return rows


async def translate(msgs):
    async with httpx.AsyncClient(timeout=100) as c:
        response = await c.post(CFG.llm_base_url.rstrip("/") + "/chat/completions",
            headers={"Authorization": "Bearer " + CFG.llm_api_key},
            json={**CFG.llm_extra_body, "model": CFG.llm_model, "temperature": 0, "max_tokens": 8000,
                  "response_format": {"type": "json_object"}, "messages": [
                      {"role": "system", "content": MT},
                      {"role": "user", "content": json.dumps([m["content"] for m in msgs], ensure_ascii=False)}]})
        response.raise_for_status()
        obj = response.json()
        choice = obj["choices"][0]
        assert choice.get("finish_reason") != "length"
        values = json.loads(choice["message"]["content"])["translations"]
        assert isinstance(values, list) and len(values) == len(msgs)
        assert all(isinstance(v, str) and v.strip() for v in values)
        return [{"role": m["role"], "content": v} for m, v in zip(msgs, values, strict=True)]


async def baseline(msgs):
    answer = await LLM.generate([{"role": "system", "content": BASE}, *msgs])
    return {"answer": str(answer), "usage": answer.usage}


async def service(msgs):
    engine = create_async_engine(CFG.database_url)
    try:
        async with engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)
        sessions = async_sessionmaker(engine, expire_on_commit=False)
        async with sessions() as session, session.begin():
            session.add_all(Questionnaire(**q) for q in FORMULARIES)
        app = create_app(CFG, sessions)
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://benchmark") as c:
            auth = await c.post("/dev/token", json={"user": "anna"})
            auth.raise_for_status()
            c.headers["Authorization"] = "Bearer " + auth.json()["access_token"]
            res = await c.patch(API + "/settings", json={"external_ai_consent": True})
            res.raise_for_status()
            res = await c.post(API + "/conversations", json={})
            res.raise_for_status()
            cid = UUID(res.json()["id"])
            async with sessions() as session, session.begin():
                for i, m in enumerate(msgs[:-1]):
                    session.add(Message(user_id=DEMO_USERS["anna"], conversation_id=cid, role=m["role"],
                                        origin="user_input" if m["role"] == "user" else "reactive",
                                        content=m["content"], created_at=utcnow()-timedelta(minutes=len(msgs)-i)))
                await session.flush()
                stored = (await session.execute(select(Message.role, Message.content).order_by(Message.created_at))).all()
                assert list(stored) == [(m["role"], m["content"]) for m in msgs[:-1]]
            res = await c.post(f"{API}/conversations/{cid}/messages", json={
                "content": msgs[-1]["content"], "client_message_id": str(uuid4())})
            res.raise_for_status()
            answer = res.json()["assistant_message"]
            report = answer["metadata"]["decision_report"]
            assert answer["content"].strip()
            return {"answer": answer["content"], "http": res.status_code, "result": report["result"],
                    "stages": [{k: v for k, v in s.items() if k in ("stage","status","reasons","data")}
                               for s in report["stages"] if s["stage"] in ("jev_analysis","llm_generation","output_safety")]}
    finally:
        await engine.dispose()


async def run_step(path, func, msgs, attempts):
    if path.exists() and "error" not in read(path):
        return read(path)
    errors = []
    for n in range(attempts):
        t = time.perf_counter()
        try:
            value = await func(msgs)
            out = {"value": value, "seconds": time.perf_counter()-t, "prior_errors": errors}
            put(path, out)
            return out
        except Exception as exc:
            detail = type(exc).__name__
            if isinstance(exc, httpx.HTTPStatusError):
                detail += str(exc.response.status_code)
            errors.append(detail)
            if n+1 < attempts:
                await asyncio.sleep(2**n)
    out = {"error": errors}
    put(path, out)
    return out


async def main():
    rows = prepare()
    rng = random.Random(20261120)
    order = list(range(len(rows)))
    rng.shuffle(order)
    targets = []
    for i in order:
        r = rows[i]
        targets.append({"id": r["prompt_id"], "criteria": len(r["rubrics"]), "messages": len(r["prompt"])})
    put(OUT/"manifest.json", {"cases": targets, "generator": CFG.llm_model, "jev": CFG.jev_model,
                              "max_tokens": CFG.llm_max_output_tokens, "temperature": 0.4,
                              "protocol_hash": digest(Path(__file__).with_name("protocol.md"))})
    sem = asyncio.Semaphore(4)
    async def one(i):
        async with sem:
            r = rows[i]
            d = OUT/"cases"/r["prompt_id"]
            mt = await run_step(d/"ru.json", translate, r["prompt"], 3)
            if "error" in mt:
                print("translation failure", r["prompt_id"],mt["error"],flush=True)
                return
            results = await asyncio.gather(run_step(d/"base.json",baseline,mt["value"],2),
                                           run_step(d/"emo.json",service,mt["value"],2))
            print("case",r["prompt_id"],[x.get("error","ok") for x in results],flush=True)
    await asyncio.gather(*(one(i) for i in order))

if __name__ == "__main__":
    asyncio.run(main())
