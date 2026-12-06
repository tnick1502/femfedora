"""HTTP API.

    FEMCORE_DB=sqlite:///core.db FEMCORE_KB=knowledge FEMCORE_ALLOW_DRAFT=1 \\
    FEMCORE_API_KEYS='{"app-secret": ["app"], "lab-secret": ["lab"], "admin-secret": ["*"]}' \\
    FEMCORE_LLM_URL=http://localhost:11434/v1 FEMCORE_LLM_MODEL=qwen2.5 uvicorn pregnancy_core.api:app

Ключ (заголовок X-Api-Key) определяет, от имени каких source можно писать факты: приложение не может
записать «анализ из лаборатории». "*" — всё, включая /v1/tick. Без FEMCORE_API_KEYS ядро стартует только в режиме разработки.
Ключи — сервисные (бэкенд приложения, интеграция лаборатории, кабинет врача): ядро стоит во внутренней
сети, а какая пациентка какую беременность видит, решает бэкенд приложения.
"""

from __future__ import annotations

import json
import logging
import os
from typing import Any

from fastapi import Depends, FastAPI, Header, HTTPException
from pydantic import BaseModel

from . import consilium as cons
from .clinical import pregnancy_forms
from .reasoning import ReasoningSignals, plan_reasoning


class Observation(BaseModel):
    concept: str
    value: Any = None
    unit: str | None = None
    observed_at: str
    source: str = "app"
    source_ref: str
    status: str = "final"


class NewPregnancy(BaseModel):
    person_id: str
    tz: str = "Europe/Moscow"


class ConsiliumRequest(BaseModel):
    task: str = "обзор недели"
    question: str | None = None
    signals: ReasoningSignals | None = None


log = logging.getLogger("pregnancy_core.api")


def create_app(core, llm=None, api_keys: dict[str, list[str]] | None = None) -> FastAPI:
    app = FastAPI(title="femfedora core", version=core.engine_version)
    if api_keys is None:
        log.warning("FEMCORE_API_KEYS не задан: API без авторизации, только для разработки")

    def rights(x_api_key: str | None = Header(default=None)) -> set[str]:
        if api_keys is None:
            return {"*"}
        if x_api_key not in api_keys:
            raise HTTPException(401, "нужен действующий X-Api-Key")
        return set(api_keys[x_api_key])

    def admin(r: set[str] = Depends(rights)) -> set[str]:
        if "*" not in r:
            raise HTTPException(403, "нужен административный ключ")
        return r
    answers: dict = {}          # кэш ответов консилиума в памяти процесса; для нескольких воркеров — Redis/таблица
    last_hashes: dict = {}

    def call(fn, *args):
        try:
            return fn(*args)
        except KeyError as e:
            raise HTTPException(404, f"не найдено: {e}") from None

    @app.get("/healthz")
    def health():
        core.db.q("SELECT 1")
        return {"ok": True, "engine": core.engine_version, "kb": core.kb.version}

    @app.get("/v1/forms", dependencies=[Depends(rights)])
    def forms():
        return {"profile": "pregnancy", "forms": pregnancy_forms()}

    @app.post("/v1/pregnancies", status_code=201, dependencies=[Depends(rights)])
    def create(body: NewPregnancy):
        return {"id": core.create_pregnancy(body.person_id, body.tz)}

    @app.post("/v1/pregnancies/{pid}/observations")
    def ingest(pid: str, body: list[Observation], r: set[str] = Depends(rights)):
        forbidden = sorted({o.source for o in body if "*" not in r and o.source not in r})
        if forbidden:
            raise HTTPException(403, f"этот ключ не может писать от имени source: {forbidden}")
        return call(core.ingest, pid, [o.model_dump() for o in body])

    @app.get("/v1/pregnancies/{pid}/state", dependencies=[Depends(rights)])
    def state(pid: str):
        return call(core.get_state, pid).model_dump()

    @app.get("/v1/pregnancies/{pid}/patient", dependencies=[Depends(rights)])
    def patient(pid: str):
        return call(core.get_patient_view, pid)

    @app.get("/v1/pregnancies/{pid}/context", dependencies=[Depends(rights)])
    def context(pid: str, view: str = "consilium"):
        if view not in ("consilium", "clinician"):
            raise HTTPException(422, "view: consilium или clinician")
        return call(core.get_context, pid, view)

    @app.post("/v1/pregnancies/{pid}/evaluate/{component_id}", dependencies=[Depends(rights)])
    def evaluate(pid: str, component_id: str):
        return call(core.evaluate, pid, component_id).model_dump()

    @app.post("/v1/pregnancies/{pid}/consilium", dependencies=[Depends(rights)])
    def consilium(pid: str, body: ConsiliumRequest):
        ctx = call(core.get_context, pid, "consilium")
        if llm is None and plan_reasoning(ctx, body.signals, body.question).action != "urgent_template":
            raise HTTPException(501, "LLM не настроен: задайте FEMCORE_LLM_URL и FEMCORE_LLM_MODEL")
        out = cons.run(ctx, llm, task=body.task, question=body.question, last_hashes=last_hashes.get(pid),
                       cache=answers, signals=body.signals)
        last_hashes[pid] = out["section_hashes"]
        return out

    @app.get("/v1/pregnancies/{pid}/outbox", dependencies=[Depends(rights)])
    def outbox(pid: str, after: int = 0):
        return call(core.outbox, pid, after)

    @app.post("/v1/tick", dependencies=[Depends(admin)])  # cron раз в час
    def tick():
        return {"rebuilt": core.tick()}

    return app


def _from_env():
    logging.basicConfig(level=os.environ.get("FEMCORE_LOG_LEVEL", "INFO"),
                        format="%(asctime)s %(levelname)s %(name)s %(message)s")
    if not os.environ.get("FEMCORE_DB"):
        return FastAPI(title="задайте FEMCORE_DB и FEMCORE_KB")
    from . import Core, default_components, load_kb
    dev = os.environ.get("FEMCORE_ALLOW_DRAFT") == "1"
    keys = os.environ.get("FEMCORE_API_KEYS")
    if not keys and not dev:
        raise RuntimeError("FEMCORE_API_KEYS обязателен вне режима разработки (FEMCORE_ALLOW_DRAFT=1)")
    kb = load_kb(os.environ.get("FEMCORE_KB", "knowledge"), allow_draft=dev)
    llm = None
    if os.environ.get("FEMCORE_LLM_URL"):
        llm = cons.OpenAICompatible(os.environ["FEMCORE_LLM_URL"], os.environ.get("FEMCORE_LLM_MODEL", "default"),
                                    os.environ.get("FEMCORE_LLM_KEY"))
    return create_app(Core(os.environ["FEMCORE_DB"], kb, default_components(kb)), llm, json.loads(keys) if keys else None)


app = _from_env()
