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
from zoneinfo import ZoneInfoNotFoundError

from fastapi import Depends, FastAPI, Header, HTTPException, Request
from pydantic import BaseModel, ConfigDict, Field, StrictBool, StrictInt

from .calendar_view import displayed_positions, public_tasks, safety_summary
from . import consilium as cons
from .clinical import pregnancy_forms
from .model import Alert, PendingCheck
from .reasoning import ReasoningSignals, plan_reasoning
from .zone import ZoneAssessment
from .timeline_models import WeeklyTimeline


class Observation(BaseModel):
    concept: str
    value: Any = None
    unit: str | None = None
    observed_at: str
    source: str = "app"
    source_ref: str
    status: str = "final"
    metadata: dict[str, StrictBool] | None = None
    expected_facts_seq: StrictInt | None = Field(default=None, ge=0)


class EpisodeKey(BaseModel):
    model_config = ConfigDict(extra="forbid")
    sources: list[str]
    episodes: list[str] | None = None


class NewPregnancy(BaseModel):
    person_id: str
    tz: str = "Europe/Moscow"


class ConsiliumRequest(BaseModel):
    task: str = "обзор недели"
    question: str | None = None
    signals: ReasoningSignals | None = None


class ZoneRequest(BaseModel):
    signals: ReasoningSignals | None = None
    has_message: bool = False


class WeeklyState(WeeklyTimeline):
    facts_seq: int
    kb_version: str
    engine_version: str
    alerts: list[Alert]
    pending_checks: list[PendingCheck]
    safety_rules_loaded: bool
    safety_includes_draft: bool
    safety: dict
    safety_followups: list[Alert]


log = logging.getLogger("pregnancy_core.api")


def create_app(core, llm=None, api_keys: dict[str, list[str] | dict] | None = None) -> FastAPI:
    app = FastAPI(title="femfedora core", version=core.engine_version)
    if api_keys is None:
        log.warning("FEMCORE_API_KEYS не задан: API без авторизации, только для разработки")

    scopes = {key: EpisodeKey(sources=value) if isinstance(value, list) else EpisodeKey.model_validate(value)
              for key, value in (api_keys or {}).items()}

    def rights(request: Request, x_api_key: str | None = Header(default=None)) -> set[str]:
        if api_keys is None:
            return {"*"}
        scope = scopes.get(x_api_key)
        if scope is None:
            raise HTTPException(401, "нужен действующий X-Api-Key")
        if scope.episodes is not None and request.path_params.get("pid") not in scope.episodes:
            raise HTTPException(403, "сервисный ключ не имеет доступа к этому эпизоду")
        return set(scope.sources)

    def admin(r: set[str] = Depends(rights)) -> set[str]:
        if "*" not in r:
            raise HTTPException(403, "нужен административный ключ")
        return r
    def timeline_reader(r: set[str] = Depends(rights)) -> None:
        if not {"*", "doctor"} & r:
            raise HTTPException(403, "нужен клинический сервисный ключ")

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
        return {"ok": True, "engine": core.engine_version, "kb": core.kb.version,
                "calendar_clinical_activation": core.kb.timeline.get("clinical_activation_approved", False),
                "safety_rules_loaded": bool(core.kb.alerts)}

    @app.get("/v1/forms", dependencies=[Depends(rights)])
    def forms():
        return {"profile": "pregnancy", "forms": pregnancy_forms()}

    @app.post("/v1/pregnancies", status_code=201, dependencies=[Depends(rights)])
    def create(body: NewPregnancy):
        try:
            return {"id": core.create_pregnancy(body.person_id, body.tz)}
        except (ValueError, ZoneInfoNotFoundError):
            raise HTTPException(422, "tz: нужен часовой пояс IANA") from None

    @app.post("/v1/pregnancies/{pid}/observations")
    def ingest(pid: str, body: list[Observation], r: set[str] = Depends(rights)):
        forbidden = sorted({o.source for o in body if "*" not in r and o.source not in r})
        if forbidden:
            raise HTTPException(403, f"этот ключ не может писать от имени source: {forbidden}")
        return call(core.ingest, pid, [o.model_dump() for o in body])

    @app.get("/v1/pregnancies/{pid}/state", dependencies=[Depends(rights)])
    def state(pid: str):
        recorded = call(core.get_state, pid)
        public = recorded.model_dump(exclude={"timeline_v1_1": True, "meta": {"timeline_retry_at", "next_safety_check_at"}})
        public["risks"] = [r.model_dump() for r in recorded.visible_risks()]
        public["latest"] = {name: value for name, value in public["latest"].items() if not name.startswith("form.")}
        public["timeline"] = displayed_positions(recorded, core.kb)
        public["todo"] = [t.model_dump() for t in public_tasks(recorded, core.kb)]
        public["safety"] = safety_summary(recorded)
        for group in ("alerts", "safety_followups"):
            for alert in public[group]:
                alert.pop("evidence_revisions", None)
        return public

    @app.get("/v2/episodes/{pid}/state", dependencies=[Depends(timeline_reader)])
    def weekly_state(pid: str) -> WeeklyState:
        state = call(core.get_state, pid)
        calendar = state.timeline_v1_1
        if calendar is None:
            if state.meta.timeline_retry_at:
                raise HTTPException(503, {"code": "timeline_unavailable", "preview": True,
                                          "alerts": [a.model_dump() for a in state.alerts],
                                          "pending_checks": [p.model_dump() for p in state.pending_checks],
                                          "safety": safety_summary(state),
                                          "safety_followups": [a.model_dump() for a in state.safety_followups]})
            raise HTTPException(404, "спецификация таймлайна v1.1 отсутствует")
        return WeeklyState(**calendar.model_dump(), facts_seq=state.meta.facts_seq, kb_version=state.meta.kb_version,
                           engine_version=state.meta.engine_version, alerts=state.alerts, pending_checks=state.pending_checks,
                           safety_rules_loaded=bool(core.kb.alerts),
                           safety_includes_draft=any(r["status"] == "draft" for r in core.kb.alerts),
                           safety=safety_summary(state), safety_followups=state.safety_followups)

    @app.get("/v2/episodes/{pid}/timeline-events", dependencies=[Depends(timeline_reader)])
    def timeline_events(pid: str, after: int = 0):
        call(core.get_state, pid)
        return core.outbox(pid, after, preview=True)

    @app.get("/v1/pregnancies/{pid}/patient", dependencies=[Depends(rights)])
    def patient(pid: str):
        return call(core.get_patient_view, pid)

    @app.get("/v1/pregnancies/{pid}/context", dependencies=[Depends(rights)])
    def context(pid: str, view: str = "consilium"):
        if view not in ("consilium", "clinician"):
            raise HTTPException(422, "view: consilium или clinician")
        return call(core.get_context, pid, view)

    @app.get("/v1/pregnancies/{pid}/zone", dependencies=[Depends(rights)])
    def recorded_zone(pid: str) -> ZoneAssessment:
        return call(core.get_zone, pid)

    @app.post("/v1/pregnancies/{pid}/zone", dependencies=[Depends(rights)])
    def message_zone(pid: str, body: ZoneRequest) -> ZoneAssessment:
        return call(core.get_zone, pid, body.signals, body.has_message)

    @app.post("/v1/pregnancies/{pid}/evaluate/{component_id}", dependencies=[Depends(rights)])
    def evaluate(pid: str, component_id: str):
        component = call(core.evaluate, pid, component_id)
        if component.mode == "SHADOW":
            raise HTTPException(404, "компонент недоступен через API")
        return component.model_dump()

    @app.post("/v1/pregnancies/{pid}/consilium", dependencies=[Depends(rights)])
    def consilium(pid: str, body: ConsiliumRequest):
        ctx = call(core.get_context, pid, "consilium")
        experimental = core.kb.allow_draft and api_keys is None and llm is not None
        out = cons.run(ctx, llm if experimental else None, task=body.task, question=body.question,
                       last_hashes=last_hashes.get(pid) if experimental else None,
                       cache=answers if experimental else None, signals=body.signals)
        latest = call(core.get_context, pid, "consilium")
        if (latest["meta"]["facts_seq"], latest["context_hash"]) != (ctx["meta"]["facts_seq"], ctx["context_hash"]):
            if plan_reasoning(latest, body.signals, body.question).action == "urgent_template":
                return cons.run(latest, None, question=body.question, signals=body.signals)
            raise HTTPException(409, {"code": "clinical_state_changed", "facts_seq": latest["meta"]["facts_seq"]})
        if experimental:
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
