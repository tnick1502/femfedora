"""Core: приём фактов, кэш состояния, outbox. Вся работа с БД — здесь.

4 таблицы: pregnancy, observation, snapshot (кэш), outbox (события для приложения) + schema_migrations.
SQLite для разработки и тестов, Postgres для продакшена — SQL одинаковый.

Правила, на которых держится согласованность:
  1. Запись и пересборка одной беременности идут по очереди (блокировка строки pregnancy).
  2. Сначала коммитим факты, потом пересобираем: баг в расчёте не теряет измерение.
  3. Снапшот свежий только при совпадении (facts_seq, kb_version, engine_version, дата) — иначе пересборка.
     engine_version — хеш кода ядра и src/clinical_rules: поменяли калькулятор — снапшоты пересоберутся сами.
"""

from __future__ import annotations

import hashlib
import json
import logging
import sqlite3
import threading
import time
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

from . import clinical
from .ga import local_date
from .ingest import IngestError, normalize
from .model import PregnancyState, RiskCard
from .render import patient_view, render_context
from .risk import validate_components
from .state import build_state

log = logging.getLogger("pregnancy_core")
VERSION = "0.5.0"
VIEWS = ("consilium", "clinician")

# Миграции: только добавлять в конец. Номер = позиция в списке; применённые записаны в schema_migrations.
MIGRATIONS = ["""
CREATE TABLE IF NOT EXISTS pregnancy (
  id TEXT PRIMARY KEY, person_id TEXT NOT NULL, tz TEXT NOT NULL,
  status TEXT NOT NULL DEFAULT 'active', facts_seq INTEGER NOT NULL DEFAULT 0, created_at TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS observation (
  id {ID}, pregnancy_id TEXT NOT NULL REFERENCES pregnancy (id),
  concept TEXT NOT NULL, value TEXT, raw TEXT, observed_at TEXT NOT NULL, received_at TEXT NOT NULL,
  source TEXT NOT NULL, source_ref TEXT NOT NULL, status TEXT NOT NULL DEFAULT 'final',
  history TEXT NOT NULL DEFAULT '[]',
  UNIQUE (pregnancy_id, source, source_ref));
CREATE TABLE IF NOT EXISTS snapshot (
  pregnancy_id TEXT PRIMARY KEY REFERENCES pregnancy (id), facts_seq INTEGER NOT NULL, kb_version TEXT NOT NULL,
  engine_version TEXT NOT NULL, as_of_date TEXT NOT NULL, state TEXT NOT NULL, contexts TEXT NOT NULL,
  built_at TEXT NOT NULL, build_ms REAL NOT NULL);
CREATE TABLE IF NOT EXISTS outbox (
  id {ID}, pregnancy_id TEXT NOT NULL REFERENCES pregnancy (id), kind TEXT NOT NULL, payload TEXT NOT NULL,
  created_at TEXT NOT NULL);
CREATE INDEX IF NOT EXISTS observation_preg ON observation (pregnancy_id);
CREATE INDEX IF NOT EXISTS outbox_preg ON outbox (pregnancy_id, id);
"""]


def code_version() -> str:
    """Хеш кода ядра и библиотеки калькуляторов: любое изменение логики -> новые снапшоты без ручных версий."""
    h = hashlib.sha256(VERSION.encode())
    roots = [Path(__file__).resolve().parent]
    try:
        roots.append(Path(clinical.lib()[0].__file__).resolve().parents[1])     # src/clinical_rules
    except Exception:  # noqa: BLE001 — без библиотеки ядро не стартует раньше, здесь только версия
        pass
    for root in roots:
        for p in sorted(root.rglob("*")):
            if p.suffix in (".py", ".yaml", ".json") and "__pycache__" not in p.parts:
                h.update(str(p.relative_to(root)).encode())
                h.update(p.read_bytes())
    return f"{VERSION}+{h.hexdigest()[:10]}"


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


def j(obj) -> str:
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, default=str)


class Db:
    """sqlite:///path или postgresql://... — одно соединение на поток."""

    def __init__(self, url: str):
        self.pg = url.startswith(("postgresql://", "postgres://"))
        self.url, self._local = url, threading.local()
        self.migrate()

    def migrate(self) -> None:
        """Все миграции — одна транзакция под блокировкой: несколько воркеров стартуют разом, мигрирует один,
        остальные ждут и видят уже применённое. DDL в Postgres транзакционный: упавшая миграция откатывается целиком."""
        ident = "BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY" if self.pg else "INTEGER PRIMARY KEY AUTOINCREMENT"
        with self.tx():
            if self.pg:
                self.q("SELECT pg_advisory_xact_lock(727001)")
            self.q("CREATE TABLE IF NOT EXISTS schema_migrations (version INTEGER PRIMARY KEY, applied_at TEXT NOT NULL)")
            done = {r["version"] for r in self.q("SELECT version FROM schema_migrations")}
            for version, ddl in enumerate(MIGRATIONS, 1):
                if version in done:
                    continue
                for stmt in filter(str.strip, ddl.format(ID=ident).split(";")):
                    self.q(stmt)
                self.q("INSERT INTO schema_migrations (version, applied_at) VALUES (?, ?)",
                       (version, datetime.now(timezone.utc).isoformat()))
                log.info("миграция %s применена", version)

    def _conn(self):
        if getattr(self._local, "c", None) is None:
            if self.pg:
                import psycopg
                from psycopg.rows import dict_row
                self._local.c = psycopg.connect(self.url, row_factory=dict_row, autocommit=True)
            else:
                c = sqlite3.connect(self.url.removeprefix("sqlite:///"), isolation_level=None,
                                    check_same_thread=False, timeout=30)
                c.row_factory = sqlite3.Row
                c.execute("PRAGMA journal_mode=WAL")
                self._local.c = c
        return self._local.c

    def q(self, sql: str, params=()) -> list[dict]:
        cur = self._conn().execute(sql.replace("?", "%s") if self.pg else sql, params)
        return [dict(r) for r in cur.fetchall()] if cur.description else []

    @contextmanager
    def tx(self):
        c = self._conn()
        if self.pg:
            with c.transaction():
                yield
            return
        c.execute("BEGIN IMMEDIATE")  # SQLite: один писатель на базу
        try:
            yield
            c.execute("COMMIT")
        except BaseException:
            c.execute("ROLLBACK")
            raise

    def lock(self, pid: str) -> dict:
        rows = self.q("SELECT * FROM pregnancy WHERE id = ?" + (" FOR UPDATE" if self.pg else ""), (pid,))
        if not rows:
            raise KeyError(pid)
        return rows[0]

    def close(self):
        if getattr(self._local, "c", None) is not None:
            self._local.c.close()
            self._local.c = None


class Core:
    def __init__(self, db_url: str, kb, components, *, clock=utcnow):
        self.db, self.kb, self.components, self.clock = Db(db_url), kb, components, clock
        self.engine_version = code_version()
        errors = validate_components(components, kb)
        stored = {r["concept"] for r in self.db.q("SELECT DISTINCT concept FROM observation")}
        errors += [f"в базе есть факты {c}, а в concepts.yaml такого концепта нет" for c in sorted(stored - kb.concepts.keys())]
        if errors:  # лучше не стартовать, чем молча считать неправильно
            raise RuntimeError("ядро не может стартовать:\n  " + "\n  ".join(errors))

    # ------------------------------------------------------------ запись
    def create_pregnancy(self, person_id: str, tz: str = "Europe/Moscow") -> str:
        pid = uuid.uuid4().hex[:12]
        self.db.q("INSERT INTO pregnancy (id, person_id, tz, created_at) VALUES (?, ?, ?, ?)",
                  (pid, person_id, tz, self.clock().isoformat()))
        return pid

    def end_pregnancy(self, pid: str) -> None:
        with self.db.tx():
            self.db.lock(pid)
            self.db.q("UPDATE pregnancy SET status = 'ended' WHERE id = ?", (pid,))

    def ingest(self, pid: str, observations: list[dict]) -> dict:
        now = self.clock()
        rejected, rows = [], []
        for i, o in enumerate(observations):
            try:
                rows.append((i, normalize(o, self.kb, now)))
            except IngestError as e:
                rejected.append({"index": i, "source_ref": o.get("source_ref"), "error": str(e)})
        accepted = duplicates = corrected = 0
        with self.db.tx():                                 # 1) факты — и сразу коммит
            self.db.lock(pid)
            for i, r in rows:
                old = self.db.q("SELECT * FROM observation WHERE pregnancy_id = ? AND source = ? AND source_ref = ?",
                                (pid, r["source"], r["source_ref"]))
                if not old:
                    if r["status"] == "entered_in_error":
                        rejected.append({"index": i, "source_ref": r["source_ref"], "error": "нечего отзывать"})
                        continue
                    self.db.q("INSERT INTO observation (pregnancy_id, concept, value, raw, observed_at, received_at, "
                              "source, source_ref, status) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                              (pid, r["concept"], j(r["value"]), j(r["raw"]), r["observed_at"], now.isoformat(),
                               r["source"], r["source_ref"], r["status"]))
                    accepted += 1
                    continue
                old = old[0]
                if old["concept"] != r["concept"]:
                    rejected.append({"index": i, "source_ref": r["source_ref"], "error": f"source_ref уже занят {old['concept']}"})
                elif (old["value"], old["observed_at"], old["status"]) == (j(r["value"]), r["observed_at"], r["status"]):
                    duplicates += 1                         # повтор запроса
                else:                                       # исправление или отзыв; прошлое — в history
                    history = json.loads(old["history"]) + [{"value": json.loads(old["value"]), "status": old["status"],
                                                             "observed_at": old["observed_at"], "replaced_at": now.isoformat()}]
                    self.db.q("UPDATE observation SET value = ?, raw = ?, observed_at = ?, status = ?, received_at = ?, "
                              "history = ? WHERE id = ?", (j(r["value"]), j(r["raw"]), r["observed_at"], r["status"],
                                                           now.isoformat(), j(history), old["id"]))
                    corrected += 1
            if accepted + corrected:
                self.db.q("UPDATE pregnancy SET facts_seq = facts_seq + ? WHERE id = ?", (accepted + corrected, pid))
        snap, state_status = None, "fresh"                 # 2) пересборка — может упасть без потерь
        try:
            snap = self._rebuild(pid) if accepted + corrected else self._snapshot(pid)
        except Exception:
            log.exception("пересборка %s упала; факты сохранены, состояние устарело", pid)
            state_status = "stale"
        state: PregnancyState | None = snap["state"] if snap else None
        return {"accepted": accepted, "corrected": corrected, "duplicates": duplicates, "rejected": rejected,
                "state_status": state_status,
                "facts_seq": self.db.q("SELECT facts_seq FROM pregnancy WHERE id = ?", (pid,))[0]["facts_seq"],
                "alerts": [a.model_dump() for a in state.alerts] if state else [],
                "pending_checks": [p.model_dump() for p in state.pending_checks] if state else [],
                "missing_now": [e.title for e in state.missing()] if state else [],
                "changes": snap["changes"] if snap else []}

    # ------------------------------------------------------------ чтение
    def get_state(self, pid: str) -> PregnancyState:
        """Типизированное состояние: state.now(), state.have(), state.missing(), state.overdue(), state.risk(id)."""
        return self._snapshot(pid)["state"]

    def get_context(self, pid: str, view: str = "consilium") -> dict:
        snap = self._snapshot(pid)
        return {"meta": snap["meta"], **snap["contexts"][view]}

    def get_patient_view(self, pid: str) -> dict:
        return patient_view(self._snapshot(pid)["state"], self.kb)

    def evaluate(self, pid: str, component_id: str) -> RiskCard:
        """Запустить калькулятор или модель по запросу — даже если он не прикреплён к текущей неделе.
        Ничего не сохраняет: считает по тем же фактам, что и состояние."""
        if component_id not in {c.id for c in self.components}:
            raise KeyError(component_id)
        preg = self.db.q("SELECT * FROM pregnancy WHERE id = ?", (pid,))
        if not preg:
            raise KeyError(pid)
        state = build_state(self._facts(pid), self.kb, self.components, today=local_date(self.clock(), preg[0]["tz"]),
                            tz=preg[0]["tz"], on_demand=(component_id,))
        return state.risk(component_id)

    def outbox(self, pid: str, after: int = 0, limit: int = 100) -> list[dict]:
        """Приложение хранит id последнего обработанного события и спрашивает after=id."""
        rows = self.db.q("SELECT id, kind, payload FROM outbox WHERE pregnancy_id = ? AND id > ? ORDER BY id LIMIT ?",
                         (pid, after, limit))
        return [{"id": r["id"], "kind": r["kind"], **json.loads(r["payload"])} for r in rows]

    def tick(self) -> int:
        """Cron раз в час: пересобрать устаревшие снапшоты, чтобы «новый день» (due/overdue) попал в outbox."""
        n = 0
        for r in self.db.q("SELECT id FROM pregnancy WHERE status = 'active'"):
            try:
                n += self._snapshot(r["id"])["meta"]["rebuilt"]
            except Exception:
                log.exception("tick: пересборка %s упала", r["id"])
        return n

    # ------------------------------------------------------------ внутреннее
    def _snapshot(self, pid: str) -> dict:
        preg = self.db.q("SELECT * FROM pregnancy WHERE id = ?", (pid,))
        if not preg:
            raise KeyError(pid)
        preg = preg[0]
        row = self.db.q("SELECT * FROM snapshot WHERE pregnancy_id = ?", (pid,))
        row = row[0] if row else None
        today = local_date(self.clock(), preg["tz"]).isoformat()
        fresh = row and (row["facts_seq"], row["kb_version"], row["engine_version"]) == \
            (preg["facts_seq"], self.kb.version, self.engine_version) and (row["as_of_date"] == today or preg["status"] == "ended")
        if not fresh:
            return self._rebuild(pid)
        return {"state": PregnancyState.model_validate_json(row["state"]), "contexts": json.loads(row["contexts"]), "changes": [],
                "meta": {"rebuilt": False, "facts_seq": row["facts_seq"], "built_at": row["built_at"], "build_ms": row["build_ms"]}}

    def _facts(self, pid: str) -> list[dict]:
        return [{**f, "value": json.loads(f["value"]), "observed_at": datetime.fromisoformat(f["observed_at"])}
                for f in self.db.q("SELECT id, concept, value, observed_at, source, status FROM observation "
                                   "WHERE pregnancy_id = ? ORDER BY id", (pid,))]

    def _rebuild(self, pid: str) -> dict:
        with self.db.tx():
            preg = self.db.lock(pid)                       # очередь с ingest этой беременности
            prev = self.db.q("SELECT state FROM snapshot WHERE pregnancy_id = ?", (pid,))
            t0 = time.perf_counter()
            state = build_state(self._facts(pid), self.kb, self.components, today=local_date(self.clock(), preg["tz"]),
                                tz=preg["tz"], meta={"pregnancy_id": pid, "facts_seq": preg["facts_seq"],
                                                     "engine_version": self.engine_version})
            contexts = {v: render_context(state, self.kb, v) for v in VIEWS}
            ms = round((time.perf_counter() - t0) * 1000, 2)
            now = self.clock().isoformat()
            changes = diff(PregnancyState.model_validate_json(prev[0]["state"]) if prev else None, state)
            for ch in changes:
                self.db.q("INSERT INTO outbox (pregnancy_id, kind, payload, created_at) VALUES (?, ?, ?, ?)",
                          (pid, ch["kind"], j({k: v for k, v in ch.items() if k != "kind"} | {"facts_seq": preg["facts_seq"]}), now))
            self.db.q("DELETE FROM snapshot WHERE pregnancy_id = ?", (pid,))
            self.db.q("INSERT INTO snapshot (pregnancy_id, facts_seq, kb_version, engine_version, as_of_date, state, contexts, "
                      "built_at, build_ms) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                      (pid, preg["facts_seq"], self.kb.version, self.engine_version, state.meta.as_of_date,
                       state.model_dump_json(), j(contexts), now, ms))
        return {"state": state, "contexts": contexts, "changes": changes,
                "meta": {"rebuilt": True, "facts_seq": preg["facts_seq"], "built_at": now, "build_ms": ms}}


def diff(prev: PregnancyState | None, new: PregnancyState) -> list[dict]:
    """Что изменилось для приложения. Теневые модели не рассылаются никогда."""
    out = []
    old_alerts = {(a.rule_id, tuple(a.evidence)) for a in prev.alerts} if prev else set()
    out += [{"kind": "alert.new", "rule_id": a.rule_id, "level": a.level, "text": a.text}
            for a in new.alerts if (a.rule_id, tuple(a.evidence)) not in old_alerts]
    old_checks = {p.rule_id for p in prev.pending_checks} if prev else set()
    out += [{"kind": "check.requested", "rule_id": p.rule_id, "action": p.action, "text": p.text}
            for p in new.pending_checks if p.rule_id not in old_checks]
    old_tl = {e.id: e.status for e in prev.timeline} if prev else {}
    out += [{"kind": "timeline.status", "item_id": e.id, "title": e.title, "from": old_tl.get(e.id), "to": e.status}
            for e in new.timeline if old_tl.get(e.id) != e.status]
    old_risk = {r.component_id: (r.status, r.category) for r in prev.risks} if prev else {}
    out += [{"kind": "risk.changed", "component_id": r.component_id, "status": r.status, "category": r.category}
            for r in new.visible_risks() if r.status != "COMPONENT_ERROR" and old_risk.get(r.component_id) != (r.status, r.category)]
    return out
