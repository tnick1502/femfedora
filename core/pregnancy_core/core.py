"""Core: приём фактов, кэш состояния, outbox. Вся работа с БД — здесь.

Журнал observation, кэш snapshot, инциденты safety_incident и outbox привязаны к беременности.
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
from datetime import datetime, time as day_time, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

from . import clinical
from .calendar_view import displayed_positions, public_tasks, safety_summary
from .ga import local_date
from .ingest import IngestError, normalize
from .model import Alert, Expectation, PregnancyState, RiskCard
from .reasoning import ReasoningSignals
from .render import patient_view, render_context
from .risk import validate_components
from .rules import UnresolvedAlert
from .state import build_state
from .zone import ZoneAssessment, assess_zone

log = logging.getLogger("pregnancy_core")
VERSION = "1.1.2"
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
""", """
ALTER TABLE pregnancy ADD COLUMN ended_at TEXT;
""", """
ALTER TABLE observation ADD COLUMN metadata TEXT NOT NULL DEFAULT '{{}}';
""", """
ALTER TABLE snapshot ADD COLUMN next_safety_refresh TEXT;
CREATE INDEX IF NOT EXISTS snapshot_safety_refresh ON snapshot (next_safety_refresh);
CREATE TABLE IF NOT EXISTS safety_incident (
  pregnancy_id TEXT NOT NULL REFERENCES pregnancy (id), incident_id TEXT NOT NULL,
  status TEXT NOT NULL, payload TEXT NOT NULL, PRIMARY KEY (pregnancy_id, incident_id));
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
                # Changing journal mode can return SQLITE_BUSY without waiting for busy_timeout.
                deadline = time.monotonic() + 30
                while True:
                    try:
                        c.execute("PRAGMA journal_mode=WAL").fetchone()
                        break
                    except sqlite3.OperationalError as error:
                        code = getattr(error, "sqlite_errorcode", 0) & 0xff
                        if code != sqlite3.SQLITE_BUSY or time.monotonic() >= deadline:
                            c.close()
                            raise
                        time.sleep(0.01)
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
        ZoneInfo(tz)
        pid = uuid.uuid4().hex[:12]
        self.db.q("INSERT INTO pregnancy (id, person_id, tz, created_at) VALUES (?, ?, ?, ?)",
                  (pid, person_id, tz, self.clock().isoformat()))
        return pid

    def end_pregnancy(self, pid: str) -> None:
        with self.db.tx():
            self.db.lock(pid)
            self.db.q("UPDATE pregnancy SET status = 'ended', ended_at = ? "
                      "WHERE id = ? AND status != 'ended'", (self.clock().isoformat(), pid))
        self._snapshot(pid)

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
            pregnancy = self.db.lock(pid)
            for i, r in rows:
                if r["concept"].startswith("timeline.") and r["status"] == "final" and (
                        r["value"]["subject_id"] != pregnancy["person_id"] or r["value"]["episode_id"] != pid):
                    rejected.append({"index": i, "source_ref": r["source_ref"],
                                     "error": "факт календаря относится к другому эпизоду или пациенту"})
                    continue
                old = self.db.q("SELECT * FROM observation WHERE pregnancy_id = ? AND source = ? AND source_ref = ?",
                                (pid, r["source"], r["source_ref"]))
                signature = (j(r["value"]), r["observed_at"], r["status"], j(r["metadata"]))
                row = old[0] if old else None
                if row and row["concept"] == r["concept"] and (
                    row["value"], row["observed_at"], row["status"], row["metadata"]
                ) == signature:
                    duplicates += 1
                    continue
                expected = r["expected_facts_seq"]
                if expected is not None and expected != pregnancy["facts_seq"]:
                    rejected.append({"index": i, "source_ref": r["source_ref"], "error": "ревизия эпизода изменилась",
                                     "facts_seq": pregnancy["facts_seq"]})
                    continue
                if not old:
                    if r["status"] == "entered_in_error":
                        rejected.append({"index": i, "source_ref": r["source_ref"], "error": "нечего отзывать"})
                        continue
                    self.db.q("INSERT INTO observation (pregnancy_id, concept, value, raw, observed_at, received_at, "
                              "source, source_ref, status, metadata) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                              (pid, r["concept"], j(r["value"]), j(r["raw"]), r["observed_at"], now.isoformat(),
                               r["source"], r["source_ref"], r["status"], j(r["metadata"])))
                    accepted += 1
                    continue
                old = old[0]
                if old["concept"] != r["concept"]:
                    rejected.append({"index": i, "source_ref": r["source_ref"], "error": f"source_ref уже занят {old['concept']}"})
                else:
                    history = json.loads(old["history"])
                    if expected is None and any(
                        (j(past["value"]), past["observed_at"], past["status"], j(past.get("metadata", {}))) == signature
                        for past in history
                    ):
                        duplicates += 1
                        continue
                    history.append({"value": json.loads(old["value"]), "status": old["status"],
                                    "observed_at": old["observed_at"], "replaced_at": now.isoformat(),
                                    "metadata": json.loads(old["metadata"])})
                    self.db.q("UPDATE observation SET value = ?, raw = ?, observed_at = ?, status = ?, received_at = ?, "
                              "history = ?, metadata = ? WHERE id = ?", (j(r["value"]), j(r["raw"]), r["observed_at"], r["status"],
                                                           now.isoformat(), j(history), j(r["metadata"]), old["id"]))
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
                "alerts": [a.model_dump(exclude={"evidence_revisions"}) for a in state.alerts] if state else [],
                "pending_checks": [p.model_dump() for p in state.pending_checks] if state else [],
                "safety": safety_summary(state),
                "safety_followups": [a.model_dump(exclude={"evidence_revisions"}) for a in state.safety_followups] if state else [],
                "missing_now": [e["title"] for e in displayed_positions(state, self.kb)
                                if e["status"] == "missing" and e["when"] == "now"] if state else [],
                "changes": snap["changes"] if snap else []}

    # ------------------------------------------------------------ чтение
    def get_state(self, pid: str, *, legacy: bool = False) -> PregnancyState:
        """Expose the current snapshot with one exact calendar. Legacy is an explicit audit view."""
        state = self._snapshot(pid)["state"]
        if legacy or self.kb.timeline.get("schema_version") != "pregnancy-timeline/1.1":
            return state
        entries = [Expectation.model_validate(row) for row in displayed_positions(state, self.kb, clinician=True)]
        if state.timeline_v1_1 and state.timeline_v1_1.week:
            calendar = state.timeline_v1_1
            for entry in entries:
                if entry.when == "future" and entry.start_day <= calendar.ga_days + 14:
                    entry.starts_in_weeks = entry.start_day // 7 - calendar.week.week
        return state.model_copy(update={"timeline": entries, "todo": public_tasks(state, self.kb)})

    def get_context(self, pid: str, view: str = "consilium") -> dict:
        snap = self._snapshot(pid)
        context = {"meta": snap["meta"], **snap["contexts"][view]}
        zone = context.get("zone")
        if zone and zone.get("snapshot"):
            context["zone"] = {**zone, "snapshot": {**zone["snapshot"], "episode_status": snap["episode_status"]}}
        return context

    def get_zone(self, pid: str, signals: ReasoningSignals | None = None, has_message: bool = False) -> ZoneAssessment:
        """Оценка зоны по текущему снимку с необязательным анализом реплики."""
        return assess_zone(self.get_context(pid), signals, has_message=has_message)

    def get_patient_view(self, pid: str) -> dict:
        snap = self._snapshot(pid)
        context = snap["contexts"]["clinician"]["zone"]
        if context["snapshot"]:
            context = {**context, "snapshot": {**context["snapshot"], "episode_status": snap["episode_status"]}}
        return patient_view(snap["state"], self.kb, zone=context)

    def evaluate(self, pid: str, component_id: str) -> RiskCard:
        """Запустить калькулятор или модель по запросу — даже если он не прикреплён к текущей неделе.
        Ничего не сохраняет: считает по тем же фактам, что и состояние."""
        if component_id not in {c.id for c in self.components}:
            raise KeyError(component_id)
        preg = self.db.q("SELECT * FROM pregnancy WHERE id = ?", (pid,))
        if not preg:
            raise KeyError(pid)
        as_of = self.clock()
        state = build_state(self._facts(pid), self.kb, self.components, today=local_date(as_of, preg[0]["tz"]),
                            tz=preg[0]["tz"], as_of=as_of, subject_id=preg[0]["person_id"],
                            meta={"pregnancy_id": pid}, episode_ended=preg[0]["status"] == "ended",
                            on_demand=(component_id,))
        return state.risk(component_id)

    def outbox(self, pid: str, after: int = 0, limit: int = 100, *, preview: bool = False) -> list[dict]:
        """Приложение хранит id последнего обработанного события и спрашивает after=id."""
        kind = "=" if preview else "!="
        rows = self.db.q(f"SELECT id, kind, payload FROM outbox WHERE pregnancy_id = ? AND id > ? "
                         f"AND kind {kind} ? AND (kind != ? OR payload LIKE ?) ORDER BY id LIMIT ?",
                         (pid, after, "timeline.preview.updated", "timeline.status", '%"preview": true%', limit))
        return [{"id": r["id"], "kind": r["kind"], **json.loads(r["payload"])} for r in rows]

    def tick(self) -> int:
        """Cron раз в час: пересобрать устаревшие снапшоты, чтобы «новый день» (due/overdue) попал в outbox."""
        n = 0
        now = self.clock().astimezone(timezone.utc).isoformat()
        for r in self.db.q("SELECT id FROM pregnancy WHERE status = 'active' OR id IN "
                           "(SELECT pregnancy_id FROM snapshot WHERE next_safety_refresh <= ?)", (now,)):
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
        as_of = self.clock()
        today = local_date(as_of, preg["tz"]).isoformat()
        fresh = row and (row["facts_seq"], row["kb_version"], row["engine_version"]) == \
            (preg["facts_seq"], self.kb.version, self.engine_version) and row["as_of_date"] == today
        if not fresh:
            return self._rebuild(pid)
        state = PregnancyState.model_validate_json(row["state"])
        calendar = state.timeline_v1_1
        deadlines = (state.meta.next_safety_check_at, state.meta.timeline_retry_at)
        if any(at is not None and as_of >= at for at in deadlines):
            return self._rebuild(pid)
        if calendar and ((preg["status"] == "ended" and calendar.scope != "ended")
                         or (calendar.next_invalidation_at and as_of >= calendar.next_invalidation_at)):
            return self._rebuild(pid)
        return {"state": state, "contexts": json.loads(row["contexts"]),
                "changes": [], "episode_status": "ended" if state.antenatal_closed else preg["status"],
                "meta": {"rebuilt": False, "facts_seq": row["facts_seq"], "built_at": row["built_at"], "build_ms": row["build_ms"]}}

    def _facts(self, pid: str) -> list[dict]:
        return [{**f, "value": json.loads(f["value"]), "observed_at": datetime.fromisoformat(f["observed_at"]),
                 "received_at": datetime.fromisoformat(f["received_at"]), "metadata": json.loads(f["metadata"])}
                for f in self.db.q("SELECT id, concept, value, observed_at, received_at, source, status, metadata FROM observation "
                                   "WHERE pregnancy_id = ? ORDER BY id", (pid,))]

    def _save_safety(self, pid, previous, state):
        active = {a.incident_id: (a, "current") for a in state.alerts if a.incident_id}
        active.update({a.incident_id: (a, "needs_followup") for a in state.safety_followups if a.incident_id})
        for alert, status in previous:
            if alert.incident_id not in active and status != "closed":
                active[alert.incident_id] = (alert, "closed")
        old = {a.incident_id: (a, status) for a, status in previous}
        for key, (alert, status) in active.items():
            if old.get(key) != (alert, status):
                self.db.q("INSERT INTO safety_incident (pregnancy_id, incident_id, status, payload) VALUES (?, ?, ?, ?) "
                          "ON CONFLICT (pregnancy_id, incident_id) DO UPDATE SET status = excluded.status, payload = excluded.payload",
                          (pid, key, status, alert.model_dump_json()))

    def _rebuild(self, pid: str) -> dict:
        with self.db.tx():
            preg = self.db.lock(pid)                       # очередь с ingest этой беременности
            prev = self.db.q("SELECT state FROM snapshot WHERE pregnancy_id = ?", (pid,))
            previous = PregnancyState.model_validate_json(prev[0]["state"]) if prev else None
            persisted = [(Alert.model_validate_json(r["payload"]), r["status"])
                         for r in self.db.q("SELECT payload, status FROM safety_incident WHERE pregnancy_id = ? ORDER BY incident_id",
                                            (pid,))]
            previous_safety = [alert for alert, _ in persisted]
            if not previous_safety and previous:
                previous_safety = previous.alerts + previous.safety_followups
            t0 = time.perf_counter()
            unresolved: list[UnresolvedAlert] = []
            as_of = self.clock()
            facts = self._facts(pid)
            state = build_state(facts, self.kb, self.components, today=local_date(as_of, preg["tz"]),
                                tz=preg["tz"], meta={"pregnancy_id": pid, "facts_seq": preg["facts_seq"],
                                                     "engine_version": self.engine_version}, unresolved_alerts=unresolved,
                                subject_id=preg["person_id"], as_of=as_of, episode_ended=preg["status"] == "ended",
                                previous_safety=previous_safety,
                                ended_at=datetime.fromisoformat(preg["ended_at"]) if preg["ended_at"] else None)
            contexts = {v: render_context(state, self.kb, v, unresolved_alerts=unresolved) for v in VIEWS}
            ms = round((time.perf_counter() - t0) * 1000, 2)
            now = self.clock().isoformat()
            resolutions = {f["value"]["incident_id"] for f in facts if f["concept"] == "careplan.safety_resolution"
                           and f["status"] == "final" and f["observed_at"] <= as_of}
            changes = diff(previous, state, self.kb, resolutions, persisted)
            self._save_safety(pid, persisted, state)
            preview = timeline_preview_change(previous, state)
            for ch in changes + ([preview] if preview else []):
                self.db.q("INSERT INTO outbox (pregnancy_id, kind, payload, created_at) VALUES (?, ?, ?, ?)",
                          (pid, ch["kind"], j({k: v for k, v in ch.items() if k != "kind"} | {"facts_seq": preg["facts_seq"]}), now))
            refresh = state.meta.next_safety_check_at
            if (state.alerts or state.pending_checks) and state.antenatal_closed:
                midnight = datetime.combine(local_date(as_of, preg["tz"]) + timedelta(days=1), day_time.min,
                                            tzinfo=ZoneInfo(preg["tz"]))
                refresh = min(midnight, refresh) if refresh else midnight
            self.db.q("DELETE FROM snapshot WHERE pregnancy_id = ?", (pid,))
            self.db.q("INSERT INTO snapshot (pregnancy_id, facts_seq, kb_version, engine_version, as_of_date, state, contexts, "
                      "built_at, build_ms, next_safety_refresh) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                      (pid, preg["facts_seq"], self.kb.version, self.engine_version, state.meta.as_of_date,
                       state.model_dump_json(), j(contexts), now, ms,
                       refresh.astimezone(timezone.utc).isoformat() if refresh else None))
        return {"state": state, "contexts": contexts, "changes": changes, "episode_status": "ended" if state.antenatal_closed else preg["status"],
                "meta": {"rebuilt": True, "facts_seq": preg["facts_seq"], "built_at": now, "build_ms": ms}}


def diff(prev: PregnancyState | None, new: PregnancyState, kb, resolutions=(), persisted=()) -> list[dict]:
    """Что изменилось для приложения. Теневые модели не рассылаются никогда."""
    out = []
    old_active = ({a.incident_id: a for a in prev.alerts if a.incident_id} if prev else
                  {a.incident_id: a for a, status in persisted if status == "current"})
    new_active = {a.incident_id: a for a in new.alerts if a.incident_id}
    old_followups = ({a.incident_id: a for a in prev.safety_followups if a.incident_id} if prev else
                     {a.incident_id: a for a, status in persisted if status == "needs_followup"})
    new_followups = {a.incident_id: a for a in new.safety_followups if a.incident_id}
    out += [{"kind": "alert.new", "rule_id": a.rule_id, "level": a.level, "text": a.text, "incident_id": key}
            for key, a in new_active.items() if key not in old_active]
    out += [{"kind": "alert.followup", "rule_id": a.rule_id, "incident_id": key}
            for key, a in new_followups.items() if key not in old_followups]
    out += [{"kind": "alert.closed", "rule_id": a.rule_id, "incident_id": key,
             "reason": "clinical_resolution" if key in resolutions else "evidence_revised"}
            for key, a in (old_active | old_followups).items() if key not in new_active and key not in new_followups]
    old_checks = {p.rule_id for p in prev.pending_checks} if prev else set()
    out += [{"kind": "check.requested", "rule_id": p.rule_id, "action": p.action, "text": p.text}
            for p in new.pending_checks if p.rule_id not in old_checks]
    old_tl = {e["id"]: e["status"] for e in displayed_positions(prev, kb)} if prev else {}
    out += [{"kind": "timeline.status", "item_id": e["id"], "title": e["title"], "preview": True,
             "from": old_tl.get(e["id"]), "to": e["status"]}
            for e in displayed_positions(new, kb) if old_tl.get(e["id"]) != e["status"]]
    old_risk = {r.component_id: (r.status, r.category) for r in prev.risks} if prev else {}
    out += [{"kind": "risk.changed", "component_id": r.component_id, "status": r.status, "category": r.category}
            for r in new.visible_risks() if r.status != "COMPONENT_ERROR" and old_risk.get(r.component_id) != (r.status, r.category)]
    new_risk = {r.component_id for r in new.visible_risks()}
    out += [{"kind": "risk.removed", "component_id": component} for component in old_risk if component not in new_risk]
    return out


def timeline_preview_change(prev: PregnancyState | None, new: PregnancyState) -> dict | None:
    calendar = new.timeline_v1_1
    old = prev.timeline_v1_1 if prev else None
    if calendar is None:
        return None
    old_positions = {(p.item_id, p.occurrence_id): p for p in old.positions} if old else {}
    new_positions = {(p.item_id, p.occurrence_id): p for p in calendar.positions}
    changed = sorted((key for key in old_positions.keys() | new_positions.keys()
                      if old_positions.get(key) != new_positions.get(key)),
                     key=lambda key: (key[0], key[1] or ""))
    def header(value):
        return (value.scope, value.phase, value.dating_revision, value.week, value.package_version,
                value.required_action_ids, value.result_conflicts)

    if old and not changed and header(calendar) == header(old):
        return None

    def summary(position):
        if position is None:
            return None
        return {key: getattr(position, key) for key in ("applicability", "timing", "fulfillment", "start_day", "end_day",
                                                        "reason", "timing_reason", "required_action_ids", "evidence_ids")}

    return {"kind": "timeline.preview.updated", "preview": True, "scope": calendar.scope, "phase": calendar.phase,
            "required_action_ids": calendar.required_action_ids, "dating_revision": calendar.dating_revision, "package_version": calendar.package_version,
            "ga_days": calendar.ga_days, "as_of": calendar.as_of.isoformat(),
            "changed_item_ids": sorted({key[0] for key in changed}),
            "positions": [{"item_id": key[0], "occurrence_id": key[1],
                           "from": summary(old_positions.get(key)), "to": summary(new_positions.get(key))}
                          for key in changed]}
