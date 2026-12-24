import os
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pregnancy_core import Core, default_components, load_kb  # noqa: E402

KB = load_kb(ROOT / "knowledge", allow_draft=True)
START = datetime(2026, 11, 3, 6, 0, tzinfo=timezone.utc)   # 09:00 по Москве


class Clock:
    def __init__(self):
        self.t = START

    def __call__(self):
        return self.t

    def advance(self, **kw):
        self.t += timedelta(**kw)


def fake_predict(calls):
    def predict(snapshot):
        calls.append(snapshot)
        day = 7 * snapshot["gestational_week"] + snapshot["gestational_day"]
        def cumulative(limit):
            return .07 * max(min(limit, 259) - day, 0) / (259 - day)
        return {"status": "OK", "reasons": [], "model_version": "fake", "input_contract_version": "preterm-woman-input-v2",
                "probabilities": {"before_32_weeks": cumulative(224), "before_34_weeks": cumulative(238),
                                  "before_37_weeks": .07, "preterm_within_next_4_weeks": cumulative(day + 28)}}
    return predict


PG = os.environ.get("FEMCORE_TEST_PG")      # FEMCORE_TEST_PG=postgresql://... pytest — те же тесты на Postgres


def db_url(tmp_path) -> str:
    if not PG:
        return f"sqlite:///{tmp_path / 'core.db'}"
    import psycopg
    with psycopg.connect(PG, autocommit=True) as c:
        c.execute("DROP SCHEMA public CASCADE")
        c.execute("CREATE SCHEMA public")
    return PG


@pytest.fixture
def env(tmp_path):
    clock, calls = Clock(), []
    core = Core(db_url(tmp_path), KB, default_components(KB, preterm_predict=fake_predict(calls)),
                clock=clock)
    yield core, clock, calls
    core.db.close()


def obs(concept, value, clock, ref, hours_ago=1, **kw):
    """Факт с каноничной единицей концепта, если тест не передал свою."""
    o = {"concept": concept, "value": value, "observed_at": (clock() - timedelta(hours=hours_ago)).isoformat(),
         "source_ref": ref, **kw}
    if KB.concepts[concept].get("unit") and "unit" not in kw:
        o["unit"] = KB.concepts[concept]["unit"]
    return o


ANAMNESIS_NONE = {f"anamnesis.{k}": False for k in (
    "prev_preterm_birth", "prev_preeclampsia", "nulliparous", "chronic_hypertension", "pregestational_diabetes",
    "kidney_disease", "autoimmune_disease", "family_history_pe", "previous_cesarean",
    "prev_gestational_hypertension", "pregnancy_interval_over_10y")}


def new_pregnancy(core, clock, lmp="2026-05-20", full_anamnesis=True):
    """ПМ 2026-05-20 -> 23+6 на 2026-11-03."""
    pid = core.create_pregnancy("woman-1")
    facts = [obs("dating.lmp", {"date": lmp}, clock, "dating"), obs("person.birth_date", "1992-03-10", clock, "q-birth"),
             obs("person.height_cm", 165, clock, "q-height"), obs("pregnancy.weight_pre_kg", 62, clock, "q-weight"),
             obs("pregnancy.plurality", 1, clock, "q-plural"), obs("pregnancy.ivf", False, clock, "q-ivf"),
             obs("pregnancy.cigarettes_per_day_pre", 0, clock, "q-cig"),
             obs("anamnesis.previous_live_births", 1, clock, "q-births"), obs("anamnesis.previous_terminations", 0, clock, "q-term")]
    if full_anamnesis:
        facts += [obs(k, v, clock, f"q-{k}") for k, v in ANAMNESIS_NONE.items()]
    r = core.ingest(pid, facts)
    assert not r["rejected"], r["rejected"]
    return pid


def card(core, pid, cid):
    return core.get_state(pid).risk(cid)
