"""Демо: python core/demo.py [--db postgresql://...] [--llm http://localhost:11434/v1 --model qwen2.5]"""

import sys
import tempfile
from datetime import datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]

from pregnancy_core import Core, default_components, load_kb  # noqa: E402
from pregnancy_core import consilium as cons  # noqa: E402


class EchoLLM:
    def complete(self, blocks):
        return f"(заглушка) контекст {len(blocks[1]['text'])} симв.; {blocks[2]['text'].splitlines()[0]}"


def arg(name, default=None):
    return sys.argv[sys.argv.index(name) + 1] if name in sys.argv else default


def main():
    kb = load_kb(HERE / "knowledge", allow_draft=True)
    core = Core(arg("--db", f"sqlite:///{tempfile.mkdtemp()}/demo.db"), kb, default_components(kb))
    now = datetime.now(timezone.utc)
    t = lambda days=0, h=1: (now - timedelta(days=days, hours=h)).isoformat()
    subject = "woman-demo"
    tz = ZoneInfo("Europe/Moscow")
    pid = core.create_pregnancy(subject, tz.key)
    episode = {"subject_id": subject, "episode_id": pid}
    lmp = (now.astimezone(tz).date() - timedelta(days=25 * 7 + 1)).isoformat()  # 25+1

    core.ingest(pid, [
        {"concept": "dating.lmp", "value": {"date": lmp}, "observed_at": t(), "source_ref": "onb-lmp"},
        {"concept": "timeline.fact", "value": {**episode, "code": "episode.profile", "value": "normal_singleton"},
         "observed_at": t(), "source_ref": "onb-profile", "source": "doctor"},
        {"concept": "timeline.fact", "value": {**episode, "code": "pathway.ogtt_eligible", "value": True},
         "observed_at": t(), "source_ref": "onb-ogtt", "source": "doctor"},
        {"concept": "timeline.visit", "value": {**episode, "visit_id": "first-visit", "booking": True},
         "observed_at": t(days=106), "source_ref": "onb-first-visit", "source": "doctor"},
        {"concept": "person.birth_date", "value": "1991-04-02", "observed_at": t(), "source_ref": "onb-birth"},
        {"concept": "person.height_cm", "value": 1.68, "unit": "m", "observed_at": t(), "source_ref": "onb-h"},
        {"concept": "pregnancy.weight_pre_kg", "value": 64, "unit": "kg", "observed_at": t(), "source_ref": "onb-w"},
        {"concept": "pregnancy.plurality", "value": 1, "observed_at": t(), "source_ref": "onb-plur"},
        {"concept": "anamnesis.previous_live_births", "value": 0, "observed_at": t(), "source_ref": "onb-births"},
        {"concept": "anamnesis.pregestational_diabetes", "value": False, "observed_at": t(), "source_ref": "onb-dm"},
        {"concept": "lab.hb", "value": 11.9, "unit": "g/dL", "observed_at": t(days=44), "source_ref": "lab-101", "source": "lab"},
        {"concept": "weight", "value": 70.2, "unit": "kg", "observed_at": t(), "source_ref": "diary-w1"},
    ])
    s = core.get_state(pid)
    print(f"неделя {s.week.week}, {s.week.trimester} триместр, периоды: {s.week.periods}")
    print("есть:      ", [e.title for e in s.have()])
    print("нет:       ", [e.title for e in s.missing()])
    print("просрочено:", [f"{e.title} ({e.period})" for e in s.overdue()])
    print("скоро:     ", [f"{e.title} ({e.period})" for e in s.upcoming()])
    print("общий анализ крови по окнам:", {e.period: e.status for e in s.timeline if e.check_id.startswith("kr288.cbc.")})
    print("риски недели:", {r.component_id: r.category or r.status for r in s.visible_risks()})
    print("что сделать:")
    for task in s.todo:
        print(f"  [{task.priority}] {task.title} — {'; '.join(task.why)}")

    r = core.ingest(pid, [{"concept": "timeline.result", "observed_at": t(h=3),
                           "source_ref": "lab-202", "source": "lab", "value": {
                               **episode, "result_id": "glucose-curve", "code": "lab.ogtt_75g",
                               "value": {"g0": 5.2, "g60": 8.9, "g120": 7.2}, "unit": "mmol/L",
                               "performed": True, "confirmation": "confirmed", "quality": "valid",
                               "metadata": {"load_g": 75, "specimen_type": "venous_plasma", "preparation_valid": True,
                                            "measurement_timepoints": [0, 60, 120]},
                           }}])
    s = core.get_state(pid)
    print("\nпришёл ПГТТ:", s.value("lab.ogtt"), "ммоль/л")
    print("статус окна ПГТТ:", next(e.status for e in s.timeline if e.check_id == "kr288.ogtt"))
    print("калькулятор ОГТТ (clinical_rules):", s.risk("calc.ogtt_who").category, s.risk("calc.ogtt_who").reasons)
    print("изменения для приложения:", [c["kind"] for c in r["changes"]])
    c = core.evaluate(pid, "ml.preterm_woman")
    print("модель по запросу:", c.component_id, c.attached, c.status, "не хватает:", c.missing[:3])

    ctx = core.get_context(pid)
    print(f"\n--- контекст консилиума ({len(ctx['context_md'])} симв., hash {ctx['context_hash']}) ---")
    print(ctx["context_md"])
    llm = (cons.OpenAICompatible(arg("--llm"), arg("--model", "default"), json_mode=True,
                                 temperature=0, max_tokens=320) if arg("--llm") else EchoLLM())
    cache = {}
    out = cons.run(ctx, llm, cache=cache)
    print("\n--- мини-консилиум ---")
    for role, text in out["outputs"].items():
        print(f"[{role}] {text}")
    print("повторный запуск, переиспользовано:", cons.run(ctx, llm, cache=cache)["reused"])


if __name__ == "__main__":
    main()
