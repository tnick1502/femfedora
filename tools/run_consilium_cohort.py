"""Run a real local chat model on the synthetic cohort only, with one result per role.

The main entry point always preserves urgent routing. Secondary evaluation for
that stratum occurs only in this offline tool and never serves a response.
"""

import argparse
import hashlib
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import urlsplit

import yaml

ROOT = Path(__file__).resolve().parents[1]
if __name__ == "__main__":
    sys.path[:0] = [str(ROOT / "core"), str(ROOT)]

from pregnancy_core import consilium as panel  # noqa: E402
from tools import seed_pregnancy_cohort as cohort  # noqa: E402

TASK = "обзор недели"
LEGACY_TASK = "обзор недели. Краткое заключение по своей роли на русском, одно-два предложения, до 45 слов"
ROLES = ("obstetrician", "therapist", "summarizer")


def checkpoints(*, ml=False):
    rows, previous = [], {}

    def record(case, step, ctx, plan):
        key = case["id"]
        rows.append({"n": len(rows) + 1, "id": key, "day": step["day"], "ctx": ctx,
                     "last": previous.get(key), "reference": plan})
        previous[key] = ctx["section_hashes"]

    def expert_record(case, step, core, pid, plan):
        expert_panel = core.get_expert_panel(pid)
        if any(c["status"] in {"MODEL_UNAVAILABLE", "MODEL_ERROR", "COMPONENT_ERROR"}
               for c in expert_panel["experts"]):
            raise RuntimeError("Missing or invalid ML model, check tools/restore_cdc_models.py --verify")
        ctx = panel.research_context(core.get_context(pid), expert_panel)
        record(case, step, ctx, plan)

    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "synthetic.sqlite"
        if ml:
            from tools.ml_cohort_history import enriched_cases
            cohort._replay(path, enriched_cases(), True, on_experts=expert_record)
        else:
            cases = yaml.safe_load(cohort.CASES.read_text(encoding="utf-8"))["cases"]
            cohort._replay(path, cases, True, on_checkpoint=record)
    return rows


class Recorder:
    """Capture only final messages. Never persist authentication or reasoning fields."""

    def __init__(self, client, directory, version):
        self.version = version
        self.feedback = []
        self.client, self.directory = client, directory
        self.model = client.model
        self.drafts, self.fingerprints = {}, {}
        self.role_iterator = iter((*ROLES, "revision"))

    def complete(self, blocks):
        role = next(self.role_iterator)
        if role == "revision":
            self.feedback = blocks[-1]["feedback"]
        fingerprint = hashlib.sha256(json.dumps([self.model, self.version, blocks],
                                               ensure_ascii=False, sort_keys=True).encode()).hexdigest()
        self.fingerprints[role] = fingerprint
        path = self.directory / f"{fingerprint}.json"
        if path.exists():
            raw = json.loads(path.read_text(encoding="utf-8"))
        else:
            raw = self.client.complete(blocks)
            text, vote = panel.read_opinion(raw, 100)
            if vote is None:
                raise ValueError(f"{role}: expected a structured answer")
            temp = path.with_suffix(".tmp")
            temp.write_text(json.dumps(raw, ensure_ascii=False), encoding="utf-8")
            temp.replace(path)
        self.drafts[role] = json.loads(raw)
        return raw


def run_checkpoint(row, client, directory):
    ctx = row["ctx"]
    modern = "round" in ctx["consultation"]
    task = TASK if modern else LEGACY_TASK
    llm = Recorder(client, directory, panel.PROMPT_VERSION if modern else "consilium-v4")
    result = panel.run(ctx, llm, task=task, roles=ROLES, last_hashes=row["last"], question=cohort.QUESTION)
    shadow = result["generation"] == "clinical_template"
    delivered = result["outputs"]["summarizer"]
    original = row["reference"]
    if result["zone"]["priority"] != original["priority"] or not delivered.startswith(original["summary"]):
        raise ValueError("The patient plan or priority was changed")
    if shadow:
        if llm.drafts or delivered != original["summary"] or original["priority"] not in ("urgent", "emergency"):
            raise ValueError("Urgent template must be delivered before the offline comparison")
        # No override or switch on the runtime API. Only synthetic history gets this secondary analysis.
        plan = panel.plan_reasoning(ctx, question=cohort.QUESTION)
        if modern:
            _, _, issues, _ = panel._deliberate(ctx, llm, task, cohort.QUESTION, ROLES, row["last"], None, plan)
            result["consultation_issues"] = issues
        else:
            # The frozen v4 emergency experiment passed both raw notes to its secretary.
            opinions = {}
            for role in ROLES:
                blocks = panel.build_blocks(ctx, role, task, cohort.QUESTION, row["last"],
                                            opinions if role == "summarizer" else None, plan)
                llm.complete(blocks)
                opinions[role] = llm.drafts[role]["text"]
    if not set(ROLES) <= llm.drafts.keys():
        raise ValueError(f"Missing roles: {set(ROLES) - llm.drafts.keys()}")
    selected = {role: llm.drafts[role] for role in ROLES}
    extra = {}
    if modern:
        extra = {"support": {r: v["support"] for r, v in llm.drafts.items()},
                 "record": ctx["consultation"]["round"], "feedback": llm.feedback}
        if "research_experts" in ctx["consultation"]:
            extra["research_experts"] = ctx["consultation"]["research_experts"]
    if "revision" in llm.drafts:
        first = selected["summarizer"]
        extra.update(firstDraft=first["text"], firstVote=first["question"])
        selected["summarizer"] = llm.drafts["revision"]
    return {"n": row["n"], "id": row["id"], "day": row["day"], "shadow": shadow,
            "priority": original["priority"], "model": client.model, "version": llm.version, **extra,
            "input_hashes": llm.fingerprints, "outputs": {r: v["text"] for r, v in selected.items()},
            "votes": {r: v["question"] for r, v in selected.items()},
            "questions": ctx["consultation"]["questions"], "generation": result["generation"],
            "delivered": delivered, "plan": original["summary"], "issues": result.get("consultation_issues", [])}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--url", required=True, help="Local server, e.g. http://127.0.0.1:1234/v1")
    parser.add_argument("--model", required=True)
    parser.add_argument("--workers", type=int, default=1, choices=range(1, 9))
    parser.add_argument("--stages", nargs="+", type=int)
    parser.add_argument("--ml", action="store_true", help="Enriched synthetic history with shadow ML experts")
    args = parser.parse_args()
    endpoint = urlsplit(args.url)
    if endpoint.scheme != "http" or endpoint.hostname not in ("localhost", "127.0.0.1", "::1") or endpoint.username:
        parser.error("Use a local inference endpoint")
    rows = checkpoints(ml=args.ml)
    if args.stages:
        rows = [r for r in rows if r["n"] in args.stages]
    if not rows:
        parser.error("No stages selected")
    directory = args.directory / "cache"
    directory.mkdir(parents=True, exist_ok=True)
    client = panel.OpenAICompatible(args.url, args.model, os.environ.get("FEMCORE_LLM_KEY"), timeout=480,
                                    temperature=0, json_mode=True, max_tokens=320)

    def evaluate(row):
        try:
            result = run_checkpoint(row, client, directory)
            target = args.directory / f"{row['n']:02d}.json"
            target.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
            print(row["n"], result["generation"], result["issues"], flush=True)
            return True
        except Exception as exc:
            print(row["n"], type(exc).__name__, "incomplete", flush=True)
            return False

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        complete = list(pool.map(evaluate, rows))
    if not all(complete):
        raise SystemExit("Some stages failed. Re-run in the same directory to reuse completed requests.")


if __name__ == "__main__":
    main()
