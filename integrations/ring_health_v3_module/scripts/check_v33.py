"""Paired, deterministic audit of Ring 3.2 and 3.3. Synthetic data only.

Run from the module root, e.g.
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python scripts/check_v33.py --workers 4 --csv audit.csv
"""
import argparse
import csv
from datetime import date, timedelta
from functools import lru_cache
from multiprocessing import get_context
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.check_v32 import ANSWERS, FIRST_SEED, N, sample  # noqa: E402
from src.ring_health_v3.cycle_engine import CycleModel  # noqa: E402
from src.ring_health_v3.engine import RingHealthV3  # noqa: E402
from src.ring_health_v3.sim_cycles import sample_person, simulate_person  # noqa: E402

GROUPS = {
    "original": (FIRST_SEED, N),
    "logged": (FIRST_SEED, N),  # same people, same nights
    "replication": (33_500_000, 600),
    "timing": (33_510_000, 300),
    "normal": (33_520_000, 300),
    "long": (33_530_000, 300),
    "anovulatory": (33_540_000, 300),
    "sparse": (33_550_000, 300),
    "fever": (33_560_000, 300),
}
HOLDOUT = {name: (35_000_000 + 10_000 * i, 600) for i, name in enumerate(
    ("replication", "timing", "normal", "long", "anovulatory", "sparse", "fever"))}
MISSING = {"original", "replication", "timing"}
PENDING = "period_confirmation_required"
PAUSE = "cycle_start_uncertain"


def scenario(group, seed):
    if group in ("original", "logged", "replication"):
        return sample(seed)
    rng = np.random.default_rng(seed)
    changes = {"long": {"irregular": True, "mu_f": 23., "sd_f": 6.},
               "sparse": {"adherence": 0.55, "temp_amp": 0.18}}
    person = sample_person(rng, overrides=changes.get(group))
    p = simulate_person(rng, n_cycles=7, start="2026-01-05", person=person,
                        anov_override=1 if group == "anovulatory" else None)
    starts = [s.date().isoformat() for s in p["true_starts"]]
    last = date.fromisoformat(starts[-1])
    length = p["cycles"][-1]["length"]
    # Controls are deliberately near the end, not just early in well logged cycles.
    day = int(rng.integers(4, min(length, 21) + 1)) if group == "timing" else length - int(rng.integers(0, 3))
    as_of = last + timedelta(days=day - 1)
    daily = p["daily"].loc[p["daily"]["date"].dt.date <= as_of].copy()
    if group == "fever":
        # Synthetic excursion. Keep missing channels missing.
        daily.loc[daily.index[-4:], "temperature_deviation"] += 0.9
        daily.loc[daily.index[-4:], "resting_hr"] += 8
    daily["date"] = daily["date"].dt.strftime("%Y-%m-%d")
    req = {"as_of": as_of.isoformat(), "profile": {"age": person["age"], **dict.fromkeys(ANSWERS, False)},
           "nights": daily.astype(object).where(daily.notna(), None).to_dict("records")}
    ov = p["cycles"][-1]["ovulation"]
    return req, starts, last + timedelta(days=ov - 1) if ov else None


class Trace(CycleModel):
    """Observe actual decision branches in a single worker. Never change the calculations."""

    def _split(self, arr, s, e, *args, **kwargs):
        n, score = super()._split(arr, s, e, *args, **kwargs)
        if e is None and self.legacy_score is None:
            self.legacy_score = score
        return n, score

    def _review_start(self, arr, s, per, noise, lh_idx, baselines, log_rel, post, *args):
        self.continuity = post["continuity"]
        result = super()._review_start(arr, s, per, noise, lh_idx, baselines, log_rel, post, *args)
        self.reason = (result["reason"] or "question") if result else "forecast"
        return result


def score(prefix, f, truth, start):
    ov = f["ovulation"]
    detected = ov["status"] == "detected"
    wrong = detected and (truth is None or abs((date.fromisoformat(ov["date"]) - truth).days) > 2)
    question = f["status"] == PENDING
    proposed = f["unlogged_period_suggestions"][0]["date"] if question else None
    diff = (date.fromisoformat(proposed) - start).days if question else None
    row = dict(status=ov["status"], ovulation=ov["date"], wrong=int(wrong), correct=int(detected and not wrong),
               high=int(f["data_quality"]["confidence"] == "high"), question=int(question),
               suggested=proposed, offset=diff, within2=int(question and abs(diff) <= 2), pause=int(f["status"] == PAUSE))
    return {prefix + k: v for k, v in row.items()}


@lru_cache(maxsize=1)
def worker_model():
    model = RingHealthV3(cycle_only=True)
    model.cycle = Trace(model.cycle.p)
    return model


def evaluate(job):
    group, seed = job
    req, starts, truth = scenario(group, seed)
    start = date.fromisoformat(starts[-1])
    logged = starts[:-1] if group in MISSING else starts
    req.update(modules=["fertility"], cycle={"period_starts": logged, "infer_unlogged": False,
                                            "period_logs_complete": False})
    model = worker_model()
    trace = model.cycle
    trace.legacy_score = trace.continuity = trace.reason = None
    before, after = model.analyze_v32(req), model.analyze_v33(req)
    old, new = before.pop("fertility"), after.pop("fertility")
    if before.pop("model_version") == after.pop("model_version") or before != after:
        raise ValueError(f"{job} unexpected envelope")
    if new["status"] == "ok":
        expected = old
        if old["status"] == PENDING:
            # 3.2 tested the current boundary using inferred history even with
            # infer_unlogged=False. Check the restored logged-only forecast against 3.1.
            expected = model.analyze_v31(req)["fertility"]
            expected["unlogged_period_suggestions"] = [
                q for q in expected["unlogged_period_suggestions"] if q["date"] < logged[-1]]
            if not expected["unlogged_period_suggestions"]:
                raise ValueError(f"{job} removed a pause without a change of history")
        ambiguous = trace.continuity < 0.8 or expected["ovulation"]["status"] == "not_detected_possible_anovulatory_cycle"
        if expected["data_quality"]["confidence"] == "high" and ambiguous:
            expected = {**expected, "data_quality": {**expected["data_quality"], "confidence": "medium"}}
        if new["cycle_start"] != logged[-1] or expected != new:
            raise ValueError(f"{job} changed evidence or anchor")
    elif (new["status"] not in (PENDING, PAUSE) or new["data_quality"]["confidence"] != "low"
          or set(new) != {"status", "data_quality", "ovulation", "unlogged_period_suggestions"}
          or new["ovulation"]["date"] or new["ovulation"]["interval_80"]
          or bool(new["unlogged_period_suggestions"]) != (new["status"] == PENDING)):
        raise ValueError(f"{job} unsafe pause")
    return dict(group=group, seed=seed, as_of=req["as_of"], logged=logged[-1], start=start, truth=truth,
                day=(date.fromisoformat(req["as_of"]) - start).days + 1,
                checked=int(trace.legacy_score is not None), score32=trace.legacy_score,
                continuity=trace.continuity, reason=trace.reason,
                **score("old_", old, truth, start), **score("new_", new, truth, start))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--groups", nargs="+", choices=list(GROUPS))
    parser.add_argument("--holdout", action="store_true", help="Separate seeds, 600 per group")
    parser.add_argument("--gap-review", action="store_true", help="Prior sparse-gap review, 600 per group")
    args = parser.parse_args()
    if args.holdout and args.gap_review:
        parser.error("Choose either --gap-review or --holdout")
    cohorts = HOLDOUT if args.holdout else GROUPS
    if args.gap_review:
        cohorts = {key: (start - 1_000_000, size) for key, (start, size) in HOLDOUT.items()}
    groups = args.groups or list(cohorts)
    if not set(groups).issubset(cohorts):
        parser.error("The original and logged groups are only available in the default audit")
    jobs = [(g, i) for g in groups for i in range(cohorts[g][0], sum(cohorts[g]))]
    if args.workers == 1:
        rows = list(map(evaluate, jobs))
    else:
        with get_context("spawn").Pool(args.workers) as pool:
            rows = pool.map(evaluate, jobs, chunksize=8)
    if args.csv:
        with args.csv.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
    print("synthetic 3.2 -> 3.3  |  within2 only scored for missing starts")
    for group in groups:
        part = [r for r in rows if r["group"] == group]
        print(group, len(part), end=" ")
        for metric in ("wrong", "correct", "question", "within2", "pause", "high"):
            if metric == "within2" and group not in MISSING:
                continue
            pair = [sum(r[v + metric] for r in part) for v in ("old_", "new_")]
            print(f"{metric}={pair[0]}->{pair[1]}", end=" ")
        lost = sum(r["old_correct"] and not r["new_correct"] for r in part)
        print(f"lost={lost}")


if __name__ == "__main__":
    main()
