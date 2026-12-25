"""Pair 3.3, the overdue-only rule on 3.3 and 3.4 on identical synthetic requests."""
import argparse
import csv
from datetime import date, timedelta
from functools import lru_cache
from multiprocessing import get_context
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.check_v33 import GROUPS, HOLDOUT, MISSING, PAUSE, PENDING, scenario, score
from src.ring_health_v3.cycle_engine import CycleModel
from src.ring_health_v3.engine import RingHealthV34
from src.ring_health_v3.sim_cycles import sample_person, simulate_person


class Trace(CycleModel):
    """Only collect reasons. Synthetic labels never enter the engine."""

    def _review_detection(self, *args, **kwargs):
        post, reason = super()._review_detection(*args, **kwargs)
        self.continuity = post["continuity"]
        self.reason = reason or next((key for key in ("shared_detection", "earlier_boundary")
                                      if post.get(key)), "late_refit" if "detection_day" in post else "unchanged")
        return post, reason


@lru_cache(maxsize=1)
def model():
    engine = RingHealthV34(cycle_only=True)
    engine.cycle = Trace(engine.cycle.p)
    return engine


def evaluate(job):
    group, seed = job
    req, starts, truth = scenario(group, seed)
    start = date.fromisoformat(starts[-1])
    logged = starts[:-1] if group in MISSING else starts
    req.update(modules=["fertility"], cycle={"period_starts": logged, "infer_unlogged": False,
                                            "period_logs_complete": False})
    engine = model()
    before = engine.analyze_v33(req)
    engine.cycle.reason = "not_reviewed"
    engine.cycle.continuity = None
    after = engine.analyze(req)
    old, new = before.pop("fertility"), after.pop("fertility")
    if before.pop("model_version") == after.pop("model_version") or before != after:
        raise ValueError(f"{job} unexpected envelope")
    a, b = score("v33_", old, truth, start), score("v34_", new, truth, start)
    if old["status"] != "ok" and old != new:
        raise ValueError(f"{job} changed a protected response")
    if new["status"] == PAUSE and (new["unlogged_period_suggestions"]
            or new["ovulation"] != {"status": "uncertain", "date": None, "interval_80": None}
            or set(new) != {"status", "data_quality", "ovulation", "unlogged_period_suggestions"}
            or new["data_quality"]["confidence"] != "low"):
        raise ValueError(f"{job} unsafe pause")
    if new["status"] == "ok" and (new["cycle_start"] != logged[-1] or new["history"] != old["history"]
            or new["cycle_start_source"] != "logged" or new["insights"] != old["insights"]):
        raise ValueError(f"{job} unexpected change to anchor/history")
    late = old.get("next_period", {}).get("late_or_unlogged", False)
    if (new["status"] == PENDING) != (old["status"] == PENDING) or (late and b["v34_high"]):
        raise ValueError(f"{job} question or confidence")
    if b["v34_status"] == "detected":
        ov = new["ovulation"]
        if a["v33_status"] != "detected" or ov["date"] > req["as_of"]:
            raise ValueError(f"{job} new or future detection")
        if ov["date"] != a["v33_ovulation"] and not (ov["interval_80"][0] <= ov["date"] <= ov["interval_80"][1]):
            raise ValueError(f"{job} corrected date outside interval")
    # No denials in this protocol. Leo's rule removes all overdue detections.
    # This counterfactual only scores detected/correct/wrong, never a forecast date.
    row = dict(group=group, seed=seed, missing=int(group in MISSING), day=(date.fromisoformat(req["as_of"]) - start).days + 1,
               as_of=req["as_of"], logged=logged[-1], start=start, truth=truth, late=int(late),
               continuity=engine.cycle.continuity, reason=engine.cycle.reason,
               leo_wrong=a["v33_wrong"] * (not late), leo_correct=a["v33_correct"] * (not late),
               lost=int(a["v33_correct"] and not b["v34_correct"]), gained=int(b["v34_correct"] and not a["v33_correct"]),
               new_wrong=int(b["v34_wrong"] and not a["v33_wrong"]),
               paused_wrong=int(a["v33_wrong"] and b["v34_pause"]), **a, **b)
    return row


def follow_up(path):
    """Replay the 11 misses and 7 changes with one more night at a time.

    Each snapshot is independent, with no pending question supplied. This tests
    the signal, not the UI flow. Never include a future night or the hidden log.
    """
    with path.open(newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        group, seed = r["group"], int(r["seed"])
        missed = group in MISSING and seed // 1_000_000 == 35 and int(r["v33_wrong"])
        affected = int(r["late"]) and r["v33_status"] == "detected" and seed // 1_000_000 in (35, 36)
        if not (missed or affected):
            continue
        req, starts, truth = scenario(group, seed)
        rng = np.random.default_rng(seed)
        overrides = {"irregular": True, "mu_f": 23., "sd_f": 6.} if group == "long" else None
        person = sample_person(rng, overrides=overrides)
        series = simulate_person(rng, n_cycles=7, start="2026-01-05", person=person)
        assert [s.date().isoformat() for s in series["true_starts"]] == starts
        nights = series["daily"].copy()
        nights["date"] = nights["date"].dt.strftime("%Y-%m-%d")
        req.update(modules=["fertility"], cycle={"period_starts": starts[:-1] if group in MISSING else starts,
                                               "period_logs_complete": False, "infer_unlogged": False})
        for shift in range(-2, 8):
            when = (date.fromisoformat(r["as_of"]) + timedelta(days=shift)).isoformat()
            if when > nights["date"].iloc[-1]:
                break
            data = nights.loc[nights["date"] <= when]
            req.update(as_of=when, nights=data.astype(object).where(data.notna(), None).to_dict("records"))
            a, b = model().analyze_v33(req)["fertility"], model().analyze(req)["fertility"]
            if shift == 0:
                assert a["ovulation"]["date"] == r["v33_ovulation"]
                assert (b["ovulation"]["date"] or "") == r["v34_ovulation"]
                assert b["ovulation"]["status"] == r["v34_status"]
            start = date.fromisoformat(starts[-1])
            yield dict(group=group, seed=seed, shift=shift, as_of=when, start=start, truth=truth,
                       **score("v33_", a, truth, start), **score("v34_", b, truth, start))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--series", type=int, choices=range(35, 100), nargs="+", default=[35, 36])
    parser.add_argument("--original", action="store_true", help="Only the 300 original pairs, hidden and logged")
    parser.add_argument("--follow-up", type=Path, help="CSV from series 35 and 36 for the focused replay")
    args = parser.parse_args()
    if args.follow_up:
        if not args.csv or args.csv.resolve() == args.follow_up.resolve():
            parser.error("Use --csv with a separate output path")
        rows = list(follow_up(args.follow_up))
        if len({r["seed"] for r in rows}) != 17:
            parser.error("Expected both series 35 and 36, with 17 unique profiles")
    elif args.original:
        jobs = [(g, i) for g in ("original", "logged") for i in range(GROUPS[g][0], sum(GROUPS[g]))]
    else:
        jobs = [(g, i + (series - 35) * 1_000_000) for series in dict.fromkeys(args.series)
                for g, (start, n) in HOLDOUT.items() for i in range(start, start + n)]
    if not args.follow_up:
        if args.workers == 1:
            rows = list(map(evaluate, jobs))
        else:
            with get_context("spawn").Pool(args.workers) as pool:
                rows = pool.map(evaluate, jobs, chunksize=8)
    if args.csv:
        with args.csv.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)
    if args.follow_up:
        print(len(rows), "snapshots from 17 synthetic profiles")
        return
    metrics = "v33_wrong leo_wrong v34_wrong v33_correct leo_correct v34_correct lost gained new_wrong paused_wrong v34_question v33_pause v34_pause".split()
    print("series set n", *metrics)
    for series in sorted({r["seed"] // 1_000_000 for r in rows}):
        for hidden in (1, 0):
            cohort = [r for r in rows if r["seed"] // 1_000_000 == series and r["missing"] == hidden]
            print(series, "hidden" if hidden else "logged", len(cohort),
                  *(sum(r[key] for r in cohort) for key in metrics))


if __name__ == "__main__":
    main()
