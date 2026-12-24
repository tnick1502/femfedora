"""Paired synthetic comparisons on the requested seeds and an independent ovulatory control.

Run inside the module with OMP_NUM_THREADS=1 python scripts/check_v31.py.
The generator's hidden labels select and score cases but never enter a model request.
"""

from collections import Counter
from datetime import date
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.ring_health_v3.engine import RingHealthV3  # noqa: E402
from src.ring_health_v3.sim_cycles import simulate_person  # noqa: E402

SIGNALS = ["temperature_deviation", "resting_hr", "hrv_ms", "respiratory_rate"]


def paired(engine, seed, *, control):
    p = simulate_person(np.random.default_rng(seed), n_cycles=8, start="2026-01-05")
    current = p["cycles"][-1]
    if not current["ovulation"]:
        return
    day = current["ovulation"] + 6 if control else 9
    if day > current["length"]:
        return
    starts = p["true_starts"]
    end = sum(c["length"] for c in p["cycles"][:-1]) + day
    if control and p["truth"].fever.iloc[end - 19:end].any():
        return
    daily = p["daily"].iloc[:end]
    nights = []
    for row in daily.itertuples():
        night = {"date": str(row.date.date())}
        for key in SIGNALS:
            x = getattr(row, key)
            if np.isfinite(x) and not (key == "temperature_deviation" and abs(x) > 3):
                night[key] = float(x)
        nights.append(night)
    request = {"as_of": nights[-1]["date"], "modules": ["fertility"], "nights": nights,
               "profile": {"age": p["person"]["age"], "hormonal_contraception": False},
               "cycle": {"period_starts": [str(s.date()) for s in starts], "period_logs_complete": True}}
    old = engine.analyze(request)["fertility"]
    new = engine.analyze_v31(request)["fertility"]
    if any(f["status"] != "ok" or f["cycle_start_source"] != "logged" for f in (old, new)):
        return
    truth = starts[-1].date() + date.resolution * (current["ovulation"] - 1)
    spread = np.ptp([c["length"] for c in p["cycles"][1:7]])
    result = Counter(n=1)
    for version, reply in (("v30", old), ("v31", new)):
        ov = reply["ovulation"]
        lo, hi = map(date.fromisoformat, ov["interval_80"])
        result[version + "_hits"] += int(lo <= truth <= hi)
        result[version + "_width"] += (hi - lo).days + 1
        result[version + "_high"] += int(reply["data_quality"]["confidence"] == "high")
        result[version + "_detected"] += int(ov["status"] == "detected")
        if ov["status"] == "detected":
            result[version + "_within_2d"] += int(abs((date.fromisoformat(ov["date"]) - truth).days) <= 2)
    if control and old["ovulation"]["status"] == "detected" and new["ovulation"]["status"] != "detected":
        # Independently identify suppressions outside the requested two-in-five rule.
        pair = daily[["temperature_deviation", "resting_hr"]]
        delta = pair - pair.rolling(21, min_periods=5).median().shift()
        hot = (delta.temperature_deviation >= .3 - 1e-12) & (delta.resting_hr >= 4)
        primary = (hot & (hot.rolling(5, min_periods=1).sum() >= 2)).tail(15).any()
        result["primary_suppressed" if primary else "additional_suppressed"] += 1
    return ("spread_gt7" if spread > 7 else "spread_le7"), result


def main():
    engine = RingHealthV3()
    for control, start, count in [(False, 8_000_000, 400), (True, 9_000_000, 1000)]:
        groups = ({"control": Counter(primary_suppressed=0, additional_suppressed=0)} if control else
                  {"spread_le7": Counter(), "spread_gt7": Counter()})
        for seed in range(start, start + count):
            if item := paired(engine, seed, control=control):
                key, scores = item
                groups["control" if control else key].update(scores)
        for key, scores in groups.items():
            for version in ("v30", "v31"):
                scores[version + "_coverage"] = round(scores[version + "_hits"] / scores["n"], 4)
                scores[version + "_mean_days"] = round(scores.pop(version + "_width") / scores["n"], 2)
            print(key, json.dumps(scores, sort_keys=True), flush=True)
        if control and (not groups["control"]["n"] or groups["control"]["additional_suppressed"]):
            raise SystemExit("Check unexpected suppression outside the two-in-five rule")
        if not control:
            regular, irregular = groups["spread_le7"], groups["spread_gt7"]
            if (regular["n"], irregular["n"]) != (205, 153) or regular["v31_hits"] < regular["v30_hits"] or (
                    irregular["v31_coverage"] < .78 or irregular["v31_high"]):
                raise SystemExit("Synthetic day-nine regression")


if __name__ == "__main__":
    main()
