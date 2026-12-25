"""Paired synthetic Ring 3.1/3.2 checks. Run with OMP_NUM_THREADS=1 python scripts/check_v32.py.

Each seed is one person viewed with different calendar entries, not independent
people in every row. Paired runs use six explicit answers and infer_unlogged=False.
Only the scorer sees the current cycle's ovulation label. No clinical validation.
"""

from collections import Counter, defaultdict
from datetime import date, timedelta
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.ring_health_v3.engine import RingHealthV3  # noqa: E402
from src.ring_health_v3.sim_cycles import simulate_person  # noqa: E402

FIRST_SEED = 32_000_000
N = 300
ANSWERS = ("pregnant", "breastfeeding", "hormonal_contraception",
           "menopausal_hormone_therapy", "hysterectomy", "bilateral_oophorectomy")


def sample(seed):
    p = simulate_person(np.random.default_rng(seed), n_cycles=7, start="2026-01-05")
    starts = [s.date().isoformat() for s in p["true_starts"]]
    day = (7, 11, 15)[(seed - FIRST_SEED) % 3]
    last = date.fromisoformat(starts[-1])
    as_of = last + timedelta(days=day - 1)
    daily = p["daily"].loc[p["daily"]["date"].dt.date <= as_of].copy()
    daily["date"] = daily["date"].dt.strftime("%Y-%m-%d")
    nights = daily.astype(object).where(daily.notna(), None).to_dict("records")
    request = {
        "as_of": as_of.isoformat(), "modules": ["fertility", "menopause"],
        "profile": {"age": p["person"]["age"], **dict.fromkeys(ANSWERS, False)},
        "nights": nights,
    }
    ovulation = p["cycles"][-1]["ovulation"]
    truth = last + timedelta(days=ovulation - 1) if ovulation else None
    return request, starts, truth


def check_profile(engine):
    request, starts, _ = sample(FIRST_SEED)
    cycle = {"period_starts": starts, "infer_unlogged": False}
    for key in ANSWERS:
        profile = request["profile"].copy()
        del profile[key]
        for answers in (profile, {**profile, key: None}):
            result = engine.analyze_v32({**request, "cycle": cycle, "profile": answers})
            expected = {"status": "profile_required", "needed": [f"profile.{key}"]}
            if any(result[m] != expected for m in request["modules"]):
                raise ValueError(f"Missing profile gate for {key}")


def paired(engine, request, truth, starts, denied=()):
    cycle = {"period_starts": starts, "period_logs_complete": False,
             "infer_unlogged": False, "denied_starts": list(denied)}
    payload = {**request, "cycle": cycle}
    old = engine.analyze_v31(payload)
    new = engine.analyze_v32(payload)
    if (old.pop("model_version"), new.pop("model_version")) != ("ring-health-v3.1.0", "ring-health-v3.2.0"):
        raise ValueError("Unexpected model version")
    # Derive the questions independently from the old API, using only the visible log.
    before, after = old.pop("fertility"), new.pop("fertility")
    suggestions = before["unlogged_period_suggestions"]
    current = [q for q in suggestions if q["date"] > starts[-1]]
    if before["cycle_start"] != starts[-1] or any(q["date"] in denied for q in suggestions):
        raise ValueError("Logged start or denial ignored")
    if old != new or (not current and before != after):
        raise ValueError("Unexpected change outside the current-cycle pause")
    if current and not (
        after["status"] == "period_confirmation_required"
        and after["ovulation"] == {"status": "pending_confirmation", "date": None, "interval_80": None}
        and after["data_quality"]["confidence"] == "low"
        and after["unlogged_period_suggestions"] == current
        and not {"phase", "cycle_start", "cycle_day", "fertile_window", "next_period"}.intersection(after)
    ):
        raise ValueError("Missing or incorrect current-cycle pause")

    scores = Counter(n=1, with_current=int(bool(current)), current_questions=len(current))
    for version, reply in (("v31", before), ("v32", after)):
        ov = reply["ovulation"]
        detected = ov["status"] == "detected"
        wrong = detected and (truth is None or abs((date.fromisoformat(ov["date"]) - truth).days) > 2)
        scores[version + "_detected"] = int(detected)
        scores[version + "_wrong"] = int(wrong)
        scores[version + "_high"] = int(reply["data_quality"]["confidence"] == "high")
    return scores, [q["date"] for q in current], len(suggestions) > len(current)


def run_case(engine, seed, totals):
    request, starts, truth = sample(seed)
    complete, current, _ = paired(engine, request, truth, starts)
    if current:
        raise ValueError("Unexpected current suggestion on day 7, 11 or 15 of a logged cycle")
    totals["complete"].update(complete)

    # Keep the latest start. A suggestion in a completed cycle must not stop today's forecast.
    history = starts[:-3] + starts[-2:]
    scores, current, historical = paired(engine, request, truth, history)
    if historical and not current:
        totals["historical_only"].update(scores)

    missing = starts[:-1]
    scores, dates, historical = paired(engine, request, truth, missing)
    totals["forgotten_all"].update(scores)
    if not dates:
        totals["forgotten_history_only" if historical else "forgotten_no_suggestion"].update(scores)
        return
    totals["forgotten_current"].update(scores)
    # Counterfactual user actions on the very same nights. An accepted estimate
    # need not equal the true start. Rejection is not proof of a missed period.
    for action, logged, denied in (("confirmed", missing + [dates[-1]], []), ("denied", missing, dates)):
        scores, more, _ = paired(engine, request, truth, logged, denied)
        if more:
            raise ValueError(f"{action} did not resolve the question")
        totals[action].update(scores)
    # Two separate gaps exercise filtering when both questions exist.
    scores, more, historical = paired(engine, request, truth, history[:-1])
    if more and historical:
        totals["historical_and_current"].update(scores)


def main():
    engine = RingHealthV3()
    check_profile(engine)
    totals = defaultdict(Counter)
    for seed in range(FIRST_SEED, FIRST_SEED + N):
        try:
            run_case(engine, seed, totals)
        except Exception as exc:
            raise RuntimeError(f"Synthetic seed {seed}") from exc
    print(f"synthetic seeds={FIRST_SEED}..{FIRST_SEED + N - 1} days=7,11,15 wrong=absent_or_off_by_more_than_2d")
    print(f"profile_required cases={2 * len(ANSWERS)} (omitted/null, both modules)")
    for key, scores in totals.items():
        print(key, json.dumps(scores, sort_keys=True))
    for key in ("historical_only", "forgotten_no_suggestion", "forgotten_current",
                "historical_and_current", "confirmed", "denied"):
        if not totals[key]["n"]:
            raise SystemExit(f"Missing regression slice: {key}")


if __name__ == "__main__":
    main()
