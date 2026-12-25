"""Run all demo users and examples through the engine and compare with the stored outputs.
Usage (from the module root): python scripts/run_demo.py [--write | --v31 | --v32 | --v33]"""
from __future__ import annotations

import json
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.ring_health_v3.engine import RingHealthV3  # noqa: E402
from src.ring_health_v3.schema import PROFILE_QUESTIONS  # noqa: E402


def short(res):
    out = []
    f = res.get("fertility")
    if f:
        out.append(f"fertility={f['status']}" + (f" day {f['cycle_day']} {f['phase']} P(fertile)={f['fertile_window']['today_probability']} ovulation={f['ovulation']['status']} {f['ovulation']['date']} next={f['next_period']['date']}" if f["status"] == "ok" else ""))
    m = res.get("menopause")
    if m:
        out.append(f"menopause={m['status']}" + (f" stage={m['stage']['label']} FMP<=12mo={m['final_menstrual_period']['probability_by_months']['12']}" if m["status"] == "ok" else ""))
    return " | ".join(out)


def main():
    eng = RingHealthV3()
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--write", action="store_true", help="Update legacy 3.0 outputs")
    mode.add_argument("--v31", action="store_true", help="Check 3.1 safety gates, statuses and menopause equivalence")
    mode.add_argument("--v32", action="store_true", help="Check 3.2 missing answers, expected pauses and 3.1 equivalence")
    mode.add_argument("--v33", action="store_true", help="Check 3.3 against the 3.2 demo responses")
    args = parser.parse_args()
    analyze = eng.analyze_v33 if args.v33 else eng.analyze_v32 if args.v32 else eng.analyze_v31 if args.v31 else eng.analyze
    questions = PROFILE_QUESTIONS if args.v32 or args.v33 else ("hormonal_contraception",) if args.v31 else ()
    ok = bad = 0
    gates = menopause = pauses = 0
    cases = [(p, p / "input.json", p / "output.json") for p in sorted((ROOT / "demo_users").iterdir()) if p.is_dir()]
    cases += [(p, p, Path(str(p).replace("_input.json", "_output.json"))) for p in sorted((ROOT / "examples").glob("*_input.json"))]
    for name, fin, fout in cases:
        payload = json.loads(fin.read_text())
        missing = [k for k in questions if payload["profile"].get(k) is None]
        if missing:
            raw = analyze(payload)
            for key in payload.get("modules", ["fertility", "menopause"]):
                if raw[key] != {"status": "profile_required", "needed": ["profile." + k for k in missing]}:
                    raise SystemExit(f"Missing profile gate: {name.name}")
            gates += 1
            # Only for these synthetic demos. Never rewrite a source file or a stored output.
            payload["profile"].update(dict.fromkeys(missing, False))
        if args.v32 or args.v33:
            payload.setdefault("cycle", {})["infer_unlogged"] = False
        res = analyze(payload)
        if args.write:
            fout.write_text(json.dumps(res, ensure_ascii=False, indent=1))
        baseline = json.loads(fout.read_text())
        if args.v33:
            reference = eng.analyze_v32(payload)
            reference["model_version"] = "ring-health-v3.3.0"
            same = res == reference and res.get("menopause") == baseline.get("menopause")
            pauses += res.get("fertility", {}).get("status") == "period_confirmation_required"
            menopause += "menopause" in res and res["menopause"] == baseline.get("menopause")
        elif args.v32:
            reference = eng.analyze_v31(payload)
            reference["model_version"] = "ring-health-v3.2.0"
            previous = reference.get("fertility", {})
            current = [q for q in previous.get("unlogged_period_suggestions", []) if q["date"] > previous["cycle_start"]]
            if current:
                pauses += 1
                reference["fertility"] = {
                    "status": "period_confirmation_required",
                    "ovulation": {"status": "pending_confirmation", "date": None, "interval_80": None},
                    "unlogged_period_suggestions": current,
                    "data_quality": {"confidence": "low", "possible_illness_nights_last14":
                                     previous["data_quality"]["possible_illness_nights_last14"]},
                }
            same = res == reference and res.get("menopause") == baseline.get("menopause")
            menopause += "menopause" in res and res["menopause"] == baseline.get("menopause")
        elif args.v31:
            same = (res["model_version"] == "ring-health-v3.1.0"
                    and res["artifact_registry_sha256"] == baseline["artifact_registry_sha256"]
                    and res.get("menopause") == baseline.get("menopause")
                    and res.get("fertility", {}).get("status") == baseline.get("fertility", {}).get("status"))
            menopause += "menopause" in res and res["menopause"] == baseline.get("menopause")
        else:
            same = baseline == res
        ok += same; bad += (not same)
        print(("OK  " if same else "DIFF"), name.name, "->", short(res))
    if args.v32 or args.v33:
        print(f"\n{'3.3' if args.v33 else '3.2'}: {ok} checked, {bad} mismatches, {gates} profile gates, current-cycle pauses: {pauses}, "
              f"{menopause} identical menopause blocks with explicit synthetic answers")
    elif args.v31:
        print(f"\n3.1: {ok} compatible statuses, {bad} mismatches, {gates} profile gates, "
              f"{menopause} identical menopause blocks with explicit synthetic answers")
    else:
        print(f"\n{ok} identical, {bad} different")
    sys.exit(1 if bad and not args.write else 0)


if __name__ == "__main__":
    main()
