"""Run all demo users and examples through the engine and compare with the stored outputs.
Usage (from the module root): python scripts/run_demo.py [--write | --v31]"""
from __future__ import annotations

import json
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.ring_health_v3.engine import RingHealthV3  # noqa: E402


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
    args = parser.parse_args()
    ok = bad = 0
    gates = menopause = 0
    cases = [(p, p / "input.json", p / "output.json") for p in sorted((ROOT / "demo_users").iterdir()) if p.is_dir()]
    cases += [(p, p, Path(str(p).replace("_input.json", "_output.json"))) for p in sorted((ROOT / "examples").glob("*_input.json"))]
    for name, fin, fout in cases:
        payload = json.loads(fin.read_text())
        if args.v31 and "hormonal_contraception" not in payload["profile"]:
            raw = eng.analyze_v31(payload)
            for key in payload.get("modules", ["fertility", "menopause"]):
                if raw[key] != {"status": "profile_required", "needed": ["profile.hormonal_contraception"]}:
                    raise SystemExit(f"Missing profile gate: {name.name}")
            gates += 1
            # Only for these synthetic demos. Never rewrite a source file or a stored output.
            payload["profile"]["hormonal_contraception"] = False
        res = eng.analyze_v31(payload) if args.v31 else eng.analyze(payload)
        if args.write:
            fout.write_text(json.dumps(res, ensure_ascii=False, indent=1))
        baseline = json.loads(fout.read_text())
        if args.v31:
            same = (res["model_version"] == "ring-health-v3.1.0"
                    and res["artifact_registry_sha256"] == baseline["artifact_registry_sha256"]
                    and res.get("menopause") == baseline.get("menopause")
                    and res.get("fertility", {}).get("status") == baseline.get("fertility", {}).get("status"))
            menopause += "menopause" in res and res["menopause"] == baseline.get("menopause")
        else:
            same = baseline == res
        ok += same; bad += (not same)
        print(("OK  " if same else "DIFF"), name.name, "->", short(res))
    if args.v31:
        print(f"\n3.1: {ok} compatible statuses, {bad} mismatches, {gates} profile gates, "
              f"{menopause} identical menopause blocks with explicit synthetic answers")
    else:
        print(f"\n{ok} identical, {bad} different")
    sys.exit(1 if bad and not args.write else 0)


if __name__ == "__main__":
    main()
