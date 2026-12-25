"""Reproduce the two 3.2 fixes on the supplied synthetic request, without loading joblib."""

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.ring_health_v3.engine import RingHealthV3  # noqa: E402
from src.ring_health_v3.schema import PROFILE_QUESTIONS  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", nargs="?", type=Path, default=ROOT / "tests/fixtures/zabyla-otmetit.json")
    document = json.loads(parser.parse_args().case.read_text(encoding="utf-8"))
    request = document.get("request", document)
    model = RingHealthV3(cycle_only=True)
    for analyze in (model.analyze_v31, model.analyze_v32):
        response = analyze(request)
        f = response["fertility"]
        record = {k: f[k] for k in ("status", "cycle_start", "cycle_day", "ovulation",
                                    "unlogged_period_suggestions", "needed") if k in f}
        if "data_quality" in f:
            record["confidence"] = f["data_quality"]["confidence"]
        print(response["model_version"], json.dumps(record, ensure_ascii=False))

    for name in PROFILE_QUESTIONS:
        profile = request["profile"].copy()
        del profile[name]
        for variant in (profile, {**profile, name: None}):
            f = model.analyze_v32({**request, "profile": variant})["fertility"]
            if f != {"status": "profile_required", "needed": ["profile." + name]}:
                raise SystemExit(f"Unexpected result for {name}")
        print("omitted/null", f["status"], f["needed"][0])


if __name__ == "__main__":
    main()
