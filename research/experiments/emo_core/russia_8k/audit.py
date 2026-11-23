"""Independent fraction-based check of primary and ablation scores against published CSV."""

import csv
import json
import sys
from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path
from statistics import mean

root, out = map(Path, sys.argv[1:3])
study = {r["id"]: r for r in json.loads((root / "study.json").read_text())}
results = json.loads((out / "scores.json").read_text())
with (out / "grades.csv").open() as f:
    records = list(csv.DictReader(f))
data = {}
expected = {(pid, arm) for pid, r in study.items() for arm in r["arms"]}
per_arm = defaultdict(Counter)
for r in records:
    pid, arm = r["id"], r["arm"]
    assert (pid, arm) not in data
    row = study[pid]
    weights = [v["points"] for v in row["original"]] if arm in ("emo", "base") else []
    bits = list(map(int, r["bits"]))
    n = len(weights)
    local = Fraction(sum(bits[n:]), len(row["local"]))
    assert abs(float(local) - float(r["local"])) < 1e-12
    official = None
    if n:
        denominator = sum(w for w in weights if w > 0)
        pos = sum(w * b for w, b in zip(weights, bits) if w > 0)
        neg = sum(w * b for w, b in zip(weights, bits) if w < 0)
        official = Fraction(pos + neg, denominator)
        assert abs(float(official) - float(r["hb"])) < 1e-12
        per_arm[arm]["positive"] += Fraction(pos, denominator)
        per_arm[arm]["penalty"] += Fraction(neg, denominator)
    data[pid, arm] = (official, local)
assert set(data) == expected
wins = {}
for label, summary in results.items():
    if "scores" not in summary:
        continue
    if label in ("external_hb", "external_local"):
        ids = [i for i, r in study.items() if r["suite"] == "external"]
    elif label == "product":
        ids = [i for i, r in study.items() if r["suite"] == "product"]
    elif label == "navigation":
        ids = [i for i, r in study.items() if r["navigation"]]
    else:
        ids = [i for i, r in study.items() if "no_goal" in r["arms"]]
    a, b = summary["arms"]
    col = int(label != "external_hb")
    pairs = [(data[i, a][col], data[i, b][col]) for i in ids]
    assert len(pairs) == summary["n"]
    for values, score in zip(zip(*pairs), summary["scores"], strict=True):
        assert abs(100 * float(max(0, min(1, mean(values)))) - score) < 1e-10
    wins[label] = [
        sum(v > w for v, w in pairs),
        sum(v == w for v, w in pairs),
        sum(v < w for v, w in pairs),
    ]
audit = {
    "rows": len(records),
    "paired_wins_ties_losses": wins,
    "external_weight_contributions_pp": {
        arm: {kind: float(100 * v / 114) for kind, v in counts.items()}
        for arm, counts in per_arm.items()
    },
}
(out / "audit.json").write_text(json.dumps(audit, indent=2) + "\n")
