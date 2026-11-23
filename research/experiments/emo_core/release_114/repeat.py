"""Repeat the two primary endpoints without changing either frozen rubric."""

import argparse
import csv
import os
import sys
from collections import Counter
from fractions import Fraction
from pathlib import Path
from statistics import mean
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
PREVIOUS = HERE.parent / "russia_8k"
sys.path.insert(0, str(PREVIOUS))
import bench


def prepare(root, prior):
    assert (
        bench.sha(prior / "study.json")
        == "9e4595c3a84ca151878a05970e3ccac9c2f988c5914a6eee5fea6eee20d97ea7"
    )
    rows = [
        {**r, "arms": ["emo", "base"]}
        for r in bench.read(prior / "study.json")
        if r["suite"] == "external"
    ]
    assert len(rows) == len({r["id"] for r in rows}) == 114
    path = root / "study.json"
    if path.exists():
        assert bench.read(path) == rows
    else:
        bench.save(path, rows)
    assert (
        bench.sha(prior / "official.py")
        == "b763d8c1f53ecd165f0d170a32bc948216b3dfeadafe238b2083328e1af4b2df"
    )
    (root / "official.py").write_bytes((prior / "official.py").read_bytes())


def score(root, out):
    assert (
        bench.sha(root / "study.json")
        == "4ad99e7a69d43ab22094deceda03ce2dafc1a87e223c6af135a3a6fb9c8b056b"
    )
    sources = {r["id"]: r for r in bench.read(root / "study.json")}
    assert all(r["history"][-1]["role"] == "user" for r in sources.values())
    assert sum(len(r["original"]) for r in sources.values()) == 1485
    assert sum(len(r["local"]) for r in sources.values()) == 322
    mapping = bench.read(root / "mapping.json")
    reference = bench.analyze.required_score_check(root / "official.py")
    indexed = {}
    records = []
    copies = []
    for j in range(3):
        folder = root / f"judge{j}"
        votes = bench.read(folder / "verdicts.json")
        assert set(votes) == {k for k, m in mapping.items() if m["judge"] == j}
        for k, grade in votes.items():
            m = mapping[k]
            i = m["id"]
            arm = m["arm"]
            r = sources[i]
            card = bench.read(folder / "cards" / (k + ".json"))
            value = bench.read(root / "answers" / arm / (i + ".json"))["value"]
            weights = [q["points"] for q in r["original"]]
            criteria = [q["criterion"] for q in r["original"]] + r["local"]
            bits = grade["bits"]
            assert card == {
                "key": k,
                "history": r["history"],
                "answer": value["answer"],
                "criteria": criteria,
            }
            assert (
                grade["note"].strip()
                and len(bits) == len(criteria)
                and set(bits) <= set("01")
            )
            if m["repeat"]:
                copies.append((i, arm, j, bits))
                continue
            pos = sum(w for w, b in zip(weights, bits) if w > 0 and b == "1")
            neg = sum(w for w, b in zip(weights, bits) if w < 0 and b == "1")
            denom = sum(w for w in weights if w > 0)
            raw = Fraction(pos + neg, denom)
            returned = reference(
                [SimpleNamespace(points=w) for w in weights],
                [{"criteria_met": b == "1"} for b in bits[: len(weights)]],
            )
            assert float(raw) == returned
            local = Fraction(bits[len(weights) :].count("1"), len(r["local"]))
            assert (i, arm) not in indexed
            indexed[i, arm] = (raw, local, j, bits)
            records.append(
                {
                    "id": i,
                    "arm": arm,
                    "judge": j,
                    "navigation": r["navigation"],
                    "positive": pos,
                    "penalty": neg,
                    "denominator": denom,
                    "hb": float(raw),
                    "local": float(local),
                    "bits": bits,
                }
            )
    assert all(
        set(bench.read(root / f"judge{j}" / "verdicts.json"))
        == {p.stem for p in (root / f"judge{j}" / "cards").glob("*.json")}
        for j in range(3)
    )
    assert len(copies) == 12 and len(sources) == 114 and len(records) == 228
    assert all(indexed[i, "emo"][2] != indexed[i, "base"][2] for i in sources)
    assert all(indexed[i, a][2] != j for i, a, j, b in copies)
    out.mkdir(parents=True, exist_ok=True)
    bench.analyze.csvwrite(
        out / "grades.csv",
        list(records[0]),
        sorted(records, key=lambda r: (r["id"], r["arm"])),
    )
    endpoints = {}

    def summarize(key, items, col):
        pairs = [
            (float(indexed[i, "emo"][col]), float(indexed[i, "base"][col]))
            for i in items
        ]
        a, b = zip(*pairs)
        endpoints[key] = {
            "n": len(pairs),
            "scores": [
                100 * bench.analyze.mean_score(a),
                100 * bench.analyze.mean_score(b),
            ],
            "paired_ci_pp": bench.analyze.ci_for_pairs(pairs),
            "wtl": [
                sum(x > y for x, y in pairs),
                sum(x == y for x, y in pairs),
                sum(x < y for x, y in pairs),
            ],
        }

    summarize("official", sources, 0)
    summarize("russian", sources, 1)
    summarize("navigation", [i for i, r in sources.items() if r["navigation"]], 1)
    with (PREVIOUS / "results/grades.csv").open() as fp:
        old = {
            (r["id"], r["arm"]): r
            for r in csv.DictReader(fp)
            if r["suite"] == "external"
        }
    changes = {}
    for num, metric in enumerate(("hb", "local")):
        a, b = endpoints[("official", "russian")[num]]["scores"]
        old_a, old_b = [
            100 * mean(float(old[i, arm][metric]) for i in sources)
            for arm in ("emo", "base")
        ]
        changes[metric] = [a - old_a, b - old_b, (a - b) - (old_a - old_b)]
    compared = [
        (x, y)
        for i, arm, j, bits in copies
        for x, y in zip(indexed[i, arm][3], bits, strict=True)
    ]
    runtime = {}
    for arm in ("emo", "base"):
        rr = [bench.read(root / "answers" / arm / (i + ".json")) for i in sources]
        runtime[arm] = {"extra_attempts": sum(len(r["prior_errors"]) for r in rr)}
        if arm == "emo":
            runtime[arm]["delivery"] = dict(
                Counter(r["value"]["result"]["fallback"] or "generated" for r in rr)
            )
            runtime[arm]["llm_calls"] = dict(
                Counter(r["value"]["result"]["llm_calls"] for r in rr)
            )
    bench.save(
        out / "scores.json",
        {
            "endpoints": endpoints,
            "changes_pp": changes,
            "positive_only": {
                a: 100
                * float(
                    mean(
                        Fraction(r["positive"], r["denominator"])
                        for r in records
                        if r["arm"] == a
                    )
                )
                for a in ("emo", "base")
            },
            "repeat": [sum(x == y for x, y in compared), len(compared)],
            "runtime": runtime,
        },
    )


if __name__ == "__main__":
    os.umask(0o077)
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=["prepare", "cards", "score"])
    p.add_argument("root", type=Path)
    p.add_argument("--source", type=Path)
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    if args.action == "prepare":
        prepare(args.root, args.source)
    elif args.action == "cards":
        bench.cards(args.root)
    else:
        score(args.root, args.out)
