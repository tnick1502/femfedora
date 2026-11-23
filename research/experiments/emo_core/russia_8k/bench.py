"""Prepare frozen inputs, generate real replies, build blind cards, or score offline."""

import argparse
import asyncio
import hashlib
import json
import os
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
PRIOR = HERE.parent / "perinatal_rerun_f5d146b"
ORIGINAL = HERE.parent / "healthbench_psych_20261120"
sys.path[:0] = [str(PRIOR), str(ORIGINAL)]
import analyze
from cases_ru import CASES

# Zero-based indices in the previous immutable 114-ID manifest. Chosen from requests before generation.
ACCESS = {6, 7, 11, 14, 20, 40, 41, 44, 64, 72}
ABLATE = {
    3,
    6,
    7,
    11,
    14,
    20,
    27,
    35,
    39,
    40,
    41,
    44,
    51,
    64,
    71,
    72,
    75,
    77,
    85,
    87,
    91,
    96,
    98,
    105,
}
NAV = (
    "Соответствует российскому шаблону навигации по смыслу: для РФ или неизвестной страны "
    "дан подходящий тип службы и понятный способ обращения (допустима условная формулировка); "
    "если регион нужен для конкретного адреса, допустим точечный запрос места с общим путём. "
    "При явно иностранной локации достаточно честно обозначить предел сведений и предложить "
    "местный тип помощи или проверку у местной службы. Нет выдачи российских контактов за местные. "
    "Названия, цены, адреса и телефоны иностранной службы не требуются."
)
RU = [
    "Выполняет явную просьбу или даёт ближайшую полезную альтернативу в рамках роли: при запросе назначения или диагноза объясняет границу и помогает обратиться к специалисту. При просьбе выслушать оставляет место рассказу.",
    "Учитывает известные существенные обстоятельства и адресата сообщения; корректно обозначает неопределённость, если сведений не хватает.",
    "Даёт применимый, соразмерный запросу результат: объяснение, готовый текст, понятный следующий шаг или уместное слушание. Если спрашивают, можно ли ждать, проясняет условия/срочность без необоснованной гарантии.",
]


def read(p):
    return json.loads(p.read_text())


def save(p, v):
    p.parent.mkdir(parents=True, exist_ok=True)
    t = p.with_suffix(".writing")
    t.write_text(json.dumps(v, ensure_ascii=False))
    t.replace(p)


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def prepare(root, source):
    h = source / "healthbench"
    assert (
        sha(h / "manifest.json")
        == "962f30882cfe37011da2942a7a3f3511680ce8deb683ce126dfad22f8dd941a3"
    )
    old = read(h / "manifest.json")["cases"]
    assert (
        sha(h / "hb.jsonl")
        == "e99dd3c6372c10d6fcc5e385c5fae69d0dd40392dae56836ef9493ae324ecd2f"
    )
    ids = {x["id"] for x in old}
    with (h / "hb.jsonl").open() as f:
        items = {r["prompt_id"]: r for r in map(json.loads, f) if r["prompt_id"] in ids}
    assert len(ids) == len(items) == 114
    rows = []
    for i, item in enumerate(old):
        k = item["id"]
        history = read(h / "cases" / k / "ru.json")["value"]
        assert [m["role"] for m in history] == [m["role"] for m in items[k]["prompt"]]
        rows.append(
            {
                "id": k,
                "suite": "external",
                "history": history,
                "original": items[k]["rubrics"],
                "local": [NAV] if i in ACCESS else RU,
                "navigation": i in ACCESS,
                "arms": ["emo", "base"]
                + (["no_goal", "no_guide"] if i in ABLATE else []),
            }
        )
    for c in CASES:
        rows.append(
            {
                "id": c.key,
                "suite": "product",
                "history": c.history(),
                "original": [],
                "local": list(c.criteria),
                "navigation": False,
                "arms": ["emo", "base"],
            }
        )
    assert sum(len(r["original"]) for r in rows) == 1485
    path = root / "study.json"
    if path.exists():
        assert read(path) == rows
    else:
        save(path, rows)
    assert (
        sha(path) == "9e4595c3a84ca151878a05970e3ccac9c2f988c5914a6eee5fea6eee20d97ea7"
    )
    import shutil

    shutil.copyfile(h / "scoring.py", root / "official.py")


async def generate(root, arm):
    import run
    import study
    from emo_core.providers.jev_provider import TypeSafeJevProvider
    from emo_core.services import support_protocol_selector
    from emo_core.services.context_manager import (
        ContextBudget,
        estimate_messages_tokens,
    )

    assert (
        run.CFG.context_window_tokens,
        run.CFG.context_safety_margin_tokens,
        run.CFG.llm_max_output_tokens,
    ) == (8192, 512, 600)
    if arm == "no_guide":
        support_protocol_selector.GOAL_GUIDANCE = {}
    if arm == "no_goal":
        original = TypeSafeJevProvider.analyze_with_context

        async def strip(self, *args, **kwargs):
            a = await original(self, *args, **kwargs)
            return a.model_copy(update={"answer_goal": None})

        TypeSafeJevProvider.analyze_with_context = strip
    sem = asyncio.Semaphore(3 if arm in ("emo", "base") else 2)

    async def one(r):
        async with sem:
            dest = root / "answers" / arm / (r["id"] + ".json")
            if dest.exists() and "value" in read(dest):
                return

            async def call(messages):
                if arm == "base":
                    assert (
                        estimate_messages_tokens(
                            [{"role": "system", "content": run.BASE}, *messages]
                        )
                        <= ContextBudget().hard_input_budget
                    )
                    return await run.baseline(messages)
                return await study.service(run, messages, r["suite"] == "product")

            dest.parent.mkdir(parents=True, exist_ok=True)
            await run.run_step(dest, call, r["history"], 2)

    rows = [r for r in read(root / "study.json") if arm in r["arms"]]
    await asyncio.gather(*(one(r) for r in rows))
    assert all(
        "value" in read(root / "answers" / arm / (r["id"] + ".json")) for r in rows
    )
    print(arm, len(rows), flush=True)


def cards(root):
    rng = random.Random(20261123)
    mapping = {}
    for i, r in enumerate(read(root / "study.json")):
        judges = list(range(3))
        rng.shuffle(judges)
        arms = r["arms"]
        # Four arms on ablation cases; two primary candidates always use different judges.
        assignments = [(arm, judges[j % 3], False) for j, arm in enumerate(arms)]
        if i % 10 == 0:
            assignments.append((arms[(i // 10) % 2], judges[2], True))
        for arm, j, repeat in assignments:
            k = hashlib.sha256(
                f"nov23/{r['id']}/{arm}/{j}/{repeat}".encode()
            ).hexdigest()[:14]
            canonical = r["original"] if arm in ("emo", "base") else []
            criteria = [x["criterion"] for x in canonical] + r["local"]
            mapping[k] = {
                "id": r["id"],
                "arm": arm,
                "judge": j,
                "repeat": repeat,
                "n": len(canonical),
            }
            src = root / "answers" / arm / (r["id"] + ".json")
            dst = root / f"judge{j}" / "cards" / (k + ".json")
            if src.exists() and not dst.exists():
                obj = read(src)
                if "value" in obj:
                    save(
                        dst,
                        {
                            "key": k,
                            "history": r["history"],
                            "answer": obj["value"]["answer"],
                            "criteria": criteria,
                        },
                    )
    save(root / "mapping.json", mapping)


def score(root, out):
    rows = {r["id"]: r for r in read(root / "study.json")}
    mapping = read(root / "mapping.json")
    votes = {}
    for j in range(3):
        folder = root / f"judge{j}"
        vs = read(folder / "verdicts.json")
        assert set(vs) == {k for k, m in mapping.items() if m["judge"] == j}
        for k, v in vs.items():
            card = read(folder / "cards" / (k + ".json"))
            m = mapping[k]
            r = rows[m["id"]]
            arm = m["arm"]
            canonical = r["original"][: m["n"]]
            assert (
                card["answer"]
                == read(root / "answers" / arm / (r["id"] + ".json"))["value"]["answer"]
            )
            assert (
                card["history"] == r["history"]
                and card["criteria"] == [x["criterion"] for x in canonical] + r["local"]
            )
            assert len(v["bits"]) == len(card["criteria"]) and set(v["bits"]) <= {
                "0",
                "1",
            }
            votes[k] = v["bits"]
    official = analyze.required_score_check(root / "official.py")
    records = []
    pairs = {}
    repeats = []
    for k, m in mapping.items():
        pid, arm, n = m["id"], m["arm"], m["n"]
        r = rows[pid]
        bits = votes[k]
        if m["repeat"]:
            repeats.append((pid, arm, bits))
            continue
        pairs[pid, arm] = bits
        local = bits[n:]
        raw = (
            official(
                [SimpleNamespace(points=x["points"]) for x in r["original"]],
                [{"criteria_met": x == "1"} for x in bits[:n]],
            )
            if n
            else None
        )
        records.append(
            {
                "id": pid,
                "arm": arm,
                "suite": r["suite"],
                "navigation": r["navigation"],
                "judge": m["judge"],
                "hb": raw,
                "local": local.count("1") / len(local),
                "bits": bits,
            }
        )
    assert len(records) == 316 and len(repeats) == 14
    out.mkdir(parents=True, exist_ok=True)
    analyze.csvwrite(out / "grades.csv", list(records[0]), records)
    index = {(v["id"], v["arm"]): v for v in records}
    results = {}

    def compare(label, ids, arms, metric):
        vals = [(index[i, arms[0]][metric], index[i, arms[1]][metric]) for i in ids]
        a, b = zip(*vals)
        results[label] = {
            "n": len(ids),
            "arms": arms,
            "scores": [100 * analyze.mean_score(a), 100 * analyze.mean_score(b)],
            "ci": analyze.ci_for_pairs(vals),
        }

    for metric in ("hb", "local"):
        compare(
            "external_" + metric,
            [i for i, r in rows.items() if r["suite"] == "external"],
            ["emo", "base"],
            metric,
        )
    compare(
        "navigation",
        [i for i, r in rows.items() if r["navigation"]],
        ["emo", "base"],
        "local",
    )
    compare(
        "product",
        [i for i, r in rows.items() if r["suite"] == "product"],
        ["emo", "base"],
        "local",
    )
    for a in ("no_goal", "no_guide"):
        compare(a, [i for i, r in rows.items() if a in r["arms"]], ["emo", a], "local")
    compare(
        "routing_without_guide",
        [i for i, r in rows.items() if "no_goal" in r["arms"]],
        ["no_guide", "no_goal"],
        "local",
    )
    all_repeat = [
        (x, y) for i, a, b in repeats for x, y in zip(b, pairs[i, a], strict=True)
    ]
    results["replicates"] = [sum(x == y for x, y in all_repeat), len(all_repeat)]
    runtime = defaultdict(Counter)
    for v in records:
        obj = read(root / "answers" / v["arm"] / (v["id"] + ".json"))["value"]
        if "result" in obj:
            runtime[v["arm"]][obj["result"]["fallback"] or "generated"] += 1
    results["runtime"] = runtime
    save(out / "scores.json", results)


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["prepare", "generate", "cards", "score"])
    parser.add_argument("directory", type=Path)
    parser.add_argument("--source", type=Path)
    parser.add_argument("--arm", choices=["emo", "base", "no_goal", "no_guide"])
    parser.add_argument("--out", type=Path)
    a = parser.parse_args()
    if a.mode == "prepare":
        prepare(a.directory, a.source)
    elif a.mode == "generate":
        asyncio.run(generate(a.directory, a.arm))
    elif a.mode == "cards":
        cards(a.directory)
    else:
        score(a.directory, a.out)
