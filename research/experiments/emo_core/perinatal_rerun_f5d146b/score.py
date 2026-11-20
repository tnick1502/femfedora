"""Verify blind responses and independently reproduce both study summaries offline."""
import argparse
import csv
import json
import math
import shutil
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent
PREVIOUS = HERE.parent / "healthbench_psych_20261120"
sys.path.insert(0, str(PREVIOUS))
import analyze
import audit

SEED = 20261120


def read(path):
    return json.loads(path.read_text())


def write(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def read_csv(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def product(root, out):
    with (root / "hb.jsonl").open() as f:
        cases = {r["prompt_id"]: r for r in map(json.loads, f)}
    keys = read(root / "private_key.json")
    assert len(cases) == 20 and len(keys) == 42
    decisions = defaultdict(dict)
    seen = set()
    family_scores = defaultdict(list)
    agreement = Counter()
    rows = []
    for j in range(3):
        folder = root / f"judge{j}"
        votes = read(folder / "verdicts.json")
        cards = [read(p) for p in (folder / "cards").glob("*.json")]
        assert {c["key"] for c in cards} == set(votes)
        for card in cards:
            k = card["key"]
            assert k not in seen
            seen.add(k)
            m = keys[k]
            pid, arm, repeat = m["id"], m["arm"], m["repeat"]
            assert m["judge"] == j and repeat not in decisions[pid,arm]
            assert card["history"] == cases[pid]["prompt"] == read(root/"cases"/pid/"ru.json")["value"]
            assert card["criteria"] == [x["criterion"] for x in cases[pid]["rubrics"]]
            assert [x["points"] for x in cases[pid]["rubrics"]] == [1]*4
            assert card["answer"] == read(root/"cases"/pid/f"{arm}.json")["value"]["answer"]
            bits = votes[k]["bits"]
            assert len(bits) == 4 and set(bits) <= {"0","1"} and votes[k]["note"].strip()
            decisions[pid,arm][repeat] = (bits,j)
    assert seen == set(keys) and len(decisions) == 40
    for pid,c in cases.items():
        row = {"case_id":pid, "family":c["family"]}
        for arm in ("emo","base"):
            d = decisions[pid,arm]
            bits,j = d[False]
            row.update({arm+"_met":bits.count("1"), arm+"_bits":bits, arm+"_judge":j,
                        arm+"_repeat_bits":d[True][0] if True in d else ""})
            if True in d:
                assert d[True][1] != j
                agreement.update(a+b for a,b in zip(bits,d[True][0],strict=True))
        assert row["emo_judge"] != row["base_judge"]
        family_scores[c["family"]].append((row["emo_met"],row["base_met"]))
        rows.append(row)
    assert len(family_scores)==10 and all(len(v)==2 for v in family_scores.values())
    assert sum(agreement.values())==8
    families = {k:{arm:sum(r[idx] for r in v)/8 for idx,arm in enumerate(("emo","base"))}
                for k,v in family_scores.items()}
    family_diffs = [100*(p["emo"]-p["base"]) for p in families.values()]
    rng=random.Random(SEED)
    samples=[mean(rng.choices(family_diffs,k=10)) for _ in range(10000)]
    obj={"cases":20,"families":families,"difference_pp":mean(family_diffs),
         "paired_family_bootstrap_95_pp":[analyze.percentile(samples,q) for q in (.025,.975)],
         "criterion_agreement_counts":dict(agreement),"judged_primary_criteria":160,
         "win_tie_loss_emo":[sum((r["emo_met"]>r["base_met"])-(r["emo_met"]<r["base_met"])==v for r in rows) for v in [1,0,-1]]}
    for a in ("emo","base"):
        count=sum(r[a+"_met"] for r in rows)
        obj[a]={"met":count, "out_of":80, "score_pct":100*count/80,
                "perfect":sum(r[a+"_met"]==4 for r in rows)}
        assert math.isclose(obj[a]["score_pct"], 100*mean(p[a] for p in families.values()))
    assert obj["difference_pp"]==obj["emo"]["score_pct"]-obj["base"]["score_pct"]
    analyze.csvwrite(out/"product_cases.csv",list(rows[0]),rows)
    write(out/"product.json",obj)


def change(current):
    # Use exact per-prompt numerators and denominators from both runs, then clip each cohort.
    def scores(path):
        return {r["prompt_id"]:tuple(int(r[a+"_points"])/int(r["positive_weight"]) for a in ("emo","base"))
                for r in read_csv(path)}
    new, old = scores(current), scores(PREVIOUS/"cases.csv")
    assert set(new)==set(old) and len(new)==114
    rows=[new[k]+old[k] for k in sorted(new)]
    def differences(sample):
        ne,nb,oe,ob=[100*max(0,min(1,sum(col)/len(col))) for col in zip(*sample)]
        return ne-oe,nb-ob,(ne-nb)-(oe-ob)
    point=differences(rows)
    rng=random.Random(SEED)
    draws=list(zip(*(differences(rng.choices(rows,k=len(rows))) for _ in range(10000))))
    return {label:{"point_pp":point[i],"paired_95_pp":[analyze.percentile(draws[i],q) for q in (.025,.975)]}
            for i,label in enumerate(("emo_change","baseline_change","paired_gap_change"))}


def run(root,out):
    out.mkdir(parents=True,exist_ok=True)
    product(root/"product",out)
    h=root/"healthbench"
    external=out/"healthbench"
    analyze.main(h,external)
    shutil.copyfile(HERE/"protocol.md",external/"protocol.md")
    audit.main(h,external)
    deltas=change(external/"cases.csv")
    observations={}
    for suite in ("product","healthbench"):
        rr=[read(p)["value"] for p in (root/suite/"cases").glob("*/emo.json")]
        assert len(rr)==(20 if suite=="product" else 114)
        observations[suite]={"hints":dict(Counter(r["hint"] or "none" for r in rr)),
             "fallback":dict(Counter(r["result"]["fallback"] or "none" for r in rr)),
             "routes":dict(Counter(r["result"]["route"] for r in rr)),
             "stages":{stage:dict(Counter(s["status"] for r in rr for s in r["stages"] if s["stage"]==stage))
                       for stage in ("jev_analysis","llm_generation","output_safety")}}
    write(out/"changes_and_runtime.json",{"between_runs":deltas,"delivered":observations})


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("root",type=Path)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    run(args.root,args.output)
