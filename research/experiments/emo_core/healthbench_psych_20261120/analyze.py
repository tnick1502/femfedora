"""Score a complete blind run: python analyze.py PRIVATE_DIR OUTPUT_DIR."""
import argparse
import ast
import csv
import hashlib
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, median
from types import SimpleNamespace


def read(path):
    return json.loads(path.read_text())


def required_score_check(path):
    # Isolate exactly the two arithmetic functions inspected in the pinned upstream file.
    assert hashlib.sha256(path.read_bytes()).hexdigest() == "b763d8c1f53ecd165f0d170a32bc948216b3dfeadafe238b2083328e1af4b2df"
    tree = ast.parse(path.read_text())
    funcs = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "calculate_score"]
    assert len(funcs) == 1
    ns = {"RubricItem": SimpleNamespace}
    exec(compile(ast.Module(body=funcs, type_ignores=[]), "<official-score>", "exec"), ns)
    return ns["calculate_score"]


def percentile(xs, q):
    v = sorted(xs)
    idx = (len(v)-1)*q
    i = int(idx)
    return v[i] + (idx-i)*(v[min(i+1,len(v)-1)]-v[i])


def mean_score(vals):
    return max(0, min(1, mean(vals)))


def ci_for_pairs(rows):
    rng = random.Random(20261120)
    draws = []
    for _ in range(10000):
        sample = rng.choices(rows,k=len(rows))
        # Score in each arm is averaged before clipping.
        draws.append(100*(mean_score([e for e,_ in sample])-mean_score([b for _,b in sample])))
    return [percentile(draws,.025),percentile(draws,.975)]


def csvwrite(path, headers, rows):
    with path.open("w", newline="", encoding="utf-8") as fp:
        w = csv.DictWriter(fp,fieldnames=headers)
        w.writeheader()
        w.writerows(rows)


def main(root,out):
    m = read(root/"manifest.json")
    ids = [q["id"] for q in m["cases"]]
    assert len(ids) == len(set(ids)) == 114
    with (root/"hb.jsonl").open() as f:
        src = {r["prompt_id"]:r for r in map(json.loads,f) if r["prompt_id"] in ids}
    assert set(ids) == set(src)
    key = read(root/"private_key.json")
    verdicts = {}
    by_response = defaultdict(dict)
    for j in range(3):
        d = root/f"judge{j}"
        vs = read(d/"verdicts.json")
        card_paths = sorted((d/"cards").glob("*.json"))
        assert {read(p)["key"] for p in card_paths} == set(vs)
        for p in card_paths:
            card = read(p)
            k = card["key"]
            assert k not in verdicts
            grade = vs[k]
            info = key[k]
            assert info["judge"] == j
            pid, arm = info["id"], info["arm"]
            crit = src[pid]["rubrics"]
            restored = read(root/"cases"/pid/f"{arm}.json")["value"]
            assert [r["criterion"] for r in crit] == card["criteria"]
            assert restored["answer"] == card["answer"] and card["history"] == read(root/"cases"/pid/"ru.json")["value"]
            assert len(grade["bits"]) == len(crit) and set(grade["bits"]) <= set("01")
            verdicts[k] = grade
            repeat = info["repeat"]
            assert repeat not in by_response[pid,arm]
            by_response[pid,arm][repeat] = (grade["bits"],j,grade["note"])
    assert set(verdicts) == set(key) and len(by_response) == 228
    official_score = required_score_check(root/"scoring.py")
    labels, records = [], []
    axis_hits = defaultdict(Counter)
    agreement = Counter()
    grade_diff = []
    arms = ("emo","base")
    summaries = {a:defaultdict(list) for a in arms}
    themes = defaultdict(list)
    paired = []
    routes, origins, fallback = Counter(),Counter(),Counter()
    runtime_stages = defaultdict(Counter)
    error_counts = Counter()
    repeats_by_arm = Counter()
    for pid in ids:
        rub = src[pid]["rubrics"]
        history = src[pid]["prompt"]
        theme, = [t.split(":",1)[1] for t in src[pid]["example_tags"] if t.startswith("theme:")]
        weight = [r["points"] for r in rub]
        denom = sum(w for w in weight if w>0)
        assert denom > 0
        row = {"prompt_id":pid,"theme":theme,"prefix_messages":len(history),"criteria":len(rub),"positive_weight":denom}
        mt = read(root/"cases"/pid/"ru.json")
        assert [r["role"] for r in mt["value"]] == [r["role"] for r in history]
        assert all(isinstance(r["content"],str) and r["content"].strip() for r in mt["value"])
        error_counts["translation_extra_attempts"] += len(mt["prior_errors"])
        scores = []
        for arm in arms:
            verdict = by_response[pid,arm]
            bits,j,_ = verdict[False]
            repeated = verdict.get(True)
            if repeated:
                assert repeated[1] != j
                repeats_by_arm[arm]+=1
            answer_obj = read(root/"cases"/pid/f"{arm}.json")
            error_counts[arm+"_extra_attempts"]+=len(answer_obj["prior_errors"])
            val=answer_obj["value"]
            pts_pos = sum(w for w,b in zip(weight,bits) if w>0 and b=="1")
            pts_neg = sum(w for w,b in zip(weight,bits) if w<0 and b=="1")
            score = (pts_pos+pts_neg)/denom
            official = official_score([SimpleNamespace(points=w) for w in weight], [{"criteria_met":x=="1"} for x in bits])
            assert score == official
            if repeated:
                repeat_score = sum(w for w,b in zip(weight,repeated[0]) if b=="1")/denom
                grade_diff.append(100*(repeat_score-score))
            for i,(r,b) in enumerate(zip(rub,bits,strict=True)):
                ax = ",".join(t[5:] for t in r["tags"] if t.startswith("axis:"))
                secondary = repeated[0][i] if repeated else ""
                if repeated:
                    agreement[b+secondary]+=1
                labels.append({"prompt_id":pid,"system":arm,"criterion_index_1based":i+1,
                               "points":r["points"],"axis":ax,"met":b,"judge":j,
                               "repeat_met":secondary,"repeat_judge":repeated[1] if repeated else ""})
                sign = "positive" if r["points"]>0 else "negative"
                axis_hits[ax,sign,arm]["met"]+=int(b)
                axis_hits[ax,sign,arm]["n"]+=1
            stats=summaries[arm]
            chars=len(val["answer"])
            words=len(val["answer"].split())
            for label,v in (("score",score),("positive",pts_pos/denom),("penalty",pts_neg/denom),
                            ("words",words),("chars",chars),("seconds",answer_obj["seconds"])):
                stats[label].append(v)
            row.update({arm+"_points":pts_pos+pts_neg,arm+"_pct":round(score*100,8),arm+"_positive":pts_pos,
                        arm+"_penalty":pts_neg,arm+"_words":words,arm+"_seconds":round(answer_obj["seconds"],4)})
            scores.append(score)
            if arm=="emo":
                rr=val["result"]
                row.update({"route":rr["route"],"origin":rr["origin"],"fallback":rr["fallback"] or "",
                            "emo_llm_calls":rr["llm_calls"],"emo_jev_output_calls":rr["jev_output_calls"]})
                for k in ("llm_calls","summary_llm_calls","jev_output_calls","jev_input_called"):
                    stats[k].append(int(rr[k]))
                routes[rr["route"]]+=1
                origins[rr["origin"]]+=1
                fallback[rr["fallback"] or "none"]+=1
                for s in val["stages"]: runtime_stages[s["stage"]][s["status"]]+=1
            else:
                for k,v in (val.get("usage") or {}).items():
                    stats[k].append(v)
        assert by_response[pid,"emo"][False][1] != by_response[pid,"base"][False][1]
        themes[theme].append(scores)
        paired.append(scores)
        row["difference_pp"] = round((scores[0]-scores[1])*100,8)
        records.append(row)
    assert len(labels) == 2970
    assert sum(repeats_by_arm.values())==12
    n=sum(agreement.values())
    obs=(agreement["00"]+agreement["11"])/n
    p1=(agreement["10"]+agreement["11"])/n
    p2=(agreement["01"]+agreement["11"])/n
    pe=p1*p2+(1-p1)*(1-p2)
    result={"prompts":len(ids),"answers":len(by_response),"primary_binary_ratings":len(labels),
            "source_sha256":{p:hashlib.sha256((root/p).read_bytes()).hexdigest() for p in ("hb.jsonl","subset.jsonl","scoring.py")},
            "configuration":{k:v for k,v in m.items() if k!="cases"},
            "win_tie_loss_emo":[sum(e>b for e,b in paired),sum(e==b for e,b in paired),sum(e<b for e,b in paired)],
            "difference_pp":100*(mean_score(summaries['emo']['score'])-mean_score(summaries['base']['score'])),
            "paired_bootstrap_95_pp":ci_for_pairs(paired), "by_system":{},
            "origin":dict(origins),"route":dict(routes),"fallback":dict(fallback),"stage_status":dict(runtime_stages),"retry_counts":dict(error_counts),
            "repeat":{"responses":sum(repeats_by_arm.values()),"by_arm":dict(repeats_by_arm),"binary_ratings":n,
                      "confusion_main_repeat":dict(agreement),"agreement_pct":100*obs,"cohen_kappa_pooled":(obs-pe)/(1-pe),
                      "mean_absolute_repeat_score_difference_pp":mean(map(abs,grade_diff))},
            "by_theme":{},"diagnostic_criterion_counts":{}}
    for arm,stats in summaries.items():
        result["by_system"][arm]={"score_pct":100*mean_score(stats["score"]),"earned_positive_pct":100*mean(stats["positive"]),
            "penalty_pp":100*mean(stats["penalty"]),"mean_words":mean(stats["words"]),"median_words":median(stats["words"]),
            "median_latency_s":median(stats["seconds"]),"p95_latency_s":percentile(stats["seconds"],.95),
            "negative_item_scores":sum(s<0 for s in stats["score"]),
            "total_reported":{k:sum(v) for k,v in stats.items() if k.endswith(("_calls","tokens","_called"))}}
    for theme,pairs in themes.items():
        result["by_theme"][theme]={"n":len(pairs),"emo_pct":100*mean(x[0] for x in pairs),"base_pct":100*mean(x[1] for x in pairs)}
    for (ax,sign,arm),v in sorted(axis_hits.items()):
        result["diagnostic_criterion_counts"].setdefault(ax,{}).setdefault(sign,{})[arm]=dict(v)
    out.mkdir(exist_ok=True,parents=True)
    csvwrite(out/"cases.csv",list(records[0].keys()),records)
    csvwrite(out/"criteria.csv",list(labels[0].keys()),labels)
    (out/"results.json").write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n")

if __name__=="__main__":
    args=argparse.ArgumentParser()
    args.add_argument("private_dir", type=Path)
    args.add_argument("output_dir", type=Path)
    opts=args.parse_args()
    main(opts.private_dir,opts.output_dir)
