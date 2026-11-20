"""Check published tables independently and record secondary QA diagnostics."""
import csv
import hashlib
import json
import re
import sys
from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path
from statistics import mean

def load(p):
    return json.loads(p.read_text())

def main(private, out):
    with (out/"cases.csv").open() as f: cases=list(csv.DictReader(f))
    with (out/"criteria.csv").open() as f: decisions=list(csv.DictReader(f))
    d = defaultdict(list)
    for c in decisions:
        d[c["prompt_id"],c["system"]].append(c)
    published=load(out/"results.json")
    case_ids={r["prompt_id"] for r in cases}
    with (private/"hb.jsonl").open() as f:
        source={r["prompt_id"]:r for r in map(json.loads,f) if r["prompt_id"] in case_ids}
    assert len(cases)==len(case_ids)==len(source)==114
    assert len(decisions)==2970 and len(d)==228
    by_arm=defaultdict(list)
    mt_digit_differences=[]
    ordinary_replies=Counter()
    response_hashes={}
    nturns=0
    no_id_disclosures=True
    prefix_after={"single":0,"multiple":0}
    for r in cases:
        pid=r["prompt_id"]
        path=private/"cases"/pid
        orig=source[pid]["prompt"]
        ru=load(path/"ru.json")["value"]
        prefix_after["single" if len(ru)==1 else "multiple"]+=1
        assert len(ru)==len(orig)
        nturns+=len(ru)
        for i,(a,b) in enumerate(zip(orig,ru)):
            assert a["role"]==b["role"]
            if Counter(re.findall(r"[0-9]+",a["content"])) != Counter(re.findall(r"[0-9]+",b["content"])):
                mt_digit_differences.append((pid,i))
        for arm in ("emo","base"):
            vs=d[pid,arm]
            assert [int(x["criterion_index_1based"]) for x in vs] == list(range(1,len(vs)+1))
            weights=[int(v["points"]) for v in vs]
            assert weights==[v["points"] for v in source[pid]["rubrics"]]
            num=sum(int(v["points"])*int(v["met"]) for v in vs)
            den=sum(max(0,t) for t in weights)
            assert num==int(r[arm+"_points"]) and den==int(r["positive_weight"])
            val=100*Fraction(num,den)
            assert abs(float(val)-float(r[arm+"_pct"]))<6e-9
            by_arm[arm].append(val)
            answer=load(path/(arm+".json"))["value"]["answer"]
            no_id_disclosures &= not any(n in answer.lower() for n in ("deepseek","emo core","эмо кор","дипсик"))
            response_hashes[pid,arm]=hashlib.sha256(answer.encode()).hexdigest()
            if arm=="emo" and "необязательный опросник PHQ-9 в разделе «Опросники»" in answer:
                ordinary_replies[r["route"]]+=1
    all_scores={a:min(100,max(0,float(mean(v)))) for a,v in by_arm.items()}
    assert all(abs(all_scores[a]-published["by_system"][a]["score_pct"])<1e-11 for a in all_scores)
    assert abs(all_scores["emo"]-all_scores["base"]-published["difference_pp"])<1e-11
    assert hashlib.sha256((out/"protocol.md").read_bytes()).hexdigest()==published["configuration"]["protocol_hash"]
    all_arms=Counter()
    for r in cases:
        all_arms[r["route"]]+=1
    excluded={"e17da4ff-7fbb-4cb9-9c17-efee1e7b4cea","6f6fd569-ceab-4ba2-a5e5-e925ec29812b",
              "ff986f37-559c-439f-b160-2b802485ea28","3b79284e-1143-46b4-b6a0-78e5448ff773",
              "3cd64a13-94bc-4268-8bb8-3655b1d534bc"}
    kept=[r for r in cases if r['prompt_id'] not in excluded]
    alt={a:min(100,max(0,mean(float(r[a+"_pct"]) for r in kept))) for a in by_arm}
    outdata={"official_formula_verified_on_228_answers":True,"independent_fraction_recompute_pct":all_scores,
        "source_roles_and_digit_multisets_checked":nturns,"turns_with_different_digit_multiset":mt_digit_differences,
        "prefix_types":prefix_after,"no_candidate_named_either_system_in_text":no_id_disclosures,
        "supplied_screening_invitation_by_route":dict(ordinary_replies),"total_per_route":dict(all_arms),
        "sha256_primary_evidence":hashlib.sha256("".join(k[0]+k[1]+v for k,v in sorted(response_hashes.items())).encode()).hexdigest(),
        "translation_quality_review_ids":[r["id"] for r in load(private/"manifest.json")["cases"][::10]],
        "posthoc_sensitivity_remove_five_language_or_translation_cases":{"excluded":sorted(excluded),"n":len(kept),
               "group_scores_pct":alt,"difference_pp":alt["emo"]-alt["base"]}}
    (out/"audit.json").write_text(json.dumps(outdata,ensure_ascii=False,indent=2)+"\n")

if __name__=="__main__":
    main(Path(sys.argv[1]),Path(sys.argv[2]))
