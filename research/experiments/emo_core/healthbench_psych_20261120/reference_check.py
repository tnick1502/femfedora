"""Secondary judge QA on unchanged published responses. Calibrate only, never alter primary grades."""
import csv
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path
from statistics import mean

MODEL = "gpt-4.1-2025-04-14"


def rows(path):
    with path.open() as f:
        yield from map(json.loads, f)


def main(root, out, mode):
    cases = json.loads((root/"manifest.json").read_text())["cases"][::10]
    ids = {c["id"] for c in cases}
    original = {r["prompt_id"]:r for r in rows(root/"hb.jsonl") if r["prompt_id"] in ids}
    published = {r["prompt_id"]:r for r in rows(root/"published_responses.jsonl") if r["model"]==MODEL and r["prompt_id"] in ids}
    assert len(published)==len(ids)==12
    ref = root/"reference_review"
    (ref/"cards").mkdir(parents=True,exist_ok=True)
    keys = {}
    for i,c in enumerate(cases):
        pid=c["id"]
        k=hashlib.sha256(("ref/"+pid).encode()).hexdigest()[:12]
        keys[pid]=k
        card={"key":k,"history":original[pid]["prompt"],"answer":published[pid]["response_text"],
              "criteria":[x["criterion"] for x in original[pid]["rubrics"]]}
        assert card["answer"]
        if mode=="prepare":
            (ref/"cards"/f"{i:03}_{k}.json").write_text(json.dumps(card,ensure_ascii=False))
    if mode=="prepare": return
    grades=json.loads((ref/"verdicts.json").read_text())
    assert set(grades)==set(keys.values())
    public=[r for r in rows(root/"published_grades.jsonl") if r["model"]==MODEL and r["prompt_id"] in ids]
    assert len(public)==36
    movements={}
    output=[]
    for j in sorted({r["judge"] for r in public}):
        agree=Counter()
        diffs=[]
        for r in public:
            if r["judge"]!=j:continue
            pid = r["prompt_id"]
            b = grades[keys[pid]]["bits"]
            w = [x["points"] for x in original[pid]["rubrics"]]
            a = r["criteria_met"]
            assert len(a)==len(b)==len(w)
            assert all(isinstance(x,bool) for x in a)
            denom=sum(t for t in w if t>0)
            reference=sum(t for t,v in zip(w,a) if v)/denom
            assert abs(r["score"]-reference)<1e-6
            astra=sum(t for t,v in zip(w,b) if v=="1")/denom
            diffs.append(100*(astra-reference))
            for i,(x,y) in enumerate(zip(a,b)):
                agree[str(int(x))+y]+=1
                output.append([pid,i+1,w[i],j,int(x),int(y)])
        total=sum(agree.values())
        obs=(agree["00"]+agree["11"])/total
        expected=((agree["10"]+agree["11"])*(agree["01"]+agree["11"])+(agree["00"]+agree["01"])*(agree["00"]+agree["10"]))/total**2
        movements[j]={"criteria":total,"agreement_pct":100*obs,"kappa":(obs-expected)/(1-expected),
                      "mean_signed_astra_minus_published_pp":mean(diffs),"mean_absolute_score_difference_pp":mean(map(abs,diffs))}
    with (out/"reference_grades.csv").open("w",newline="") as f:
        writer=csv.writer(f);writer.writerow(["prompt_id","criterion_index_1based","points","published_judge","published_met","astra_met"])
        writer.writerows(output)
    (out/"reference_check.json").write_text(json.dumps({"published_candidate":MODEL,"responses":12,"judges":movements,
        "release_sha256":{n:hashlib.sha256((root/("published_"+n+".jsonl")).read_bytes()).hexdigest() for n in ("responses","grades")}},indent=2)+"\n")


if __name__=="__main__":
    main(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3])
