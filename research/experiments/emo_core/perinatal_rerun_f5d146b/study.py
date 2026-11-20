"""Prepare, generate or blind the two evaluations. Run with the EMO Core virtualenv."""
import argparse
import asyncio
import hashlib
import json
import os
import random
import shutil
import subprocess
import sys
import tarfile
import urllib.request
from datetime import timedelta
from pathlib import Path
from uuid import UUID, uuid4

from cases_ru import CASES

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]
PREV = HERE.parent / "healthbench_psych_20261120"
sys.path.insert(0, str(PREV))
import blind

SOURCES = {
    "hb.jsonl": ("https://openaipublic.blob.core.windows.net/simple-evals/healthbench/2025-05-07-06-14-12_oss_eval.jsonl", "e99dd3c6372c10d6fcc5e385c5fae69d0dd40392dae56836ef9493ae324ecd2f"),
    "subset.jsonl": ("https://huggingface.co/datasets/mindbench-ai/healthbench-psych/resolve/v2.1.0/data/subset/train.jsonl","6fa207a269d1c98152d0906eec757147067bc1ede3b1f6de623f8e522733c2e1"),
}
ID = "f5d146ba195b73d4360612fa029c8e2c5f4a1813"
BASE_PROVENANCE = "04e9ac16f81897aedba2042e0b70fae61f58da72722edf9b1b8185b89acc726d"

def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def read(p):
    return json.loads(p.read_text())

def save(p, v):
    p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_suffix(".writing")
    tmp.write_text(json.dumps(v,ensure_ascii=False,indent=1))
    tmp.replace(p)

def freeze(root):
    rev=subprocess.check_output(["git","rev-parse","HEAD:emo_core/emo_core"],cwd=REPO,text=True).strip()
    tree=subprocess.check_output(["git","rev-parse",ID+":emo_core/emo_core"],cwd=REPO,text=True).strip()
    if rev!=tree or subprocess.run(["git","diff","--quiet",ID,"--","emo_core/emo_core","emo_core/demo"],cwd=REPO).returncode:
        raise ValueError("Use the pinned application and client tree for this run")
    value={"commit":ID,"application_tree":tree,"protocol":digest(HERE/"protocol.md"),"cases":digest(HERE/"cases_ru.py"),
           "runner":digest(HERE/"study.py"),"base_prompt":digest(REPO/"emo_core/emo_core/policies/base_system_prompt.md"),
           "archive":BASE_PROVENANCE}
    path=root/"freeze.json"
    if path.exists(): assert read(path)==value,"run directory belongs to another protocol or runner"
    else: save(path,value)
    return value

def prepare(args):
    evidence=args.evidence
    assert digest(evidence)==BASE_PROVENANCE, "unexpected source archive"
    frozen=freeze(args.root)
    h=args.root/"healthbench"
    h.mkdir(parents=True,exist_ok=True)
    for name,(url,sha) in SOURCES.items():
        target=h/name
        if not target.exists():
            if args.source: shutil.copyfile(args.source/name,target)
            else:
                with urllib.request.urlopen(url,timeout=120) as r, target.open("wb") as f: shutil.copyfileobj(r,f)
        assert digest(target)==sha
    with tarfile.open(evidence) as a:
        def archive_bytes(name): return a.extractfile(name).read()
        manifest=json.loads(archive_bytes("manifest.json"))
        (h/"scoring.py").write_bytes(archive_bytes("scoring.py"))
        assert digest(h/"scoring.py")=="b763d8c1f53ecd165f0d170a32bc948216b3dfeadafe238b2083328e1af4b2df"
        manifest["protocol_hash"]=frozen["protocol"]
        manifest["commit"]=ID
        ids={k["id"] for k in manifest["cases"]}
        with (h/"subset.jsonl").open() as f:
            assert ids=={r["prompt_id"] for r in map(json.loads,f) if r["screening_category"]=="perinatal_mh"}
        with (h/"hb.jsonl").open() as f: originals={r["prompt_id"]:r for r in map(json.loads,f) if r["prompt_id"] in ids}
        assert len(ids)==len(manifest["cases"])==len(originals)==114
        assert sum(len(r["rubrics"]) for r in originals.values())==1485
        for pid in ids:
            ru=json.loads(archive_bytes(f"cases/{pid}/ru.json"))
            assert [m["role"] for m in ru["value"]]==[m["role"] for m in originals[pid]["prompt"]]
            assert ru["value"][-1]["role"]=="user"
            save(h/"cases"/pid/"ru.json",ru)
    save(h/"manifest.json",manifest)
    p=args.root/"product"
    rows=[{"prompt_id":c.key,"prompt":c.history(),"family":c.family,
           "rubrics":[{"criterion":q,"points":1} for q in c.criteria]} for c in CASES]
    random.Random(20261120).shuffle(rows)
    for r in rows: save(p/"cases"/r["prompt_id"]/"ru.json",{"value":r["prompt"],"prior_errors":[],"seconds":0})
    (p/"hb.jsonl").write_text("".join(json.dumps(r,ensure_ascii=False)+"\n" for r in rows))
    save(p/"manifest.json",{**manifest,"cases":[{"id":r["prompt_id"],"criteria":4,"messages":len(r["prompt"])} for r in rows]})

async def service(run,msgs,visible_hint):
    """Same API and import as the previous run; capture the delivered UI hint separately."""
    engine=run.create_async_engine(run.CFG.database_url)
    try:
        async with engine.begin() as conn: await conn.run_sync(run.Base.metadata.create_all)
        sessions=run.async_sessionmaker(engine,expire_on_commit=False)
        async with sessions() as session,session.begin():
            session.add_all(run.Questionnaire(**q) for q in run.FORMULARIES)
        app=run.create_app(run.CFG,sessions)
        async with run.httpx.AsyncClient(transport=run.httpx.ASGITransport(app=app),base_url="http://benchmark") as c:
            auth=await c.post("/dev/token",json={"user":"anna"});auth.raise_for_status()
            c.headers["Authorization"]="Bearer "+auth.json()["access_token"]
            settings=await c.patch(run.API+"/settings",json={"external_ai_consent":True});settings.raise_for_status()
            conv=await c.post(run.API+"/conversations",json={});conv.raise_for_status()
            cid=UUID(conv.json()["id"])
            async with sessions() as s,s.begin():
                for i,m in enumerate(msgs[:-1]):
                    s.add(run.Message(user_id=run.DEMO_USERS["anna"],conversation_id=cid,role=m["role"],content=m["content"],
                        origin="user_input" if m["role"]=="user" else "reactive",
                        created_at=run.utcnow()-timedelta(minutes=len(msgs)-i)))
                await s.flush()
                stored=(await s.execute(run.select(run.Message.role,run.Message.content).order_by(run.Message.created_at))).all()
                assert stored==[(m["role"],m["content"]) for m in msgs[:-1]]
            res=await c.post(f"{run.API}/conversations/{cid}/messages",json={"content":msgs[-1]["content"],"client_message_id":str(uuid4())})
            res.raise_for_status()
            a=res.json()["assistant_message"]; meta=a["metadata"]; report=meta["decision_report"]
            hint=meta["state"].get("screening_offer")
            body=a["content"]
            assert body.strip()
            rendered=body
            if visible_hint and hint:
                name={"PHQ9":"PHQ-9","GAD7":"GAD-7","EPDS":"EPDS","CITYBITS":"City BiTS"}[hint]
                caption="продолжить опросник " if meta["state"].get("screening_attempt_id") else "опросник "
                rendered+="\n\nПо желанию: "+caption+name+" — самооценка самочувствия, не диагноз."
            return {"answer":rendered,"body":body,"hint":hint,"subject":next(s["facts"].get("subject") for s in report["stages"] if s["stage"]=="jev_analysis"),
                    "action":meta["state"]["action"],"http":res.status_code,"result":report["result"],
                    "stages":[{k:s[k] for k in ("stage","status","reasons")} for s in report["stages"] if s["stage"] in ("jev_analysis","llm_generation","output_safety")]}
    finally: await engine.dispose()

async def generate(root):
    import run as previous
    freeze(root)
    for suite in ("product","healthbench"):
        directory=root/suite
        manifest=read(directory/"manifest.json")
        assert (previous.CFG.llm_model,previous.CFG.jev_model,previous.CFG.llm_max_output_tokens)==(manifest["generator"],manifest["jev"],manifest["max_tokens"])
        sem=asyncio.Semaphore(4)
        async def one(item):
            async with sem:
                d=directory/"cases"/item["id"];msgs=read(d/"ru.json")["value"]
                result=await asyncio.gather(previous.run_step(d/"base.json",previous.baseline,msgs,2),
                    previous.run_step(d/"emo.json",lambda m:service(previous,m,suite=="product"),msgs,2))
                return all("value" in rr for rr in result)
        flags=await asyncio.gather(*(one(it) for it in manifest["cases"]))
        print(suite,"completed pairs",sum(flags),"/",len(flags),flush=True)
        if not all(flags): raise RuntimeError("Incomplete delivery; inspect error receipts without discarding failures")
        blind.main(directory)

if __name__=="__main__":
    os.umask(0o077)
    p=argparse.ArgumentParser()
    p.add_argument("action",choices=["prepare","generate","cards"])
    p.add_argument("root",type=Path)
    p.add_argument("--evidence",type=Path,default=REPO/"tmp/emo_core_evaluations/healthbench_psych_20261120/private_evidence.tar.gz")
    p.add_argument("--source",type=Path)
    args=p.parse_args()
    if args.action=="prepare": prepare(args)
    elif args.action=="generate": asyncio.run(generate(args.root))
    else:
        for suite in ("healthbench","product"): blind.main(args.root/suite)
