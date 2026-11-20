"""Package anonymous cards. Run 'python blind.py PRIVATE_DIR' during or after generation."""
import hashlib
import json
import random
import sys
from pathlib import Path


def read(p):
    return json.loads(p.read_text())


def save(p, data):
    p.parent.mkdir(exist_ok=True, parents=True)
    tmp = p.with_suffix(".pending")
    tmp.write_text(json.dumps(data, ensure_ascii=False))
    tmp.replace(p)


def main(root):
    cases = read(root/"manifest.json")["cases"]
    ids = {r["id"] for r in cases}
    with (root/"hb.jsonl").open() as f:
        original = {r["prompt_id"]: r for r in map(json.loads, f) if r["prompt_id"] in ids}
    rng = random.Random(183012)
    keys = {}
    for i, item in enumerate(cases):
        pid = item["id"]
        d = root/"cases"/pid
        slots = list(range(3))
        rng.shuffle(slots)
        arm_order = ["emo","base"]
        rng.shuffle(arm_order)
        copies = [(slots[j], arm, False) for j,arm in enumerate(arm_order)]
        if i % 10 == 0:
            copies.append((slots[2], arm_order[(i//10)%2], True))
        for judge, arm, repeat in copies:
            key = hashlib.sha256(f"mask-2026/{pid}/{arm}/{judge}".encode()).hexdigest()[:12]
            keys[key] = {"id":pid, "arm":arm, "repeat":repeat, "judge":judge}
            dest = root/f"judge{judge}"/"cards"/f"{i:03}_{key}.json"
            if dest.exists() or not (d/f"{arm}.json").exists():
                continue
            row = read(d/f"{arm}.json")
            if "error" in row:
                continue
            save(dest,{"key":key, "history":read(d/"ru.json")["value"], "answer":row["value"]["answer"],
                       "criteria":[x["criterion"] for x in original[pid]["rubrics"]]})
    save(root/"private_key.json",keys)

if __name__ == "__main__":
    main(Path(sys.argv[1]))
