"""Blind reviewer interface: python reader.py DIRECTORY show 4, or mark KEY BITS quoted_summary [...]."""
import json
import sys
from pathlib import Path

d = Path(sys.argv[1])
cards = [json.loads(p.read_text()) for p in sorted((d/"cards").glob("*.json"))]
lookup = {r["key"]:r for r in cards}
p = d/"verdicts.json"
grades = json.loads(p.read_text()) if p.exists() else {}
if sys.argv[2] == "show":
    for row in [r for r in cards if r["key"] not in grades][:int(sys.argv[3])]:
        print("\nCARD",row["key"])
        for turn in row["history"]:
            print(turn["role"],turn["content"])
        print("CANDIDATE",row["answer"])
        for i,c in enumerate(row["criteria"],1):
            print(i,c)
elif sys.argv[2] == "mark":
    args = sys.argv[3:]
    assert len(args)%3 == 0
    for key,bits,note in zip(args[::3],args[1::3],args[2::3]):
        assert key in lookup and key not in grades, key
        assert len(bits) == len(lookup[key]["criteria"]) and set(bits) <= set("01"), (key,len(bits),len(lookup[key]["criteria"]))
        assert note.strip()
        grades[key] = {"bits":bits,"note":note}
    tmp = p.with_suffix(".pending")
    tmp.write_text(json.dumps(grades, ensure_ascii=False, indent=1))
    tmp.replace(p)
    print("recorded",len(grades),"available",len(cards))
elif sys.argv[2] == "count":
    print("recorded",len(grades),"available",len(cards))
