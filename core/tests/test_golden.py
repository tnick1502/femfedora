import re
from datetime import date, datetime
from pathlib import Path

import pytest
import yaml
from conftest import KB, fake_predict

from pregnancy_core import default_components
from pregnancy_core.state import build_state

ROOT = Path(__file__).resolve().parents[1]
CASES = yaml.safe_load((ROOT / "golden" / "cases.yaml").read_text(encoding="utf-8"))["cases"]
SEL = re.compile(r"^(\w+)\[(?:(\w+)=([^\]]+))?\]$")


def resolve(state, path: str):
    node = state
    parts = re.findall(r"\w+\[[^\]]*\]|[^.]+", path)   # точки внутри [...] — часть селектора
    for i, part in enumerate(parts):
        m = SEL.match(part)
        if m and m.group(2) is None:                    # list[].field — все значения
            rest = ".".join(parts[i + 1:])
            return [resolve(x, rest) if rest else x for x in node[m.group(1)]]
        node = next(x for x in node[m.group(1)] if str(x[m.group(2)]) == m.group(3)) if m else node[part]
    return node


@pytest.mark.parametrize("case", CASES, ids=[c["id"] for c in CASES])
def test_golden(case):
    facts = [{"id": i, "concept": f["concept"], "value": f["value"], "source": "golden", "status": "final",
              "observed_at": datetime.fromisoformat(f["observed_at"]), "metadata": f.get("metadata", {})} for i, f in enumerate(case["facts"], 1)]
    state = build_state(facts, KB, default_components(KB, preterm_predict=fake_predict([])),
                        today=date.fromisoformat(case["today"]), tz=case.get("tz", "Europe/Moscow"))
    doc = state.model_dump()
    for path, expected in case["expect"].items():
        assert resolve(doc, path) == expected, f"{case['id']}: {path}"
