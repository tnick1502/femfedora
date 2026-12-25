"""An optional local replay must never use an incompatible menopause estimator."""

import builtins
import json
from pathlib import Path

import pytest

from src.ring_health_v3.engine import RingHealthV3


def test_isolated_cycle_matches_full_engine_without_importing_sklearn(monkeypatch):
    q = json.loads((Path(__file__).parent / "fixtures/zabyla-otmetit.json").read_text())
    full = RingHealthV3()
    before, after = full.analyze_v31(q), full.analyze_v32(q)
    original = builtins.__import__

    def no_estimators(name, *args, **kwargs):
        if name.split(".")[0] in ("joblib", "sklearn"):
            pytest.fail(f"Cycle replay attempted to import {name}")
        return original(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", no_estimators)
    cycle = RingHealthV3(cycle_only=True)
    assert cycle.analyze_v31(q) == before
    assert cycle.analyze_v32(q) == after
    with pytest.raises(ValueError, match="cycle_only"):
        cycle.analyze_v32({**q, "modules": ["fertility", "menopause"]})
