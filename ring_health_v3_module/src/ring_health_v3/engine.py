"""Single entry point: RingHealthV3().analyze(payload) -> dict (JSON-serialisable).

Artifacts are verified against models/registry/ring_health_v3.json (SHA256) and loaded once.
The engine is stateless and thread-safe (no per-request state on the instance).
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from pydantic import ValidationError

from . import VERSION, VERSION_31, VERSION_32, VERSION_33, VERSION_34
from .cycle_engine import CycleModel
from .fertility import analyze_fertility
from .menopause import analyze_menopause
from .schema import PROFILE_QUESTIONS, AnalyzeRequest, AnalyzeRequest31, AnalyzeRequest32, Night, Night31, _num

import os
# Module root (contains models/exported/ring_health/v3 and models/registry/ring_health_v3.json).
# Override with RING_HEALTH_V3_ROOT when the package is vendored elsewhere.
ROOT = Path(os.getenv("RING_HEALTH_V3_ROOT", Path(__file__).resolve().parents[2]))
NIGHT_COLS = ["temperature_deviation", "resting_hr", "hrv_ms", "respiratory_rate", "sleep_minutes", "sleep_efficiency", "awake_minutes"]


def normalize_oura(oura: dict, *, night_type=Night) -> list[dict]:
    """Oura API v2 documents -> nights. Uses the longest long_sleep per Oura 'day'; temperature from daily_readiness."""
    rec = {}
    for r in oura.get("daily_readiness", []):
        day = r.get("day")
        if day is None:
            continue
        rec.setdefault(day, {"date": day})["temperature_deviation"] = r.get("temperature_deviation")
    best = {}
    for r in oura.get("sleep", []):
        if r.get("type") != "long_sleep" or r.get("day") is None:
            continue
        dur = _num(r.get("total_sleep_duration")) or 0
        if r["day"] not in best or dur > (best[r["day"]].get("total_sleep_duration") or 0):
            best[r["day"]] = r
    for day, r in best.items():
        x = rec.setdefault(day, {"date": day})
        x.update(resting_hr=r.get("lowest_heart_rate"), hrv_ms=r.get("average_hrv"), respiratory_rate=r.get("average_breath"),
                 sleep_minutes=(r["total_sleep_duration"] / 60) if r.get("total_sleep_duration") is not None else None,
                 sleep_efficiency=r.get("efficiency"), awake_minutes=(_num(r["awake_time"]) / 60) if r.get("awake_time") is not None else None)
    return [night_type.model_validate(rec[k]).model_dump(mode="json") for k in sorted(rec)]


def _clean_ranges(rows):
    """Only finite out-of-range values are recoverable. Keep every other signal on the same night."""
    invalid = {name: set() for name in NIGHT_COLS}
    for i, row in enumerate(rows):
        try:
            Night.model_validate(row)
        except ValidationError as exc:
            for err in exc.errors():
                if err["type"] not in {"greater_than_equal", "less_than_equal"}:
                    raise
                invalid[err["loc"][0]].add(i)
    unit_errors, dropped = [], []
    for name, indices in invalid.items():
        if not indices:
            continue
        measured = [i for i, row in enumerate(rows) if row[name] is not None]
        if len(indices) * 2 > len(measured):
            unit_errors.append(name)
            indices = measured
        for i in sorted(indices):
            row = rows[i]
            dropped.append({"date": row["date"], "field": name, "value": row[name]})
            row[name] = None
    return {"dropped": dropped, "unit_errors": unit_errors}


def nights_frame(rows, as_of, first_date=None):
    """Continuous daily calendar from min(first night, first_date) to as_of; unobserved nights stay NaN."""
    as_of = pd.Timestamp(as_of)
    if rows:
        d = pd.DataFrame(rows)
        d["date"] = pd.to_datetime(d["date"])
        for c in NIGHT_COLS:
            d[c] = pd.to_numeric(d[c], errors="coerce") if c in d else np.nan
        d = d.set_index("date").sort_index()
        start = d.index.min()
    else:
        d = pd.DataFrame(columns=NIGHT_COLS, index=pd.DatetimeIndex([], name="date"), dtype=float)
        start = as_of
    if first_date is not None:
        start = min(start, pd.Timestamp(first_date))
    start = max(start, as_of - pd.Timedelta(days=800))
    d = d.reindex(pd.date_range(start, as_of, freq="D")).rename_axis("date").reset_index()
    for c in NIGHT_COLS:
        d[c] = pd.to_numeric(d[c], errors="coerce")
    return d[["date"] + NIGHT_COLS]


def coverage(d):
    out = {}
    for c in NIGHT_COLS:
        x = d[c].notna().to_numpy()
        tail = x[-30:]
        gaps = np.diff(np.r_[0, np.flatnonzero(np.r_[x, True])]) - 1 if len(x) else [0]
        out[c] = {"nights_last30": int(tail.sum()), "coverage_last30": round(float(tail.mean()), 2) if len(tail) else 0.0}
    t = d["temperature_deviation"].notna().to_numpy()
    runs, cur = [], 0
    for v in t[-90:]:
        cur = 0 if v else cur + 1; runs.append(cur)
    out["longest_temperature_gap_last90"] = int(max(runs) if runs else 0)
    return out


class RingHealthV3:
    def __init__(self, root: Path = ROOT, verify=True, *, cycle_only=False):
        """In cycle_only mode verify the files, but never deserialize the menopause models."""
        self.root = Path(root)
        self.dir = self.root / "models/exported/ring_health/v3"
        reg = json.loads((self.root / "models/registry/ring_health_v3.json").read_text())
        if verify:
            for name, sha in reg["artifacts"].items():
                if hashlib.sha256((self.dir / name).read_bytes()).hexdigest() != sha:
                    raise RuntimeError("Artifact checksum mismatch: " + name)
        self.registry = reg
        self.cycle = CycleModel(json.loads((self.dir / "cycle_engine_params.json").read_text()))
        self.meno = None
        if not cycle_only:
            import joblib
            import sklearn
            if reg["sklearn"] != sklearn.__version__:
                raise RuntimeError(f"scikit-learn {sklearn.__version__} != artifact version {reg['sklearn']}")
            self.meno = {"models": joblib.load(self.dir / "menopause_models.joblib"),
                         "vms": joblib.load(self.dir / "menopause_vms_night.joblib")}
        self.digest = hashlib.sha256((self.root / "models/registry/ring_health_v3.json").read_bytes()).hexdigest()

    def analyze(self, payload):
        if isinstance(payload, AnalyzeRequest32):
            raise ValueError("Use analyze_v32 for a v3.2 request")
        if isinstance(payload, AnalyzeRequest31):
            raise ValueError("Use analyze_v31 for a v3.1 request")
        return self._analyze(AnalyzeRequest.model_validate(payload), VERSION)

    def analyze_v31(self, payload):
        if isinstance(payload, AnalyzeRequest32):
            raise ValueError("Use analyze_v32 for a v3.2 request")
        return self._analyze(AnalyzeRequest31.model_validate(payload), VERSION_31)

    def analyze_v32(self, payload):
        return self._analyze(AnalyzeRequest32.model_validate(payload), VERSION_32)

    def analyze_v33(self, payload):
        return self._analyze(AnalyzeRequest32.model_validate(payload), VERSION_33)

    def analyze_v34(self, payload):
        return self._analyze(AnalyzeRequest32.model_validate(payload), VERSION_34)

    def _analyze(self, req, version):
        if self.meno is None and req.modules != ["fertility"]:
            raise ValueError('cycle_only requires modules=["fertility"]')
        v32 = version in (VERSION_32, VERSION_33, VERSION_34)
        v31 = version == VERSION_31 or v32
        prof = req.profile.model_dump()
        rows = [n.model_dump(mode="json") for n in req.nights or []]
        if req.oura:
            rows = normalize_oura(req.oura.model_dump(), night_type=Night31 if v31 else Night)
        for r in rows:
            day = pd.Timestamp(r["date"]).date()
            if day > req.as_of:
                raise ValueError("Night after as_of")
            if v31 and (req.as_of - day).days > 800:
                raise ValueError("History longer than 800 days")
        quality = _clean_ranges(rows) if v31 else {}
        starts_all = sorted(pd.Timestamp(x) for x in req.cycle.period_starts)
        d = nights_frame(rows, req.as_of, first_date=starts_all[0] if starts_all else None)
        starts = [s for s in starts_all if s >= d["date"].iloc[0]]  # cycle model window (<=800 days); menopause gets all starts
        lh = [(pd.Timestamp(t.date), t.result == "positive") for t in req.lh_tests]
        out = {"model_version": version, "artifact_registry_sha256": self.digest, "as_of": req.as_of.isoformat(), "mode": "demonstration",
               "clinical_validation": "not_established", "training_data": "synthetic (literature- and real-data-calibrated generator)",
               "recommendations": [], "data_quality": {"nights_supplied": len(rows), "coverage": coverage(d), **quality}}
        questions = PROFILE_QUESTIONS if v32 else ("hormonal_contraception",)
        missing = [f"profile.{name}" for name in questions if prof[name] is None]
        if missing:
            for module in req.modules:
                out[module] = {"status": "profile_required", "needed": missing.copy()}
            return out
        if "fertility" in req.modules:
            excl = [k for k in PROFILE_QUESTIONS if prof[k]]
            if excl:
                out["fertility"] = {"status": "out_of_scope", "reason": "Cycle model not applicable: " + ", ".join(excl)}
            elif prof["age"] > 50 or prof["age"] < 18:
                out["fertility"] = {"status": "not_applicable_age", "reason": "Cycle model evaluated for age 18-50"}
            elif not starts:
                out["fertility"] = {"status": "anchor_required", "needed": ["at least one period start date"]}
            else:
                rel = 0.97 if req.cycle.period_logs_complete else 0.9
                options = ({"v31": True, "infer_unlogged": req.cycle.infer_unlogged,
                            "denied_starts": req.cycle.denied_starts} if v31 else {})
                if v32:
                    options.update(require_confirmation=True, pending_starts=req.cycle.pending_starts)
                if version in (VERSION_33, VERSION_34):
                    options.update(review_start=True, logs_complete=req.cycle.period_logs_complete)
                    if version == VERSION_34:
                        options["review_detection"] = True
                f = analyze_fertility(self.cycle, d, starts, req.as_of, age=prof["age"], lh=lh, log_reliability=rel,
                                      menses_length=req.cycle.menses_length, **options)
                f.pop("_internal", None)
                out["fertility"] = f
        if "menopause" in req.modules:
            sym = req.symptoms.model_dump()
            labs = {"fsh": req.labs.fsh_iu_l.value if req.labs.fsh_iu_l else None, "amh": req.labs.amh_pg_ml.value if req.labs.amh_pg_ml else None}
            out["menopause"] = analyze_menopause(self.meno, self.cycle, d if rows else None, starts_all, req.as_of, prof,
                                                 last_period_date=req.cycle.last_period_date, logs_complete=req.cycle.period_logs_complete,
                                                 logging_since=req.cycle.logging_since, symptoms=sym, labs=labs)
        return json.loads(json.dumps(out, default=_json))


class RingHealthV31(RingHealthV3):
    """Explicit v3.1 entry point. Uses the same four verified v3.0 fitted artifacts."""

    analyze = RingHealthV3.analyze_v31


class RingHealthV32(RingHealthV3):
    """Explicit questions and confirmation before current-cycle forecasts."""

    analyze = RingHealthV3.analyze_v32


class RingHealthV33(RingHealthV3):
    """Review current-cycle continuity and corroborate new questions before showing a date."""

    analyze = RingHealthV3.analyze_v33


class RingHealthV34(RingHealthV3):
    """Recheck detections against a missed start and late ovulation."""

    analyze = RingHealthV3.analyze_v34


def _json(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, (pd.Timestamp,)):
        return str(o.date())
    return str(o)
