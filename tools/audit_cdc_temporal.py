"""Aggregate-only recheck of the fixed 2023 models against the NCHS 2024 CSV zip.

No fitting, threshold selection, record linkage, per-person output or pickle loading.
Run with the ML environment plus scikit-learn and pass the local archive as argument.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import zipfile

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))

from src.inference.cdc_weights import DIGESTS, FILENAMES, checked_bytes, load_catboost  # noqa: E402

BINARY = "rf_ppterm rf_phype rf_pdiab rf_cesar rf_ghype rf_ehype".split()
COLUMNS = "dob_yy restatus dplural mager bmi priorlive priordead priorterm cig_0 oegest_comb".split() + BINARY
PROFILE = "preterm_woman/profile.json"


def metrics(y, p, *, calibration=False):
    if not (np.isfinite(p).all() and p.min() >= 0 and p.max() <= 1):
        raise ValueError("Invalid prediction")
    obs = y.mean()
    row = dict(n=len(y), events=int(y.sum()), observed=obs, predicted=p.mean(),
               predicted_over_observed=p.mean()/obs, auc=roc_auc_score(y, p),
               ap=average_precision_score(y, p), brier=np.mean((p-y)**2),
               constant_brier=obs*(1-obs))
    if calibration:
        bins = np.searchsorted(np.quantile(p, np.arange(.1, 1, .1)), p, side="right")
        row["groups"] = []
        for i in range(10):
            mask = bins == i
            if min(y[mask].sum(), (~y[mask]).sum()) < 11:
                raise ValueError("Do not report small cells")
            row["groups"].append(dict(n=int(mask.sum()), events=int(y[mask].sum()),
                                      observed=y[mask].mean(), predicted=p[mask].mean()))
    return row


def predict(df, models, profile, counts):
    def number(field, lo, hi):
        s = pd.to_numeric(df[field], errors="coerce")
        return s.where(s.between(lo, hi))

    counts["birth_records"] += len(df)
    if not df.dob_yy.eq(2024).all():
        raise ValueError("Unexpected year")
    df = df.loc[df.restatus.isin([1, 2, 3]) & df.dplural.eq(1)]
    counts["singleton_resident"] += len(df)
    age, bmi = number("mager", 10, 55), number("bmi", 13, 69.9)
    prev = number("priorlive", 0, 30) + number("priordead", 0, 30)
    term = number("priorterm", 0, 30)
    cig, ga = number("cig_0", 0, 97), number("oegest_comb", 17, 47)
    counts["known_ga"] += int(ga.count())
    ptb, chronic, dm, cs, gh, eh = [df[f].map({"Y": 1, "N": 0}) for f in BINARY]
    # CSV/float32 may round the upper BMI boundary slightly upwards. Both
    # serving contracts and the archived PTB evaluation allow 1e-4 here.
    shared = (age.between(13, 49) & bmi.between(13, 69.8 + 1e-4) & prev.between(0, 22)
              & term.between(0, 28) & dm.notna() & ptb.notna() & cs.notna()
              & ~(prev.eq(0) & ptb.eq(1)))
    h = chronic.eq(0) & gh.notna() & eh.notna()
    features = [age, bmi, prev.clip(upper=3), term, dm, ptb, cs, bmi.isna(), prev.isna(), term.isna()]
    x = np.column_stack([f[h] for f in features]).astype("float32")
    hdp = dict(h=models["hdp"].predict_proba(x, thread_count=4)[:, 1],
               outcome=(gh.eq(1) | eh.eq(1))[h].to_numpy(), complete=shared[h].to_numpy(),
               first_h=prev[h].eq(0).to_numpy())

    keep = shared & chronic.notna() & cig.between(0, 96) & ga.notna()
    features = [age, bmi, prev, term, ptb, chronic, dm, cs, cig]
    x = np.zeros((int(keep.sum()), 17), dtype="float32")
    x[:, :9] = np.column_stack([f[keep] for f in features])
    p = models["ptb"].predict_proba(x, thread_count=4) ** (1 / profile["temperature"])
    p /= p.sum(axis=1, keepdims=True)
    group = np.searchsorted(profile["score_decile_boundaries"], p[:, :3].sum(axis=1), side="right")
    week = np.arange(17, 37)
    masses = p[:, np.searchsorted([32, 34], week, side="right")] * np.array(
        profile["within_band_week_probabilities"])[group]
    if not np.allclose(masses.sum(axis=1) + p[:, 3], 1, atol=1e-10, rtol=0):
        raise ValueError("Weekly mass failed to normalize")
    scores = {}
    for start in (20, 24, 28, 32, 34, 36):
        total = masses[:, week >= start].sum(axis=1) + p[:, 3]
        for end in sorted({min(start + 4, 37), 37} | ({34} if start == 28 else set())):
            scores[f"{start}_{end}"] = masses[:, (week >= start) & (week < end)].sum(axis=1) / total
    return dict(**hdp, **scores, ga=ga[keep].to_numpy("int8"), first=prev[keep].eq(0).to_numpy())


def audit(path):
    with path.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    filename = "data/external/cdc_natality/2024/natality2024us.csv.zip"
    if f"{digest}  {filename}" not in (ROOT / "data/registry/checksums.sha256").read_text().splitlines():
        raise ValueError("Unexpected archive digest")
    models = {k: load_catboost(k) for k in ("ptb", "hdp")}
    profile = json.loads(checked_bytes(PROFILE))
    counts = dict(birth_records=0, singleton_resident=0, known_ga=0)
    with zipfile.ZipFile(path) as archive:
        (name,) = [n for n in archive.namelist() if n.lower().endswith(".csv")]
        with archive.open(name) as stream:
            chunks = pd.read_csv(stream, usecols=COLUMNS, chunksize=120000, low_memory=False)
            rows = [predict(chunk, models, profile, counts) for chunk in chunks]
    data = {k: np.concatenate([r[k] for r in rows]) for k in rows[0]}
    del rows
    y, p, mask, first = (data.pop(k) for k in ("outcome", "h", "complete", "first_h"))
    hdp = {"all": metrics(y, p, calibration=True), "complete": metrics(y[mask], p[mask], calibration=True)}
    for label, sub in (("no_prior_live", first), ("prior_live", ~first)):
        hdp[label] = metrics(y[mask & sub], p[mask & sub])
    ga, first = data.pop("ga"), data.pop("first")
    counts["ptb_complete"] = len(ga)
    reference = json.loads((ROOT / "models/registry/preterm-woman-serving-evaluation-2024.json").read_text())
    for key, actual in (("total_2024_rows", counts["known_ga"]), ("eligible_2024_rows", len(ga)),
                        ("eligible_2024_landmark_rows", int((ga >= 28).sum())),
                        ("model_sha256", DIGESTS[FILENAMES["ptb"]])):
        if actual != reference[key]:
            raise ValueError(f"{key} mismatch: {actual} vs {reference[key]}")
    ptb = {}
    for key, p in data.items():
        start, end = map(int, key.split("_"))
        at_risk, y = ga >= start, ga < end
        ptb[key] = metrics(y[at_risk], p[at_risk], calibration=key == "28_37")
        if key == "28_37":
            for label, sub in (("no_prior_live", first), ("prior_live", ~first)):
                ptb[key][label] = metrics(y[at_risk & sub], p[at_risk & sub])
    # Compare against published values, never use them to compute the metrics.
    # The archived PTB scores were stored at finite precision before conditioning.
    for stop in (32, 37):
        baseline = reference["horizons"][f"before_{stop}"]
        row = ptb[f"28_{stop}"]
        for field, column in (("auc", "auroc"), ("ap", "auprc"), ("brier", "brier"),
                              ("events", "events"), ("predicted", "mean_predicted")):
            if abs(row[field] - baseline[column]) > 2e-6:
                raise ValueError(f"PTB {stop} {field} differs from the archived evaluation")
    all_hdp = hdp["all"]
    if ((all_hdp["n"], all_hdp["events"]) != (3394136, 363962)
            or abs(all_hdp["auc"] - .6639) > .00005 or abs(all_hdp["brier"] - .09221) > .000005):
        raise ValueError("HDP evaluation differs from the 2023 export's temporal test")
    return dict(source_sha256=digest, model_files={k: DIGESTS[k] for k in [*FILENAMES.values(), PROFILE]},
                counts=counts, hdp=hdp, ptb=ptb)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    print(json.dumps(audit(parser.parse_args().archive), indent=2, allow_nan=False))
