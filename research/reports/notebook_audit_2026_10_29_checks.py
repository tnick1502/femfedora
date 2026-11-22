"""Read-only audit of saved predictions; no fitting or dataset regeneration."""
from pathlib import Path
import hashlib
import json

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score, confusion_matrix, f1_score, log_loss, roc_auc_score,
)

ROOT = Path(__file__).resolve().parents[2]
DEST = Path(__file__).with_name("notebook_audit_2026_10_29_evidence.json")


def read(relative, **kwargs):
    return pd.read_parquet(ROOT / relative, **kwargs)


def weights(groups):
    _, inverse, count = np.unique(np.asarray(groups), return_inverse=True, return_counts=True)
    return 1 / count[inverse]


def binary(y, p, weight=None, threshold=.5):
    y = np.asarray(y, int)
    p = np.asarray(p, float)
    w = np.ones(len(y)) if weight is None else weight
    prediction = p >= threshold
    tn, fp, fn, tp = confusion_matrix(y, prediction, labels=[0, 1], sample_weight=w).ravel()
    return {
        "n": len(y), "events": int(y.sum()),
        "prevalence": float(np.average(y, weights=w)),
        "mean_prediction": float(np.average(p, weights=w)),
        "auroc": float(roc_auc_score(y, p, sample_weight=w)),
        "auprc": float(average_precision_score(y, p, sample_weight=w)),
        "brier": float(np.average((y - p) ** 2, weights=w)),
        "log_loss": float(log_loss(y, p, sample_weight=w)),
        "macro_f1": float(f1_score(y, prediction, average="macro", sample_weight=w)),
        "positive_f1": float(f1_score(y, prediction, sample_weight=w)),
        "recall": float(tp / (tp + fn)),
        "specificity": float(tn / (tn + fp)),
        "ppv": float(tp / (tp + fp)) if tp + fp else 0.,
        "flagged_fraction": float(np.average(prediction, weights=w)),
        "weighted_confusion": [float(v) for v in [tn, fp, fn, tp]],
    }


def main():
    result = {"audit_date": "2026-10-29", "method": "saved-prediction recomputation; no retraining"}
    notebooks = []
    for p in sorted((ROOT / "research").rglob("*.ipynb")):
        n = json.loads(p.read_text())
        cells = n["cells"]
        markdown = ["".join(c.get("source", [])) for c in cells if c["cell_type"] == "markdown"]
        errors = [o.get("ename") for c in cells for o in c.get("outputs", []) if o.get("output_type") == "error"]
        notebooks.append({"path": str(p.relative_to(ROOT)), "sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
                          "title": next((s.splitlines()[0].lstrip("# ") for s in markdown if s.startswith("# ")), ""),
                          "current": "notebooks" in p.parts and "history" not in p.parts,
                          "code_cells": sum(c["cell_type"] == "code" for c in cells),
                          "executed_code_cells": sum(c.get("execution_count") is not None for c in cells),
                          "saved_errors": errors})
    result["notebooks"] = notebooks

    # Recompute UCI metrics directly from weighted confusion matrices.
    uci = read("research/experiments/ctg_uci/reviewed_v3/nested_predictions.parquet")
    expected = pd.read_csv(ROOT / "research/experiments/ctg_uci/reviewed_v3/repeat_metrics.csv")
    uci_rows, differences = [], []
    for (rep, family), g in uci.groupby(["repetition", "family"]):
        assert len(g) == 2126 and g.source_excel_row.is_unique
        assert g.groupby("review_group").outer_fold.nunique().max() == 1
        p = g[["p0", "p1", "p2"]].to_numpy()
        assert np.isfinite(p).all() and np.allclose(p.sum(axis=1), 1)
        y = g.NSP.to_numpy(int) - 1
        w = weights(g.review_group)
        cm = confusion_matrix(y, p.argmax(axis=1), labels=[0, 1, 2], sample_weight=w)
        scores = {"group_macro_f1": float(np.mean(2 * cm.diagonal() / (cm.sum(axis=0) + cm.sum(axis=1)))),
                  "group_log_loss": float(log_loss(y, p, sample_weight=w)),
                  "group_recall_suspect": float(cm[1, 1] / cm[1].sum()),
                  "group_recall_path": float(cm[2, 2] / cm[2].sum())}
        e = expected.loc[(expected.repetition == rep) & (expected.family == family)].iloc[0]
        differences.extend(abs(scores[key] - e[key]) for key in scores)
        uci_rows.append({"repetition": int(rep), "family": family, **scores})
    result["uci"] = {"recomputed": uci_rows, "max_csv_difference": float(max(differences))}

    jnu = read("research/experiments/jnu_ctg/reviewed_v2/nested_predictions.parquet")
    expected = pd.read_csv(ROOT / "research/experiments/jnu_ctg/reviewed_v2/profile_metrics.csv")
    jnu_rows, differences = [], []
    for (profile, family), g in jnu.groupby(["profile", "family"]):
        assert len(g) == 20769 and g.record_id.is_unique
        assert g.groupby("patient_component").outer_fold.nunique().max() == 1
        assert g.loc[~g.accepted, "p"].isna().all()
        z = g[g.accepted]
        s = binary(z.figo_label, z.p, weights(z.patient_id))
        e = expected.loc[(expected.profile == profile) & (expected.family == family)].iloc[0]
        differences.extend(abs(s[key] - e[csv_key]) for key, csv_key in
                           [("macro_f1", "group_macro_f1"), ("recall", "group_recall"),
                            ("auroc", "group_auc"), ("auprc", "group_ap"),
                            ("brier", "group_brier"), ("log_loss", "group_log_loss")])
        jnu_rows.append({"profile": profile, "family": family, "coverage": float(g.accepted.mean()),
                         "abstentions": int((~g.accepted).sum()), **s})
    result["jnu"] = {"recomputed": jnu_rows, "max_csv_difference": float(max(differences))}

    pe = read("data/processed/preeclampsia_cdc/temporal_test_2024.parquet",
              columns=["source_row", "label", "catboost", "hist_gb", "hist_gb_no_masks"])
    assert pe.source_row.is_unique
    s = binary(pe.label, pe.catboost)
    expected = pd.read_csv(ROOT / "data/processed/preeclampsia_cdc/temporal_metrics_2024.csv").set_index("model").loc["catboost"]
    differences = [abs(s[k] - expected[k]) for k in ["auroc", "auprc", "brier", "log_loss", "mean_prediction"]]
    diag = pd.read_csv(ROOT / "data/processed/preeclampsia_cdc/temporal_diagnostics_2024.csv").set_index("model").loc["catboost"]
    result["hdp"] = {"catboost_at_0_5": s,
                     "catboost_at_2023_frozen_threshold": binary(pe.label, pe.catboost, threshold=diag.development_threshold_10pct),
                     "max_csv_difference": float(max(differences)),
                     "hgb_no_mask_max_probability_difference": float(np.max(np.abs(pe.hist_gb - pe.hist_gb_no_masks)))}
    del pe

    ptb = read("data/processed/preterm_cdc/temporal_predictions_2024.parquet")
    assert ptb.source_row.is_unique
    p = ptb[[f"class_{i}" for i in range(4)]].to_numpy(float)
    assert np.isfinite(p).all() and np.allclose(p.sum(axis=1), 1, atol=1e-5)
    p /= p.sum(axis=1, keepdims=True)
    y = ptb.risk_band.to_numpy(int)
    ll = float(log_loss(y, p, labels=[0, 1, 2, 3]))
    expected = pd.read_csv(ROOT / "data/processed/preterm_cdc/temporal_metrics.csv")
    expected = expected.loc[expected.dataset.eq("2024 temporal") & expected.model.eq("catboost_temperature")].iloc[0]
    result["ptb"] = {"n": len(ptb), "multiclass_log_loss": ll,
                     "csv_log_loss_difference": float(abs(ll - expected.multiclass_log_loss)),
                     "lt37": binary(y < 3, p[:, :3].sum(axis=1)),
                     "lt32": binary(y < 1, p[:, 0])}
    scope = json.loads((ROOT / "models/registry/preterm-woman-serving-evaluation-2024.json").read_text())
    result["ptb_serving_saved_evaluation"] = scope
    result["checks"] = {"current_notebooks": sum(n["current"] for n in notebooks),
                        "historical_notebooks": sum(not n["current"] for n in notebooks),
                        "notebooks_with_saved_errors": sum(bool(n["saved_errors"]) for n in notebooks)}
    DEST.write_text(json.dumps(result, ensure_ascii=False, indent=2))
    print(json.dumps({"checks": result["checks"], "uci_max_difference": result["uci"]["max_csv_difference"],
                      "jnu_max_difference": result["jnu"]["max_csv_difference"],
                      "hdp_max_difference": result["hdp"]["max_csv_difference"],
                      "ptb_log_loss_difference": result["ptb"]["csv_log_loss_difference"],
                      "hdp_f1_0_5": result["hdp"]["catboost_at_0_5"]["positive_f1"],
                      "hdp_f1_frozen": result["hdp"]["catboost_at_2023_frozen_threshold"]["positive_f1"]}, indent=2))


if __name__ == "__main__":
    main()
