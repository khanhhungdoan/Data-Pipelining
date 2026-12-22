"""Metrics and a bootstrap confidence interval for "is the model better than the baseline?"."""

import numpy as np
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score


def scores(y, p) -> dict:
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return {
        "roc_auc": round(float(roc_auc_score(y, p)), 4),
        "average_precision": round(float(average_precision_score(y, p)), 4),
        "brier": round(float(brier_score_loss(y, p)), 5),
        "log_loss": round(float(log_loss(y, p)), 5),
    }


def bootstrap_auc_difference(y, p_model, p_base, clusters, n_boot: int = 200, seed: int = 0) -> dict:
    """95% CI for AUC(model) - AUC(baseline), resampling whole train runs.

    Arrivals of the same train on the same day are strongly related (one delay
    carries on to the next stops), so rows are resampled in clusters, not one by
    one. Treating them as independent would make the interval too narrow.
    """
    y, p_model, p_base = map(np.asarray, (y, p_model, p_base))
    _, cluster_idx = np.unique(np.asarray(clusters), return_inverse=True)
    order = np.argsort(cluster_idx, kind="stable")
    bounds = np.flatnonzero(np.diff(cluster_idx[order])) + 1
    groups = np.split(order, bounds)
    rng = np.random.default_rng(seed)
    diffs = []
    for _ in range(n_boot):
        picked = rng.integers(0, len(groups), len(groups))
        idx = np.concatenate([groups[i] for i in picked])
        yb = y[idx]
        if yb.min() == yb.max():
            continue
        diffs.append(roc_auc_score(yb, p_model[idx]) - roc_auc_score(yb, p_base[idx]))
    diffs = np.array(diffs)
    point = roc_auc_score(y, p_model) - roc_auc_score(y, p_base)
    return {
        "auc_difference": round(float(point), 4),
        "ci95": [round(float(np.percentile(diffs, 2.5)), 4), round(float(np.percentile(diffs, 97.5)), 4)],
        "n_boot": int(len(diffs)),
        "resampled_by": "train run (departure_date, train_number)",
    }
