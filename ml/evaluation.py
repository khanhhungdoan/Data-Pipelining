"""Metrics and bootstrap confidence intervals for "is the model better than the baseline?"."""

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


class _Ranked:
    """Predictions sorted once, so each bootstrap draw only needs weighted sums."""

    def __init__(self, y, p):
        self.order = np.argsort(-p, kind="stable")
        sorted_p = p[self.order]
        # Last position of each group of tied scores (one point of the curve each).
        self.cut = np.r_[np.flatnonzero(np.diff(sorted_p)), len(p) - 1]
        self.y = y[self.order].astype(float)

    def auc_and_ap(self, w):
        """ROC AUC and average precision where row i counts w[i] times.

        Same definitions as sklearn's roc_auc_score and average_precision_score
        (ties handled the same way); tests/test_ml.py checks they agree.
        """
        w = w[self.order]
        tp = np.cumsum(w * self.y)[self.cut]
        fp = np.cumsum(w * (1 - self.y))[self.cut]
        tpr, fpr = np.r_[0, tp / tp[-1]], np.r_[0, fp / fp[-1]]
        auc = np.sum(np.diff(fpr) * (tpr[1:] + tpr[:-1]) / 2)
        # Precision is undefined where no row is predicted positive yet (possible when
        # resampling drops the top rows); recall doesn't change there, so it adds 0.
        precision = np.divide(tp, tp + fp, out=np.zeros_like(tp), where=(tp + fp) > 0)
        ap = np.sum(np.diff(tpr) * precision)
        return auc, ap


def bootstrap_differences(y, p_model, p_base, clusters, n_boot: int = 2000, seed: int = 0) -> dict:
    """95% intervals for model minus baseline, in ROC AUC and in average precision.

    Arrivals of the same train on the same day are strongly related (one delay
    carries on to the next stops), so whole train runs are resampled, not single
    rows. Treating rows as independent would make the intervals too narrow.

    n_boot=2000: with only 200 draws the 2.5th percentile is about the 5th
    smallest value, and its position moved by ~0.005 between repeated runs.
    With 2000 draws the ends move by about 0.001, so they are kept to 3 decimals.
    """
    y, p_model, p_base = (np.asarray(a) for a in (y, p_model, p_base))
    _, cluster_idx = np.unique(np.asarray(clusters), return_inverse=True)
    n_clusters = cluster_idx.max() + 1
    model, base = _Ranked(y, p_model), _Ranked(y, p_base)
    rng = np.random.default_rng(seed)
    diffs = []
    for _ in range(n_boot):
        # Drawing clusters with replacement = giving each row its cluster's draw count.
        w = np.bincount(rng.integers(0, n_clusters, n_clusters), minlength=n_clusters)[cluster_idx]
        if not (w * y).any() or not (w * (1 - y)).any():
            continue
        (auc_m, ap_m), (auc_b, ap_b) = model.auc_and_ap(w), base.auc_and_ap(w)
        diffs.append((auc_m - auc_b, ap_m - ap_b))
    diffs = np.array(diffs)
    ones = np.ones(len(y))
    point = np.subtract(model.auc_and_ap(ones), base.auc_and_ap(ones))
    result = {}
    for j, name in enumerate(["roc_auc", "average_precision"]):
        result[name] = {
            "difference": round(float(point[j]), 3),
            "ci95": [round(float(np.percentile(diffs[:, j], 2.5)), 3),
                     round(float(np.percentile(diffs[:, j], 97.5)), 3)],
        }
    result["n_boot"] = int(len(diffs))
    result["resampled_by"] = "train run (departure_date, train_number)"
    return result
