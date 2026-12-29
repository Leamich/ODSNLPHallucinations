"""
pipeline.metrics — extra metrics for the imbalanced hallucination setting plus
calibration and selective-prediction utilities.

All functions operate on OOF probabilities (leak-free) and labels.  Nothing here
needs a GPU.
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    average_precision_score, balanced_accuracy_score, matthews_corrcoef,
    roc_auc_score,
)


# --------------------------------------------------------------------------- #
# Threshold-free imbalanced metrics
# --------------------------------------------------------------------------- #
def auprc(y, p) -> float:
    """Area under the precision-recall curve (a.k.a. average precision)."""
    return float(average_precision_score(y, p))


def mcc_at(y, p, thr: float) -> float:
    """Matthews correlation coefficient at a decision threshold."""
    return float(matthews_corrcoef(y, (np.asarray(p) >= thr).astype(int)))


def balanced_acc_at(y, p, thr: float) -> float:
    """Balanced accuracy (mean of per-class recall) at a decision threshold."""
    return float(balanced_accuracy_score(y, (np.asarray(p) >= thr).astype(int)))


# --------------------------------------------------------------------------- #
# Calibration
# --------------------------------------------------------------------------- #
def expected_calibration_error(y, p, n_bins: int = 15) -> float:
    """ECE with equal-width probability bins (Naeini et al., 2015)."""
    y = np.asarray(y).astype(float)
    p = np.asarray(p).astype(float)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    idx = np.digitize(p, bins[1:-1])
    ece = 0.0
    n = len(p)
    for b in range(n_bins):
        m = idx == b
        if not np.any(m):
            continue
        conf = p[m].mean()
        acc = y[m].mean()
        ece += (m.sum() / n) * abs(acc - conf)
    return float(ece)


def calibrate_nested(oof_prob, y, splits, method: str = "sigmoid"):
    """Leak-free nested calibration of OOF probabilities.

    For each held-out fold k, fit a 1-D calibrator on the OOF probs of the OTHER
    K-1 folds (mapping probability -> calibrated probability) and apply it to
    fold k.  Returns the calibrated OOF vector.

    method: 'sigmoid' (Platt scaling) or 'isotonic'.
    """
    from sklearn.isotonic import IsotonicRegression
    from sklearn.linear_model import LogisticRegression

    oof_prob = np.asarray(oof_prob, dtype=float)
    y = np.asarray(y)
    cal = np.zeros_like(oof_prob)

    for _, te in splits:
        val = np.ones(len(y), dtype=bool)
        val[te] = False
        if len(np.unique(y[val])) < 2:
            cal[te] = oof_prob[te]
            continue
        if method == "isotonic":
            ir = IsotonicRegression(out_of_bounds="clip")
            ir.fit(oof_prob[val], y[val])
            cal[te] = ir.predict(oof_prob[te])
        else:  # Platt / sigmoid
            lr = LogisticRegression(C=1e6, solver="lbfgs")
            # logit of the input prob as the single feature is the standard Platt
            # form; use the raw prob clipped to avoid inf.
            z = np.clip(oof_prob[val], 1e-6, 1 - 1e-6)
            zt = np.clip(oof_prob[te], 1e-6, 1 - 1e-6)
            lr.fit(np.log(z / (1 - z)).reshape(-1, 1), y[val])
            cal[te] = lr.predict_proba(np.log(zt / (1 - zt)).reshape(-1, 1))[:, 1]
    return cal


# --------------------------------------------------------------------------- #
# Selective prediction (risk-coverage)
# --------------------------------------------------------------------------- #
def risk_coverage_curve(y, p, thr: float):
    """Risk (error rate) as a function of coverage, ranking by confidence.

    Confidence = |p - thr| (distance from the decision boundary).  At coverage c
    we keep the most-confident c fraction and report the error rate among them.

    Returns (coverages, risks) arrays.
    """
    y = np.asarray(y)
    p = np.asarray(p)
    pred = (p >= thr).astype(int)
    correct = (pred == y).astype(int)
    conf = np.abs(p - thr)
    order = np.argsort(-conf)             # most confident first
    correct_sorted = correct[order]
    n = len(y)
    coverages = np.arange(1, n + 1) / n
    cum_correct = np.cumsum(correct_sorted)
    cum_acc = cum_correct / np.arange(1, n + 1)
    risks = 1.0 - cum_acc
    return coverages, risks


def auarc(y, p, thr: float) -> float:
    """Area Under the Accuracy-Coverage curve (higher = better).

    Reported as area under accuracy(coverage); a perfect detector -> 1.0,
    random ordering -> the overall accuracy.
    """
    coverages, risks = risk_coverage_curve(y, p, thr)
    acc = 1.0 - risks
    return float(np.trapezoid(acc, coverages)) if hasattr(np, "trapezoid") \
        else float(np.trapz(acc, coverages))


def error_at_coverage(y, p, thr: float, coverage: float) -> float:
    """Error rate when keeping the most-confident `coverage` fraction."""
    coverages, risks = risk_coverage_curve(y, p, thr)
    k = max(1, int(round(coverage * len(y))))
    return float(risks[k - 1])
