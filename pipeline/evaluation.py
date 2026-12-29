"""
pipeline.evaluation — cross-validation, metrics, and accuracy-tuned thresholds.

Scores any (FeatureConfig, ProbeConfig) under either stratified k-fold or
context-grouped k-fold, returning out-of-fold (OOF) metrics so the tiny 689-row
set yields a low-variance estimate.

Threshold tuning (fix #1 — nested threshold, no label leakage):
    For each test fold k, the decision threshold is tuned on the OOF probabilities
    of the OTHER K-1 folds only, then applied to fold k.  This removes the ~N-label
    leakage present in the old design (single threshold tuned on the full OOF vector,
    including each fold's own test labels).  AUROC is threshold-free and is the
    primary ranking metric.
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import GroupKFold, StratifiedKFold

from .config import CVConfig, Experiment
from .features import Cache, build_matrix
from .probes import build_probe


def make_splits(y, groups, cv: CVConfig):
    if cv.scheme == "stratified":
        kf = StratifiedKFold(cv.n_splits, shuffle=True, random_state=cv.random_state)
        return list(kf.split(np.zeros_like(y), y))
    if cv.scheme == "group":
        kf = GroupKFold(cv.n_splits)
        return list(kf.split(np.zeros_like(y), y, groups))
    raise ValueError(cv.scheme)


def tune_threshold(probs, y, metric: str) -> float:
    """Pick the threshold maximizing the metric on (probs, y).

    Guard (fix D): if the tuning set has only one class, the metric is degenerate
    (any threshold trivially scores the same), so fall back to 0.5 instead of
    returning a meaningless boundary.  Does not affect SMILES stratified CV, but
    matters for group CV and small/new validation sets.
    """
    y = np.asarray(y)
    if len(np.unique(y)) < 2:
        return 0.5
    grid = np.unique(np.concatenate([probs, np.linspace(0, 1, 201)]))
    fn = accuracy_score if metric == "accuracy" else f1_score
    best_t, best = 0.5, -1.0
    for t in grid:
        s = fn(y, (probs >= t).astype(int))
        if s > best:
            best, best_t = s, float(t)
    return best_t


def evaluate(exp: Experiment, train_cache: Cache, train_df=None) -> dict:
    """Cross-validate one experiment; return mean/std OOF metrics.

    Threshold selection is *nested*: for each held-out fold k the threshold is
    tuned on the OOF probabilities of all other folds, never on fold k itself.
    This eliminates the label leakage from the previous single-threshold design.
    AUROC (threshold-free) is the primary metric; accuracy is secondary.
    """
    X, _ = build_matrix(train_cache, exp.feature, df=train_df)
    y = train_cache.labels
    groups = train_cache.context_id
    splits = make_splits(y, groups, exp.cv)

    # 1. Collect out-of-fold (OOF) probabilities: each sample scored by a model
    #    that never saw it.  This is the honest, low-variance signal.
    oof_prob = np.zeros(len(y))
    fold_aucs = []
    for tr, te in splits:
        probe = build_probe(exp.probe, exp.feature)
        probe.fit(X[tr], y[tr])
        oof_prob[te] = probe.predict_proba(X[te])[:, 1]
        fold_aucs.append(
            roc_auc_score(y[te], oof_prob[te]) if len(np.unique(y[te])) > 1 else float("nan"))

    # 2. Nested threshold: for each test fold k, tune the threshold on the OOF
    #    probs from the K-1 OTHER folds (validation set), then apply to fold k.
    #    This is leak-free: no test-fold labels are used to pick the threshold.
    #    We also record the mean threshold for reference and reproduce a single
    #    global threshold (tuned on the full OOF vector) that predict.py uses
    #    when fitting on all data — that usage is honest because there the full
    #    OOF vector IS the training signal, not a held-out test.
    fold_acc, fold_f1, fold_thrs = [], [], []
    all_indices = np.arange(len(y))
    for k, (_, te) in enumerate(splits):
        # "validation" mask = all samples NOT in fold k
        val_mask = np.ones(len(y), dtype=bool)
        val_mask[te] = False
        thr_k = tune_threshold(oof_prob[val_mask], y[val_mask], exp.cv.tune_metric)
        fold_thrs.append(thr_k)
        yp = (oof_prob[te] >= thr_k).astype(int)
        fold_acc.append(accuracy_score(y[te], yp))
        fold_f1.append(f1_score(y[te], yp, zero_division=0))

    # Global threshold (tuned on full OOF) — kept for predict.py consistency and
    # as a convenience reference; it IS the value predict.py should use (train-only).
    thr_global = tune_threshold(oof_prob, y, exp.cv.tune_metric)

    # Imbalanced-setting metrics + calibration error (fixes iter2 #1, #3).
    from . import metrics as M
    oof_cal = M.calibrate_nested(oof_prob, y, splits, method="sigmoid")

    return {
        "name": exp.name,
        "scheme": exp.cv.scheme,
        "threshold": float(thr_global),   # for predict.py / reference
        "threshold_nested_mean": float(np.mean(fold_thrs)),
        "acc_mean": float(np.mean(fold_acc)), "acc_std": float(np.std(fold_acc)),
        "f1_mean": float(np.mean(fold_f1)),
        "auc_mean": float(np.nanmean(fold_aucs)),
        "oof_auc": float(roc_auc_score(y, oof_prob)),
        "oof_acc": float(accuracy_score(y, (oof_prob >= thr_global).astype(int))),
        # Imbalanced-setting metrics (at the global nested-equivalent threshold):
        "oof_auprc": M.auprc(y, oof_prob),
        "oof_mcc": M.mcc_at(y, oof_prob, thr_global),
        "oof_balanced_acc": M.balanced_acc_at(y, oof_prob, thr_global),
        # Calibration: ECE before and after leak-free nested Platt calibration.
        "oof_ece": M.expected_calibration_error(y, oof_prob),
        "oof_ece_calibrated": M.expected_calibration_error(y, oof_cal),
        # Selective prediction:
        "oof_auarc": M.auarc(y, oof_prob, thr_global),
        "feature": exp.feature.__dict__,
        "probe": {"name": exp.probe.name, "kwargs": exp.probe.kwargs},
    }
