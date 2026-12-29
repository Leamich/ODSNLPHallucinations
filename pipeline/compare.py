"""
pipeline.compare — compare the probe across datasets and test transfer.

Two questions:
  1. Within-dataset: does the same approach reach similar AUROC on the HaluEval-QA
     analogue as on SMILES?  (`compare_within`)
  2. Cross-dataset transfer: does a probe trained on one dataset generalize to the
     other?  (`transfer`)  This is the strong test of whether the "mid-layer
     hidden-state direction" is dataset-specific or a general truthfulness signal.

Both reuse the cached hidden states (no GPU) and a shared FeatureConfig so the
feature spaces line up across datasets (same model, layers, poolings).
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import accuracy_score, roc_auc_score

from . import config, data, experiments
from .config import FeatureConfig, ProbeConfig
from .evaluation import evaluate, make_splits, tune_threshold
from .features import Cache, build_matrix
from .probes import build_probe


def _matrix(dataset: str, feat_cfg: FeatureConfig, model: str | None = None):
    model = model or config.dataset_model(dataset)
    cache = Cache(model, "train", dataset)
    df = data.load(config.dataset_path(dataset, "train"))
    X, _ = build_matrix(cache, feat_cfg, df=df)
    return X, cache.labels


def transfer(feat_cfg: FeatureConfig, probe_cfg: ProbeConfig,
             src: str, dst: str) -> dict | None:
    """Fit on *src* train, evaluate on *dst* train.  Threshold tuned on src.

    Only valid when both datasets share a backbone (same feature dimensionality);
    returns None otherwise (e.g. Qwen-0.5B vs Llama-2-7B have different dims).
    """
    Xs, ys = _matrix(src, feat_cfg)
    Xd, yd = _matrix(dst, feat_cfg)
    if Xs.shape[1] != Xd.shape[1]:
        return None

    # Tune the threshold honestly on source out-of-fold probabilities.
    from .config import CVConfig
    oof = np.zeros(len(ys))
    for tr, te in make_splits(ys, np.arange(len(ys)), CVConfig()):
        pb = build_probe(probe_cfg, feat_cfg); pb.fit(Xs[tr], ys[tr])
        oof[te] = pb.predict_proba(Xs[te])[:, 1]
    thr = tune_threshold(oof, ys, "accuracy")

    probe = build_probe(probe_cfg, feat_cfg); probe.fit(Xs, ys)
    p = probe.predict_proba(Xd)[:, 1]
    return {
        "src": src, "dst": dst,
        "auroc": float(roc_auc_score(yd, p)),
        "acc": float(accuracy_score(yd, (p >= thr).astype(int))),
        "thr": float(thr),
    }


# Adaptive feature configs (relative bands) so each backbone is judged fairly,
# regardless of its depth — the SELECTED config's explicit layers are Qwen-specific.
def _adaptive_configs():
    return {
        "baseline_last": FeatureConfig(layers="last", poolings=("last",)),
        "midband_max": FeatureConfig(layers="mid", poolings=("max_resp",), pca=128),
        "late_max": FeatureConfig(layers="late", poolings=("max_resp",), pca=128),
        "fusion": FeatureConfig(layers="mid", poolings=("max_resp", "std_resp"),
                                use_geometric=True, pca=128),
    }


def compare_within() -> list[dict]:
    """Within-dataset CV on each dataset, using that dataset's own backbone and
    the best of a few adaptive (depth-relative) configs."""
    from .config import Experiment
    out = []
    for ds in config.DATASETS:
        model = config.dataset_model(ds)
        try:
            cache = Cache(model, "train", ds)
        except FileNotFoundError:
            print(f"[compare] no cache for '{ds}', skipping (run extract --dataset {ds})")
            continue
        df = data.load(config.dataset_path(ds, "train"))
        y = cache.labels
        best = None
        for name, fc in _adaptive_configs().items():
            r = evaluate(Experiment(name, fc, ProbeConfig("logreg", {"C": 0.3})), cache, df)
            if best is None or r["oof_auc"] > best["auroc"]:
                best = {"config": name, "acc": r["oof_acc"], "auroc": r["oof_auc"]}
        out.append({"dataset": ds, "model": model.split("/")[-1], "n": len(y),
                    "baseline": float(max(y.mean(), 1 - y.mean())), **best})
    return out


def run(model: str | None = None) -> dict:
    """Print the cross-dataset methodology comparison and return it."""
    print("\n=== Within-dataset: does a mid-layer probe beat the baseline? ===")
    print(f"{'dataset':9s} {'backbone':22s} {'n':>5s} {'baseline':>8s} "
          f"{'best_cfg':>12s} {'acc':>6s} {'auroc':>6s}")
    within = compare_within()
    for r in within:
        print(f"{r['dataset']:9s} {r['model']:22s} {r['n']:5d} {r['baseline']*100:7.1f}% "
              f"{r['config']:>12s} {r['acc']*100:5.1f}% {r['auroc']*100:5.1f}%")

    # Transfer is only defined within a shared backbone; report when applicable.
    exp = experiments.get(experiments.SELECTED)
    transfers = []
    dsets = list(config.DATASETS)
    for s in dsets:
        for d in dsets:
            if s == d:
                continue
            t = transfer(exp.feature, exp.probe, s, d)
            if t is not None:
                transfers.append(t)
    if transfers:
        print("\n=== Cross-dataset transfer (shared backbone only) ===")
        for t in transfers:
            print(f"{t['src']} -> {t['dst']}: acc {t['acc']*100:.1f}%  auroc {t['auroc']*100:.1f}%")
    else:
        print("\n[compare] cross-dataset transfer N/A (datasets use different "
              "backbones -> different feature spaces)")

    import json, os
    res = {"within": within, "transfer": transfers, "approach": experiments.SELECTED}
    os.makedirs(config.RESULTS_DIR, exist_ok=True)
    with open(os.path.join(config.RESULTS_DIR, "compare.json"), "w") as f:
        json.dump(res, f, indent=2)
    print(f"\n[compare] -> {os.path.join(config.RESULTS_DIR, 'compare.json')}")
    return res
