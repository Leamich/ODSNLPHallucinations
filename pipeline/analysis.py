"""
pipeline.analysis — "basic pass" analysis of the model's representations.

Once the cache exists, this answers the question that drives layer selection:
*how truthful-vs-hallucinated separable is each layer, for each pooling?*  It
fits a quick logistic-regression probe per layer and reports OOF AUROC/accuracy,
producing the layer-vs-separability curve referenced in the research plan.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, roc_auc_score

from . import config
from .features import Cache


def layerwise_separability(model_name: str, pooling: str = "mean_resp",
                           scheme: str = "stratified",
                           dataset: str = config.DEFAULT_DATASET) -> pd.DataFrame:
    """Per-layer OOF AUROC/accuracy of a linear probe on one pooling."""
    cache = Cache(model_name, "train", dataset)
    y = cache.labels
    groups = cache.context_id
    arr = cache.pool(pooling).astype(np.float32)        # (N, L, H)

    from sklearn.model_selection import StratifiedKFold, GroupKFold
    cv = (StratifiedKFold(5, shuffle=True, random_state=0) if scheme == "stratified"
          else GroupKFold(5))
    cv_iter = (cv.split(arr[:, 0], y) if scheme == "stratified"
               else cv.split(arr[:, 0], y, groups))
    cv_iter = list(cv_iter)

    rows = []
    for L in range(cache.n_layers):
        XL = arr[:, L, :]
        clf = make_pipeline(StandardScaler(),
                            LogisticRegression(max_iter=2000, class_weight="balanced"))
        prob = cross_val_predict(clf, XL, y, cv=cv_iter, method="predict_proba")[:, 1]
        rows.append({
            "layer": L,
            "auroc": roc_auc_score(y, prob),
            "acc": accuracy_score(y, (prob >= 0.5).astype(int)),
        })
    df = pd.DataFrame(rows)
    print(f"\nLayer-wise separability  [{dataset}, {model_name}, pooling={pooling}, cv={scheme}]")
    print(df.to_string(index=False,
                       formatters={"auroc": "{:.3f}".format, "acc": "{:.3f}".format}))
    best = df.loc[df.auroc.idxmax()]
    print(f"  -> best layer {int(best.layer)}  AUROC {best.auroc:.3f}")
    return df


def pooling_comparison(model_name: str, scheme: str = "stratified",
                       dataset: str = config.DEFAULT_DATASET) -> pd.DataFrame:
    """Best-layer AUROC for each cached pooling — guides FeatureConfig.poolings."""
    rows = []
    for p in config.POOLINGS:
        df = layerwise_separability(model_name, p, scheme, dataset)
        b = df.loc[df.auroc.idxmax()]
        rows.append({"pooling": p, "best_layer": int(b.layer), "auroc": b.auroc})
    out = pd.DataFrame(rows).sort_values("auroc", ascending=False)
    print("\nPooling comparison (best layer each):")
    print(out.to_string(index=False, formatters={"auroc": "{:.3f}".format}))
    return out
