"""
pipeline.predict — fit the selected experiment on all train data and emit
``predictions.csv`` in the standard format (id,label).
"""

from __future__ import annotations

import os

import numpy as np
import pandas as pd

from . import config, data, experiments
from .evaluation import make_splits, tune_threshold
from .features import Cache, build_matrix
from .probes import build_probe


def make_predictions(model_name: str | None = None,
                     exp_name: str | None = None,
                     out_file: str | None = None) -> str:
    model_name = model_name or config.MODELS[0]
    exp = experiments.get(exp_name or experiments.SELECTED)
    out_file = out_file or os.path.join(config.ROOT, "predictions.csv")

    train_df = data.load(config.DATA_FILE)
    test_df = data.load(config.TEST_FILE)
    tr_cache = Cache(model_name, "train")
    te_cache = Cache(model_name, "test")

    Xtr, _ = build_matrix(tr_cache, exp.feature, df=train_df)
    Xte, _ = build_matrix(te_cache, exp.feature, df=test_df)
    y = tr_cache.labels

    # Freeze the decision threshold the same way the CV reported it: tune on
    # out-of-fold train probabilities, then apply to the test scores.
    oof = np.zeros(len(y))
    for tr, te in make_splits(y, tr_cache.context_id, exp.cv):
        pb = build_probe(exp.probe, exp.feature)
        pb.fit(Xtr[tr], y[tr])
        oof[te] = pb.predict_proba(Xtr[te])[:, 1]
    thr = tune_threshold(oof, y, exp.cv.tune_metric)

    probe = build_probe(exp.probe, exp.feature)
    probe.fit(Xtr, y)
    pred = (probe.predict_proba(Xte)[:, 1] >= thr).astype(int)

    pd.DataFrame({"id": test_df.index, "label": pred}).to_csv(out_file, index=False)
    print(f"[predict] {exp.name} (thr={thr:.3f}) -> {out_file}  "
          f"({len(pred)} rows, {int(np.sum(pred))} hallucinated)")
    return out_file
