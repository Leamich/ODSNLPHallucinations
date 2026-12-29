"""
tools/layer_stability.py — layer-peak stability across CV seeds + relative-depth match.

Item 4: recompute per-layer separability over >=3 CV seeds, report mean+/-std per
layer and whether the peak layer is stable.
Item 5: compare the SMILES peak relative depth (layer/n_layers) to Llama-2 on
RAGTruth, using the existing caches (CPU).

Run from project root:  python tools/layer_stability.py
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import warnings
warnings.simplefilter("ignore")

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import cross_val_predict, StratifiedKFold
from sklearn.metrics import roc_auc_score

from pipeline import config
from pipeline.features import Cache

SEEDS = [0, 1, 2, 3, 4]
POOLING = "max_resp"


def layerwise_multiseed(dataset, pooling=POOLING, seeds=SEEDS):
    model = config.dataset_model(dataset)
    cache = Cache(model, "train", dataset)
    y = cache.labels
    arr = cache.pool(pooling).astype(np.float32)   # (N, L, H)
    n_layers = cache.n_layers
    per_layer = np.zeros((len(seeds), n_layers))
    for si, seed in enumerate(seeds):
        cv = StratifiedKFold(5, shuffle=True, random_state=seed)
        for L in range(n_layers):
            XL = arr[:, L, :]
            clf = make_pipeline(StandardScaler(),
                                LogisticRegression(max_iter=2000, class_weight="balanced"))
            prob = cross_val_predict(clf, XL, y, cv=cv, method="predict_proba")[:, 1]
            per_layer[si, L] = roc_auc_score(y, prob)
    return per_layer, n_layers


print("Computing layer-wise AUROC across seeds (SMILES, max_resp)...")
sm, sm_nl = layerwise_multiseed("smiles")
mean_sm = sm.mean(0); std_sm = sm.std(0)

print("\nSMILES per-layer AUROC (mean+/-std over %d seeds):" % len(SEEDS))
for L in range(sm_nl):
    star = "  <-- peak region" if mean_sm[L] >= mean_sm.max() - std_sm[mean_sm.argmax()] else ""
    if L >= 8 and L <= 18:
        print("  L%2d: %.4f +/- %.4f%s" % (L, mean_sm[L], std_sm[L], star))

# Which layer is the argmax per seed?
peak_per_seed = sm.argmax(1)
print("\nPeak layer per seed:", peak_per_seed.tolist())
print("Mean-curve peak layer: %d (AUROC %.4f +/- %.4f)" % (
    mean_sm.argmax(), mean_sm.max(), std_sm[mean_sm.argmax()]))
# Layers within 1 std of the peak
peak = mean_sm.argmax()
band = mean_sm.max() - std_sm[peak]
within = [L for L in range(sm_nl) if mean_sm[L] >= band]
print("Layers within 1 std of peak:", within)

print("\n" + "=" * 60)
print("Computing layer-wise AUROC across seeds (RAGTruth, max_resp)...")
rt, rt_nl = layerwise_multiseed("ragtruth")
mean_rt = rt.mean(0); std_rt = rt.std(0)
peak_rt = mean_rt.argmax()
print("RAGTruth mean-curve peak layer: %d / %d  (AUROC %.4f +/- %.4f)" % (
    peak_rt, rt_nl, mean_rt.max(), std_rt[peak_rt]))

print("\n" + "=" * 60)
print("RELATIVE-DEPTH MATCH (item 5)")
print("=" * 60)
print("SMILES  : peak layer %d / %d total -> relative depth %.3f" % (
    peak, sm_nl, peak / (sm_nl - 1)))
print("RAGTruth: peak layer %d / %d total -> relative depth %.3f" % (
    peak_rt, rt_nl, peak_rt / (rt_nl - 1)))
# also report best AUROC within a relative-depth window for robustness
def rel_depth(L, nl): return L / (nl - 1)
print("\nDepth of each layer near peak (for context):")
print("  SMILES   layers 10-15 -> rel depth %.2f-%.2f" % (rel_depth(10,sm_nl), rel_depth(15,sm_nl)))
print("  RAGTruth layers 14-20 -> rel depth %.2f-%.2f" % (rel_depth(14,rt_nl), rel_depth(20,rt_nl)))
