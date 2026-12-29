"""
tools/deepdive.py — iteration-2 deep-dive analyses (all CPU, on cached OOF probs).

Covers:
  1. Calibration: ECE pre/post nested Platt + isotonic; AUROC invariance.
  2. Selective prediction: AUARC + error at 20%/50% coverage.
  3. Confound analysis: length-only AUROC, partial-out length, truncation drop,
     within-stratum (short/long) AUROC.
  4. Better metrics: AUPRC / MCC / balanced-acc for SELECTED and baseline.

Run from project root:  python tools/deepdive.py
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import warnings
warnings.simplefilter("ignore")

import numpy as np
from sklearn.metrics import roc_auc_score

from pipeline import config, data, experiments, metrics as M
from pipeline.evaluation import make_splits, tune_threshold
from pipeline.features import Cache, build_matrix
from pipeline.probes import build_probe

np.random.seed(42)

model = config.dataset_model("smiles")
cache = Cache(model, "train", "smiles")
train_df = data.load(config.dataset_path("smiles", "train"))
y = cache.labels
z = cache._z
n_resp = z["n_resp_tokens"].astype(int)
truncated = z["truncated"].astype(int)


def oof_probs(exp_name):
    exp = experiments.get(exp_name)
    X, _ = build_matrix(cache, exp.feature, df=train_df)
    splits = make_splits(y, cache.context_id, exp.cv)
    oof = np.zeros(len(y))
    for tr, te in splits:
        pb = build_probe(exp.probe, exp.feature)
        pb.fit(X[tr], y[tr])
        oof[te] = pb.predict_proba(X[te])[:, 1]
    return oof, splits


SEL, BASE = "fusion_nopca_L2", "baseline_last_lastlayer"
oof_sel, splits = oof_probs(SEL)
oof_base, _ = oof_probs(BASE)
thr_sel = tune_threshold(oof_sel, y, "accuracy")
thr_base = tune_threshold(oof_base, y, "accuracy")

print("=" * 72)
print("1. CALIBRATION (ECE, 15-bin equal width)")
print("=" * 72)
for name, oof in [("SELECTED", oof_sel), ("BASELINE", oof_base)]:
    ece_raw = M.expected_calibration_error(y, oof)
    cal_sig = M.calibrate_nested(oof, y, splits, "sigmoid")
    cal_iso = M.calibrate_nested(oof, y, splits, "isotonic")
    ece_sig = M.expected_calibration_error(y, cal_sig)
    ece_iso = M.expected_calibration_error(y, cal_iso)
    print(f"{name}: ECE raw={ece_raw:.3f}  Platt={ece_sig:.3f}  isotonic={ece_iso:.3f}")
    print(f"         AUROC raw={roc_auc_score(y, oof):.4f}  "
          f"Platt={roc_auc_score(y, cal_sig):.4f}  isotonic={roc_auc_score(y, cal_iso):.4f}")

print()
print("=" * 72)
print("2. SELECTIVE PREDICTION (rank by |p - thr|)")
print("=" * 72)
for name, oof, thr in [("SELECTED", oof_sel, thr_sel), ("BASELINE", oof_base, thr_base)]:
    a = M.auarc(y, oof, thr)
    e20 = M.error_at_coverage(y, oof, thr, 0.20)
    e50 = M.error_at_coverage(y, oof, thr, 0.50)
    e100 = M.error_at_coverage(y, oof, thr, 1.00)
    print(f"{name}: AUARC={a:.4f}  err@20%cov={e20*100:.1f}% (prec={100-e20*100:.1f}%)  "
          f"err@50%cov={e50*100:.1f}%  err@100%={e100*100:.1f}%")

print()
print("=" * 72)
print("3a. LENGTH CONFOUND")
print("=" * 72)
# length-only probe AUROC (5-fold logreg on log response length)
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import cross_val_predict, StratifiedKFold

length = n_resp.astype(float).reshape(-1, 1)
loglen = np.log1p(n_resp.astype(float)).reshape(-1, 1)
cv5 = StratifiedKFold(5, shuffle=True, random_state=42)
clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced"))
len_prob = cross_val_predict(clf, loglen, y, cv=cv5, method="predict_proba")[:, 1]
print(f"length-only AUROC (log resp tokens): {roc_auc_score(y, len_prob):.4f}")
print(f"corr(resp_tokens, SELECTED OOF prob): {np.corrcoef(n_resp, oof_sel)[0,1]:.4f}")

# Partial out length from the SELECTED OOF prob (residualize on log length), then
# re-score AUROC of the residual.
A = np.column_stack([np.ones_like(loglen[:,0]), loglen[:,0]])
beta, *_ = np.linalg.lstsq(A, oof_sel, rcond=None)
resid = oof_sel - A @ beta
print(f"SELECTED AUROC after partialling out length (residual prob): {roc_auc_score(y, resid):.4f}")

print()
print("3b. TRUNCATION CONFOUND")
print("-" * 72)
print(f"truncated overall: {truncated.mean()*100:.1f}%")
print(f"  truncated | hallucinated(1): {truncated[y==1].mean()*100:.1f}%")
print(f"  truncated | truthful(0):     {truncated[y==0].mean()*100:.1f}%")
# Re-run SELECTED CV AUROC on non-truncated subset only
keep = truncated == 0
exp = experiments.get(SEL)
X, _ = build_matrix(cache, exp.feature, df=train_df)
Xk, yk = X[keep], y[keep]
sub_splits = list(StratifiedKFold(5, shuffle=True, random_state=42).split(Xk, yk))
oof_k = np.zeros(len(yk))
for tr, te in sub_splits:
    pb = build_probe(exp.probe, exp.feature); pb.fit(Xk[tr], yk[tr])
    oof_k[te] = pb.predict_proba(Xk[te])[:, 1]
print(f"SELECTED AUROC on non-truncated only (n={keep.sum()}): {roc_auc_score(yk, oof_k):.4f}")

print()
print("3c. WITHIN-STRATUM (short vs long response, split at median resp tokens)")
print("-" * 72)
med = np.median(n_resp)
print(f"median resp tokens = {med:.0f}")
for label, mask in [("short (<=median)", n_resp <= med), ("long (>median)", n_resp > med)]:
    ys = y[mask]; ps = oof_sel[mask]
    if len(np.unique(ys)) > 1:
        print(f"  {label:18s} n={mask.sum():3d}  pos_rate={ys.mean()*100:4.1f}%  "
              f"SELECTED AUROC={roc_auc_score(ys, ps):.4f}")
    else:
        print(f"  {label:18s} n={mask.sum():3d}  (single class, AUROC undefined)")

print()
print("=" * 72)
print("4. BETTER METRICS (imbalanced setting)")
print("=" * 72)
for name, oof, thr in [("SELECTED", oof_sel, thr_sel), ("BASELINE", oof_base, thr_base)]:
    print(f"{name}: AUPRC={M.auprc(y, oof):.4f}  MCC={M.mcc_at(y, oof, thr):.4f}  "
          f"balanced_acc={M.balanced_acc_at(y, oof, thr):.4f}")
print(f"(class balance: {y.mean()*100:.1f}% hallucinated -> AUPRC random floor = {y.mean():.3f})")

# single-token / single-word counts for the report
import pandas as pd
df_raw = pd.read_csv(config.dataset_path("smiles", "train"))
wc = df_raw["response"].astype(str).str.split().apply(len)
print()
print("Single-response stats: n_resp_tokens==1: %d ; <=2 tokens: %d ; "
      "1 word: %d ; <=2 words: %d (of %d)" % (
        int((n_resp==1).sum()), int((n_resp<=2).sum()),
        int((wc==1).sum()), int((wc<=2).sum()), len(y)))
