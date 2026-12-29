"""
tools/significance_test.py — paired bootstrap + fold t-test for AUROC.

Run from project root:
    python tools/significance_test.py
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from sklearn.metrics import roc_auc_score
from scipy import stats

from pipeline import config, data, experiments
from pipeline.evaluation import make_splits
from pipeline.features import Cache, build_matrix
from pipeline.probes import build_probe

np.random.seed(42)

model = config.dataset_model('smiles')
cache = Cache(model, 'train', 'smiles')
train_df = data.load(config.dataset_path('smiles', 'train'))
y = cache.labels


def get_oof_probs(exp_name):
    exp = experiments.get(exp_name)
    X, _ = build_matrix(cache, exp.feature, df=train_df)
    splits = make_splits(y, cache.context_id, exp.cv)
    oof = np.zeros(len(y))
    for tr, te in splits:
        probe = build_probe(exp.probe, exp.feature)
        probe.fit(X[tr], y[tr])
        oof[te] = probe.predict_proba(X[te])[:, 1]
    return oof


def get_fold_aucs(exp_name):
    exp = experiments.get(exp_name)
    X, _ = build_matrix(cache, exp.feature, df=train_df)
    splits = make_splits(y, cache.context_id, exp.cv)
    oof = np.zeros(len(y))
    for tr, te in splits:
        probe = build_probe(exp.probe, exp.feature)
        probe.fit(X[tr], y[tr])
        oof[te] = probe.predict_proba(X[te])[:, 1]
    fold_aucs = []
    for _, te in splits:
        if len(np.unique(y[te])) > 1:
            fold_aucs.append(roc_auc_score(y[te], oof[te]))
    return np.array(fold_aucs)


def bootstrap_auroc_ci(y, probs, n_boot=2000, seed=42):
    rng = np.random.RandomState(seed)
    n = len(y)
    boot = []
    for _ in range(n_boot):
        idx = rng.choice(n, n, replace=True)
        if len(np.unique(y[idx])) < 2:
            continue
        boot.append(roc_auc_score(y[idx], probs[idx]))
    return np.percentile(boot, [2.5, 97.5])


def paired_bootstrap_pval(y, probs_a, probs_b, n_boot=5000, seed=42):
    rng = np.random.RandomState(seed)
    n = len(y)
    count, total = 0, 0
    for _ in range(n_boot):
        idx = rng.choice(n, n, replace=True)
        if len(np.unique(y[idx])) < 2:
            continue
        total += 1
        d = roc_auc_score(y[idx], probs_a[idx]) - roc_auc_score(y[idx], probs_b[idx])
        if d <= 0:
            count += 1
    return count / total


COMPARE = [
    ('fusion_nopca_L2',        'SELECTED'),
    ('baseline_last_lastlayer','BASELINE'),
    ('ens_geo_surf_hidden',    'NEXT-BEST-1'),
    ('midband_max_resp',       'NEXT-BEST-2'),
    ('L13max_geo_surface',     'NEXT-BEST-3'),
]

print('Computing OOF probs...')
oof = {name: get_oof_probs(name) for name, _ in COMPARE}
fa = {name: get_fold_aucs(name) for name, _ in COMPARE}

print('\n--- OOF AUROC with 95% bootstrap CI (n_boot=2000) ---')
for name, label in COMPARE:
    ci = bootstrap_auroc_ci(y, oof[name])
    auc = roc_auc_score(y, oof[name])
    print('%s (%s): AUROC %.4f  95%%CI [%.4f, %.4f]' % (label, name, auc, ci[0], ci[1]))

print('\n--- Paired bootstrap p-values: SELECTED vs others (n_boot=5000) ---')
sel_name = COMPARE[0][0]
for name, label in COMPARE[1:]:
    obs_diff = roc_auc_score(y, oof[sel_name]) - roc_auc_score(y, oof[name])
    p = paired_bootstrap_pval(y, oof[sel_name], oof[name])
    sig = 'SIGNIFICANT' if p < 0.05 else 'NOT significant'
    print('SELECTED vs %s: delta=%+.4f  p=%.4f  %s at 5%%' % (label, obs_diff, p, sig))

print('\n--- Fold-level paired t-test on fold AUROC (5 folds) ---')
for name, label in COMPARE[1:]:
    t, p = stats.ttest_rel(fa[sel_name], fa[name])
    sig = 'SIGNIFICANT' if p < 0.05 else 'NOT significant'
    print('SELECTED vs %s: t=%.3f  p=%.4f  %s' % (label, t, p, sig))

print('\nFold AUROCs SELECTED:', fa[sel_name].round(4).tolist())
print('Fold AUROCs BASELINE:', fa['baseline_last_lastlayer'].round(4).tolist())
print('Fold AUROCs NEXT-BEST-1:', fa['ens_geo_surf_hidden'].round(4).tolist())
print('Fold AUROCs NEXT-BEST-2:', fa['midband_max_resp'].round(4).tolist())
