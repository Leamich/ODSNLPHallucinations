"""
tools/geo_decompose.py — decompose geometric_only AUROC by sub-family.

Run from project root:
    python tools/geo_decompose.py
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import cross_val_predict, StratifiedKFold

from pipeline import config, data
from pipeline.features import Cache

model = config.dataset_model('smiles')
cache = Cache(model, 'train', 'smiles')
train_df = data.load(config.dataset_path('smiles', 'train'))
y = cache.labels
geo = cache.geo
geo_names = cache.geo_names

print('Geo column names:', geo_names)
print()

cv = StratifiedKFold(5, shuffle=True, random_state=42)

def probe_auroc(X, y, cv):
    clf = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000, class_weight='balanced'))
    if X.shape[1] == 0:
        return float('nan')
    prob = cross_val_predict(clf, X, y, cv=cv, method='predict_proba')[:, 1]
    return float(roc_auc_score(y, prob))

# Identify column families
norm_idx = [i for i, n in enumerate(geo_names) if 'norm' in n]
eigen_idx = [i for i, n in enumerate(geo_names) if 'eigen' in n]
drift_idx = [i for i, n in enumerate(geo_names) if 'drift' in n]

print('--- Geo sub-family AUROC (5-fold stratified CV, logreg) ---')
print('norm-only  (%d cols): AUROC %.4f' % (len(norm_idx), probe_auroc(geo[:, norm_idx], y, cv)))
print('eigen-only (%d cols): AUROC %.4f' % (len(eigen_idx), probe_auroc(geo[:, eigen_idx], y, cv)))
print('drift-only (%d cols): AUROC %.4f' % (len(drift_idx), probe_auroc(geo[:, drift_idx], y, cv)))
print('all geo    (%d cols): AUROC %.4f' % (geo.shape[1], probe_auroc(geo, y, cv)))
print()

# Per-column single-feature AUROC
print('--- Per-column single-feature AUROC ---')
for i, name in enumerate(geo_names):
    col = geo[:, [i]]
    try:
        auc = probe_auroc(col, y, cv)
    except Exception as e:
        auc = float('nan')
    variance = float(np.var(geo[:, i]))
    print('  %-20s var=%.6f  AUROC=%.4f' % (name, variance, auc))

# Note about geo_drift_L8 being constant
print()
print('Note: geo_drift_L8 has zero variance (constant=1.0 for all samples).')
print('      L8 is the FIRST geo layer; extract.py sets drift=1.0 when there is no')
print('      previous layer to compare against (cosine self-similarity = 1.0).')
print('      It is therefore a dead column carrying no signal (single-feature AUROC=0.5).')
