"""
pipeline.plots — figures for the research report.

Generates, into results/figures/, the visualizations that explain the solution:

  1. eda_overview.png       — class balance, response length, grounding by label
  2. layer_separability.png — per-layer probe AUROC for each pooling (the model pass)
  3. sweep_leaderboard.png  — accuracy + AUROC across all approaches
  4. final_model.png        — OOF ROC curve + threshold-vs-accuracy for SELECTED

Everything reads the cache (no GPU). Run with `python run.py plots`.
"""

from __future__ import annotations

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from . import config, data, experiments
from .evaluation import evaluate, make_splits, tune_threshold
from .features import Cache, build_matrix
from .probes import build_probe

FIG_DIR = os.path.join(config.RESULTS_DIR, "figures")
C_TRUTH, C_HALLU, C_ACC, C_AUC = "#2a9d8f", "#e76f51", "#264653", "#e9c46a"


def _save(fig, name):
    os.makedirs(FIG_DIR, exist_ok=True)
    path = os.path.join(FIG_DIR, name)
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    print(f"[plots] wrote {path}")


# --------------------------------------------------------------------------- #
def plot_eda():
    df = data.load(config.DATA_FILE)
    y = df["label"].astype(int).values
    rlen = df["response"].str.split().apply(len).values
    Xs, names = data.surface_features(df)
    grounding = Xs[:, 0]

    fig, ax = plt.subplots(1, 3, figsize=(13, 3.8))

    ax[0].bar(["truthful (0)", "hallucinated (1)"], [(y == 0).sum(), (y == 1).sum()],
              color=[C_TRUTH, C_HALLU])
    ax[0].axhline((y == 1).sum(), ls="--", c="grey", lw=1)
    ax[0].set_title(f"Class balance\nmajority baseline = {max(y.mean(), 1 - y.mean()):.1%}")
    ax[0].set_ylabel("samples")

    bins = np.linspace(0, 250, 40)
    ax[1].hist(rlen[y == 0], bins=bins, alpha=0.7, color=C_TRUTH, label="truthful", density=True)
    ax[1].hist(rlen[y == 1], bins=bins, alpha=0.7, color=C_HALLU, label="hallucinated", density=True)
    ax[1].set_title("Response length"); ax[1].set_xlabel("words"); ax[1].legend()

    ax[2].hist(grounding[y == 0], bins=25, alpha=0.7, color=C_TRUTH, label="truthful", density=True)
    ax[2].hist(grounding[y == 1], bins=25, alpha=0.7, color=C_HALLU, label="hallucinated", density=True)
    ax[2].axvline(grounding[y == 0].mean(), c=C_TRUTH, ls="--")
    ax[2].axvline(grounding[y == 1].mean(), c=C_HALLU, ls="--")
    ax[2].set_title("Lexical grounding\n(resp words found in context)")
    ax[2].set_xlabel("grounding ratio"); ax[2].legend()

    fig.suptitle("EDA — SMILES-2026 hallucination dataset (n=689)", y=1.03, fontsize=12)
    _save(fig, "eda_overview.png")


# --------------------------------------------------------------------------- #
def plot_layer_separability(model_name=None):
    model_name = model_name or config.MODELS[0]
    cache = Cache(model_name, "train")
    y = cache.labels
    cv = list(StratifiedKFold(5, shuffle=True, random_state=0).split(np.zeros_like(y), y))

    fig, ax = plt.subplots(figsize=(8, 4.5))
    for pool in config.POOLINGS:
        arr = cache.pool(pool).astype(np.float32)
        aucs = []
        for L in range(cache.n_layers):
            clf = make_pipeline(StandardScaler(),
                                LogisticRegression(max_iter=2000, class_weight="balanced"))
            p = cross_val_predict(clf, arr[:, L, :], y, cv=cv, method="predict_proba")[:, 1]
            aucs.append(roc_auc_score(y, p))
        style = dict(lw=2.4, zorder=3) if pool == "max_resp" else dict(lw=1.4, alpha=0.85)
        ax.plot(range(cache.n_layers), aucs, marker="o", ms=3, label=pool, **style)

    ax.axhline(0.5, c="grey", ls=":", lw=1, label="chance")
    ax.set_xlabel("hidden layer (0 = embeddings, 24 = final)")
    ax.set_ylabel("OOF AUROC of a linear probe")
    ax.set_title(f"Per-layer truthfulness separability — {model_name}\n"
                 "signal peaks mid-stack, not at the final layer")
    ax.legend(title="pooling", ncol=2, fontsize=9)
    ax.grid(alpha=0.25)
    _save(fig, "layer_separability.png")


# --------------------------------------------------------------------------- #
def plot_sweep():
    import json
    path = os.path.join(config.RESULTS_DIR, "sweep.json")
    rows = json.load(open(path))
    rows = sorted(rows, key=lambda r: r["oof_acc"])
    names = [r["name"] for r in rows]
    acc = [r["oof_acc"] * 100 for r in rows]
    auc = [r["oof_auc"] * 100 for r in rows]
    yy = np.arange(len(names))

    fig, ax = plt.subplots(figsize=(9, 6))
    ax.barh(yy - 0.2, acc, height=0.4, color=C_ACC, label="accuracy")
    ax.barh(yy + 0.2, auc, height=0.4, color=C_AUC, label="AUROC")
    ax.axvline(70.1, c=C_HALLU, ls="--", lw=1.5, label="majority baseline (70.1%)")
    sel = experiments.SELECTED
    for i, n in enumerate(names):
        ax.text(acc[i] + 0.3, yy[i] - 0.2, f"{acc[i]:.1f}", va="center", fontsize=8)
        if n == sel:
            ax.get_yticklabels()
    ax.set_yticks(yy)
    ax.set_yticklabels([f"★ {n}" if n == sel else n for n in names], fontsize=9)
    ax.set_xlim(50, 80); ax.set_xlabel("percent")
    ax.set_title("Approach sweep — accuracy & AUROC (5-fold OOF)\n★ = selected")
    ax.legend(loc="lower right"); ax.grid(axis="x", alpha=0.25)
    _save(fig, "sweep_leaderboard.png")


# --------------------------------------------------------------------------- #
def plot_final_model(model_name=None):
    model_name = model_name or config.MODELS[0]
    exp = experiments.get(experiments.SELECTED)
    cache = Cache(model_name, "train")
    df = data.load(config.DATA_FILE)
    X, _ = build_matrix(cache, exp.feature, df=df)
    y = cache.labels

    oof = np.zeros(len(y))
    for tr, te in make_splits(y, cache.context_id, exp.cv):
        pb = build_probe(exp.probe, exp.feature)
        pb.fit(X[tr], y[tr])
        oof[te] = pb.predict_proba(X[te])[:, 1]

    fpr, tpr, _ = roc_curve(y, oof)
    auc = roc_auc_score(y, oof)
    thr_grid = np.linspace(0.05, 0.95, 181)
    accs = [accuracy_score(y, (oof >= t).astype(int)) for t in thr_grid]
    best_t = tune_threshold(oof, y, "accuracy")

    fig, ax = plt.subplots(1, 2, figsize=(11, 4.3))
    ax[0].plot(fpr, tpr, c=C_ACC, lw=2.2, label=f"AUROC = {auc:.3f}")
    ax[0].plot([0, 1], [0, 1], ls=":", c="grey")
    ax[0].set_xlabel("false positive rate"); ax[0].set_ylabel("true positive rate")
    ax[0].set_title(f"OOF ROC — {experiments.SELECTED}"); ax[0].legend(loc="lower right")
    ax[0].grid(alpha=0.25)

    ax[1].plot(thr_grid, np.array(accs) * 100, c=C_TRUTH, lw=2)
    ax[1].axhline(70.1, c=C_HALLU, ls="--", lw=1.2, label="baseline 70.1%")
    ax[1].axvline(best_t, c=C_ACC, ls="--", lw=1.2, label=f"chosen thr = {best_t:.2f}")
    ax[1].scatter([best_t], [max(accs) * 100], c=C_ACC, zorder=5)
    ax[1].set_xlabel("decision threshold"); ax[1].set_ylabel("accuracy (%)")
    ax[1].set_title("Threshold vs accuracy\n(imbalance pushes optimum below 0.5)")
    ax[1].legend(); ax[1].grid(alpha=0.25)
    _save(fig, "final_model.png")


def plot_cross_dataset(model_name=None, pooling="max_resp"):
    """Overlay per-layer separability for every dataset + the transfer summary."""
    import json
    model_name = model_name or config.MODELS[0]
    cv = None

    fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))

    # Left: per-layer AUROC per dataset, x normalized to relative depth so
    # backbones of different depth (Qwen 25 vs Llama 33 layers) overlay.
    for ds in config.DATASETS:
        model = config.dataset_model(ds)
        try:
            cache = Cache(model, "train", ds)
        except FileNotFoundError:
            continue
        y = cache.labels
        cv = list(StratifiedKFold(5, shuffle=True, random_state=0).split(np.zeros_like(y), y))
        arr = cache.pool(pooling).astype(np.float32)
        aucs = []
        for L in range(cache.n_layers):
            clf = make_pipeline(StandardScaler(),
                                LogisticRegression(max_iter=2000, class_weight="balanced"))
            p = cross_val_predict(clf, arr[:, L, :], y, cv=cv, method="predict_proba")[:, 1]
            aucs.append(roc_auc_score(y, p))
        depth = np.linspace(0, 1, cache.n_layers)
        ax[0].plot(depth, aucs, marker="o", ms=3, lw=2,
                   label=f"{ds} ({model.split('/')[-1]})")
    ax[0].axhline(0.5, c="grey", ls=":", lw=1)
    ax[0].set_xlabel("relative depth (0 = embeddings, 1 = final layer)")
    ax[0].set_ylabel("OOF AUROC")
    ax[0].set_title(f"Per-layer separability across datasets\n(pooling={pooling})")
    ax[0].legend(title="dataset", fontsize=8); ax[0].grid(alpha=0.25)

    # Right: within vs transfer AUROC, from results/compare.json if present.
    cpath = os.path.join(config.RESULTS_DIR, "compare.json")
    if os.path.exists(cpath):
        c = json.load(open(cpath))
        labels, vals, colors = [], [], []
        for r in c["within"]:
            labels.append(f"{r['dataset']}\n(within)"); vals.append(r["auroc"] * 100); colors.append(C_TRUTH)
        for t in c["transfer"]:
            labels.append(f"{t['src']}→{t['dst']}\n(transfer)"); vals.append(t["auroc"] * 100); colors.append(C_HALLU)
        xx = np.arange(len(labels))
        ax[1].bar(xx, vals, color=colors)
        for i, v in enumerate(vals):
            ax[1].text(i, v + 0.5, f"{v:.1f}", ha="center", fontsize=9)
        ax[1].axhline(50, c="grey", ls=":", lw=1, label="chance (AUROC 50)")
        ax[1].set_xticks(xx); ax[1].set_xticklabels(labels, fontsize=8)
        ax[1].set_ylabel("AUROC"); ax[1].set_ylim(45, 85)
        ax[1].set_title("Within-dataset vs cross-dataset transfer")
        ax[1].legend()
    else:
        ax[1].text(0.5, 0.5, "run `python run.py compare` first",
                   ha="center", va="center", transform=ax[1].transAxes)
        ax[1].axis("off")

    _save(fig, "cross_dataset.png")


def plot_all(model_name=None):
    plot_eda()
    plot_layer_separability(model_name)
    plot_sweep()
    plot_final_model(model_name)
    if len([d for d in config.DATASETS
            if os.path.exists(config.cache_path(config.dataset_model(d), "train", d))]) > 1:
        plot_cross_dataset(model_name)
