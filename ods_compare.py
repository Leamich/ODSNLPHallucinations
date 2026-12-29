"""Compare hallucination detectors on SMILES under stratified or grouped CV."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, average_precision_score, f1_score, roc_auc_score, roc_curve
from sklearn.pipeline import make_pipeline

from pipeline import config, data
from pipeline.evaluation import make_splits
from pipeline.features import _resolve_layers
from pipeline.probes import build_probe


ROOT = Path(__file__).resolve().parent
PROBE = "midband_max"
SUPERVISED_METHODS = (PROBE, "tfidf_prompt_response", "tfidf_response")
CACHE_NAME = "smiles__Qwen__Qwen2.5-0.5B__train.npz"
BOOTSTRAP_REPLICATES = 2_000


def load_probe_features(path, df, feature_config):
    with np.load(path, allow_pickle=False) as cache:
        for field in ("labels", "context_id"):
            column = "label" if field == "labels" else field
            if not np.array_equal(cache[field], df[column].to_numpy()):
                raise ValueError(f"Cache {field} does not match data/dataset.csv row order")
        pooled = cache["pool/max_resp"]
        layers = _resolve_layers(feature_config.layers, pooled.shape[1])
        return pooled[:, layers, :].astype(np.float32).reshape(len(df), -1)


def tfidf_classifier():
    return make_pipeline(
        TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True),
        LogisticRegression(C=1.0, class_weight="balanced", max_iter=2_000),
    )


def oof_probabilities(features, labels, splits, classifier):
    probabilities = np.empty(len(labels), dtype=float)
    for train, test in splits:
        estimator = classifier()
        estimator.fit(features[train], labels[train])
        probabilities[test] = estimator.predict_proba(features[test])[:, 1]
    return probabilities


def load_external_scores(path, n_rows):
    frame = pd.read_csv(path, dtype=str).astype(float)
    row_ids = np.arange(n_rows)
    if "row_id" not in frame or not np.array_equal(np.sort(frame["row_id"]), row_ids):
        raise ValueError("External CSV must contain each zero-based row_id exactly once")
    scores = frame.set_index("row_id").loc[row_ids]
    if scores.shape[1] == 0:
        raise ValueError("External CSV must contain at least one hallucination score column")
    scores = scores.apply(pd.to_numeric)
    if not np.isfinite(scores.to_numpy(dtype=float)).all():
        raise ValueError("Every external score must be finite")
    return scores


def threshold_raw_scores(scores, labels, splits):
    predictions = np.empty(len(labels), dtype=int)
    for train, test in splits:
        train_labels = labels[train]
        fpr, tpr, thresholds = roc_curve(train_labels, scores[train], drop_intermediate=False)
        prevalence = train_labels.mean()
        accuracy = prevalence * tpr + (1 - prevalence) * (1 - fpr)
        threshold = thresholds[np.argmax(accuracy)]
        predictions[test] = scores[test] >= threshold
    return predictions


def measure(labels, contexts, scores, decisions):
    records = [
        {
            "method": name,
            "auroc": roc_auc_score(labels, values),
            "ap": average_precision_score(labels, values),
            "f1": f1_score(labels, decisions[name], zero_division=0),
            "accuracy": accuracy_score(labels, decisions[name]),
        }
        for name, values in scores.items()
    ]
    metrics = pd.DataFrame(records).set_index("method")
    metrics["delta_auroc_vs_probe"] = metrics["auroc"] - metrics.loc[PROBE, "auroc"]

    # Resample whole context clusters and use the same draw for every method.
    rng = np.random.default_rng(42)
    clusters = [np.flatnonzero(contexts == key) for key in np.unique(contexts)]
    values = scores.to_numpy()
    boot = np.empty((BOOTSTRAP_REPLICATES, values.shape[1]))
    replicate = 0
    while replicate < BOOTSTRAP_REPLICATES:
        draw = rng.integers(len(clusters), size=len(clusters))
        idx = np.concatenate([clusters[i] for i in draw])
        if np.unique(labels[idx]).size < 2:
            continue
        # Mann-Whitney form of AUROC, with average ranks for ties.
        pos = labels[idx] == 1
        n = pos.sum()
        ranks = rankdata(values[idx], axis=0)
        boot[replicate] = (ranks[pos].sum(axis=0) - n * (n + 1) / 2) / (n * (~pos).sum())
        replicate += 1
    delta = boot - boot[:, [scores.columns.get_loc(PROBE)]]
    metrics["delta_auroc_ci_low"], metrics["delta_auroc_ci_high"] = np.quantile(
        delta, [0.025, 0.975], axis=0
    )
    return metrics


def fit_scores(df, labels, splits, cache_path, external_path):
    feature_config = config.FeatureConfig(layers="mid", poolings=("max_resp",), pca=128)
    probe_config = config.ProbeConfig("logreg", {"C": 0.3})
    probe_features = load_probe_features(cache_path, df, feature_config)
    scores = pd.DataFrame({
        PROBE: oof_probabilities(
            probe_features, labels, splits, lambda: build_probe(probe_config, feature_config)
        ),
        "tfidf_prompt_response": oof_probabilities(
            (df["prompt"] + "\n" + df["response"]).to_numpy(), labels, splits, tfidf_classifier
        ),
        "tfidf_response": oof_probabilities(
            df["response"].to_numpy(), labels, splits, tfidf_classifier
        ),
    })
    if external_path is not None:
        raw_scores = load_external_scores(external_path, len(df))
        reserved = set(scores) | {"row_id", "fold", "label"}
        if overlap := reserved.intersection(raw_scores):
            raise ValueError(f"External score column names are reserved: {sorted(overlap)}")
        scores = scores.join(raw_scores)
    return scores


def replay_scores(path, labels, folds):
    saved = pd.read_csv(path, dtype=str)
    if "row_id" not in saved:
        raise ValueError(f"{path} must contain each zero-based row_id exactly once")
    saved["row_id"] = pd.to_numeric(saved["row_id"])
    if not np.array_equal(np.sort(saved["row_id"]), np.arange(len(labels))):
        raise ValueError(f"{path} must contain each zero-based row_id exactly once")
    saved = saved.set_index("row_id").sort_index()
    for column, expected in (("fold", folds), ("label", labels)):
        if column not in saved or not np.array_equal(pd.to_numeric(saved[column]), expected):
            raise ValueError(f"{path} {column} does not match the selected CV and dataset")
    # Parse the exact saved decimal representation, including borderline predictions.
    scores = saved.drop(columns=["fold", "label"]).astype(float)
    if not set(SUPERVISED_METHODS).issubset(scores):
        raise ValueError(f"{path} is missing supervised score columns")
    if not np.isfinite(scores.to_numpy(dtype=float)).all():
        raise ValueError(f"Every score in {path} must be finite")
    probabilities = scores.loc[:, list(SUPERVISED_METHODS)].to_numpy()
    if ((probabilities < 0) | (probabilities > 1)).any():
        raise ValueError(f"Supervised scores in {path} must be probabilities")
    return scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=ROOT / "cache" / CACHE_NAME, help="SMILES train NPZ")
    parser.add_argument(
        "--external", type=Path,
        help="CSV with one row per zero-based row_id and scores increasing with hallucination risk. "
        "Defaults to results/external.csv if present.",
    )
    parser.add_argument("--group", action="store_true", help="Hold out entire contexts using GroupKFold")
    parser.add_argument("--replay", action="store_true", help="Recompute metrics from the saved scores CSV")
    args = parser.parse_args()
    if args.replay and args.external is not None:
        parser.error("--replay reads external scores from the saved scores CSV; omit --external")

    df = data.load(config.DATA_FILE)
    labels = df["label"].to_numpy(dtype=int)
    contexts = df["context_id"].to_numpy()
    scheme = "group" if args.group else "stratified"
    splits = make_splits(labels, contexts, config.CVConfig(scheme=scheme))
    folds = np.empty(len(df), dtype=int)
    for fold, (_, test) in enumerate(splits):
        folds[test] = fold

    prefix = "ods_group" if args.group else "ods"
    scores_path = ROOT / "results" / f"{prefix}_scores.csv"
    if args.replay:
        scores = replay_scores(scores_path, labels, folds)
    else:
        external = ROOT / "results/external.csv"
        external_path = args.external or (external if external.is_file() else None)
        scores = fit_scores(df, labels, splits, args.cache, external_path)

    decisions = {}
    for name, values in scores.items():
        decisions[name] = (values >= 0.5).astype(int) if name in SUPERVISED_METHODS else (
            threshold_raw_scores(values.to_numpy(), labels, splits)
        )
    metrics = measure(labels, contexts, scores, decisions)
    if not args.replay:
        scores.assign(fold=folds, label=labels)[["fold", "label", *scores]].to_csv(
            scores_path, index_label="row_id"
        )
    metrics.to_csv(ROOT / "results" / f"{prefix}_metrics.csv")
    print(metrics.round(5).to_string())


if __name__ == "__main__":
    main()
