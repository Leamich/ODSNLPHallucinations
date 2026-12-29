"""Collect independently scored rows and generate the paper's tables."""
import argparse
from pathlib import Path

import pandas as pd
from sklearn.metrics import roc_auc_score

from ods_compare import SUPERVISED_METHODS, load_external_scores
from pipeline import config, data

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
REPORT = ROOT / "report"
NAMES = {
    "midband_max": "Линейный классификатор", "tfidf_response": "TF--IDF по ответу",
    "tfidf_prompt_response": "TF--IDF по всему тексту", "nli": "DeBERTa NLI",
    "hhem": "HHEM-2.1", "nll": "Средняя NLL", "entropy": "Средняя энтропия",
    "judge": "Qwen как судья",
}


def collect():
    n = len(data.load(config.DATA_FILE))
    scores = pd.concat([load_external_scores(RESULTS / f"{name}.csv", n)
                        for name in ("nli", "hhem", "qwen")], axis=1, verify_integrity=True)
    if set(scores) != set(NAMES).difference(SUPERVISED_METHODS):
        raise ValueError("Expected all five neural risk scores")
    scores.to_csv(RESULTS / "external.csv", index_label="row_id")


def curves(scores):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import precision_recall_curve, roc_curve

    fig, (roc, pr) = plt.subplots(1, 2, figsize=(7.1, 3.15), layout="constrained")
    roc.plot([0, 1], [0, 1], "--", color="0.7", lw=1)
    pr.axhline(scores.label.mean(), ls="--", color="0.7", lw=1)
    for name, color in (("midband_max", "#173c59"), ("hhem", "#ce5828"),
                        ("tfidf_response", "#008477"), ("nli", "#9474ac")):
        fpr, tpr, _ = roc_curve(scores.label, scores[name])
        prec, rec, _ = precision_recall_curve(scores.label, scores[name])
        roc.step(fpr, tpr, where="post", color=color, lw=1.25, label=NAMES[name].replace("--", "-"))
        pr.step(rec, prec, where="post", color=color, lw=1.25)
    roc.set(xlabel="Доля ложных срабатываний", ylabel="Доля верных срабатываний", ylim=(0, 1.02))
    pr.set(xlabel="Полнота", ylabel="Точность", ylim=(0, 1.02))
    for ax in (roc, pr):
        ax.set_xlim(0, 1)
        ax.tick_params(labelsize=8)
        ax.spines[["right", "top"]].set_visible(False)
    roc.legend(loc="lower right", frameon=False, fontsize=8)
    fig.savefig(REPORT / "curves.pdf", metadata={"CreationDate": None})
    plt.close(fig)


def tables():
    primary, grouped = [pd.read_csv(RESULTS / f"{prefix}_metrics.csv", index_col=0)
                        for prefix in ("ods", "ods_group")]
    for prefix, metrics in (("ods", primary), ("ods_group", grouped)):
        if set(metrics.index) != set(NAMES):
            raise ValueError(f"Expected all eight detectors in {prefix}_metrics.csv")
        scores = pd.read_csv(RESULTS / f"{prefix}_scores.csv", dtype=str).astype(float)
        for k in NAMES:
            if abs(roc_auc_score(scores.label, scores[k]) - metrics.loc[k, "auroc"]) > 1e-10:
                raise ValueError(f"Stale AUROC for {prefix} / {k}")
    lines, gaps = [], []
    for k, name in NAMES.items():
        p, g = primary.loc[k], grouped.loc[k]
        lines.append(f"{name} & {p.auroc:.3f} & {g.auroc:.3f} & {p.ap:.3f} & {p.f1:.3f} & {p.accuracy:.3f} " + r"\\")
        if k != "midband_max":
            def interval(row):
                return (f"$ {row.delta_auroc_vs_probe:+.3f}\\; "
                        f"[{row.delta_auroc_ci_low:+.3f}, {row.delta_auroc_ci_high:+.3f}] $")
            gaps.append(f"{name} & {interval(p)} & {interval(g)} " + r"\\")
    for name, rows in (("metrics", lines), ("gaps", gaps)):
        (REPORT / f"{name}.tex").write_text("\n".join(rows) + "\n", encoding="utf-8")
    curves(pd.read_csv(RESULTS / "ods_scores.csv", dtype=str).astype(float))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["collect", "tables"])
    args = parser.parse_args()
    (collect if args.action == "collect" else tables)()
