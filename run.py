"""
run.py — CLI for the hallucination-detection research pipeline.

Typical workflow:

    python run.py eda                 # dataset summary (no GPU)
    python run.py extract             # SLOW: build caches for all MODELS (GPU)
    python run.py analyze             # per-layer & per-pooling separability
    python run.py sweep               # score every approach in the registry
    python run.py predict             # emit predictions.csv from SELECTED
    python run.py all                 # extract -> analyze -> sweep -> predict

Only `extract` needs the LLM/GPU; everything after it reads the cache.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import pandas as pd

# Windows consoles default to a legacy codepage; force UTF-8 so summary tables
# with non-ASCII glyphs don't crash the run.
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass


def cmd_eda(_):
    from pipeline import data
    data.eda_report()


def cmd_extract(args):
    from pipeline import extract
    extract.extract_all(dataset=args.dataset, overwrite=args.overwrite)


def cmd_analyze(args):
    from pipeline import analysis, config
    model = args.model or config.dataset_model(args.dataset)
    analysis.pooling_comparison(model, scheme=args.scheme, dataset=args.dataset)
    analysis.layerwise_separability(model, pooling=args.pooling, scheme=args.scheme,
                                    dataset=args.dataset)


def cmd_sweep(args):
    from pipeline import config, data, experiments
    from pipeline.config import CVConfig
    from pipeline.evaluation import evaluate
    from pipeline.features import Cache

    model = args.model or config.dataset_model(args.dataset)
    train_df = data.load(config.dataset_path(args.dataset, "train"))
    cache = Cache(model, "train", args.dataset)

    # --scheme overrides each Experiment's cv scheme (fix #8).
    # GroupKFold is only meaningful when contexts repeat across rows.  RAGTruth has
    # ~one unique context per row (near leave-one-out), so group CV is not a valid
    # unseen-context test there (fix E) — refuse it and fall back to stratified.
    scheme_override = getattr(args, "scheme", None)
    if scheme_override == "group":
        n = len(train_df)
        n_groups = train_df["context_id"].nunique()
        if n_groups >= 0.9 * n:
            print(f"[sweep] WARNING: --scheme group requested but '{args.dataset}' has "
                  f"{n_groups}/{n} unique contexts (~leave-one-out). GroupKFold is not a "
                  "meaningful unseen-context test here; falling back to stratified.")
            scheme_override = "stratified"

    rows = []
    for exp in experiments.registry(args.dataset, n_layers=cache.n_layers):
        try:
            if scheme_override and scheme_override != exp.cv.scheme:
                from dataclasses import replace
                exp = replace(exp, cv=replace(exp.cv, scheme=scheme_override))
            rows.append(evaluate(exp, cache, train_df))
        except Exception as e:  # keep the sweep going if one config fails
            print(f"[sweep] {exp.name} FAILED: {e}")

    # Sort by AUROC (threshold-free, primary metric) rather than oof_acc (fix #9).
    rows.sort(key=lambda r: r["oof_auc"], reverse=True)

    print(f"\n{'approach':24s} {'auroc':>6s} {'auprc':>6s} {'mcc':>5s} "
          f"{'bacc':>6s} {'ece':>5s} {'auarc':>6s} {'acc':>6s}")
    print("-" * 70)
    for r in rows:
        print(f"{r['name']:24s} "
              f"{r['oof_auc']*100:5.1f}% {r.get('oof_auprc', 0)*100:5.1f}% "
              f"{r.get('oof_mcc', 0):5.3f} {r.get('oof_balanced_acc', 0)*100:5.1f}% "
              f"{r.get('oof_ece', 0):.3f} {r.get('oof_auarc', 0)*100:5.1f}% "
              f"{r['acc_mean']*100:5.1f}%")

    os.makedirs(config.RESULTS_DIR, exist_ok=True)
    suffix = "" if args.dataset == config.DEFAULT_DATASET else f"_{args.dataset}"
    scheme_sfx = f"_{scheme_override}" if scheme_override else ""
    out = os.path.join(config.RESULTS_DIR, f"sweep{suffix}{scheme_sfx}.json")
    with open(out, "w") as f:
        json.dump(rows, f, indent=2)
    pd.DataFrame(rows).to_csv(
        os.path.join(config.RESULTS_DIR, f"sweep{suffix}{scheme_sfx}.csv"), index=False)
    print(f"\n[sweep] leaderboard (sorted by AUROC) -> {out}")


def cmd_extract_tokens(args):
    from pipeline import extract
    extract.extract_tokens_all(dataset=args.dataset, overwrite=args.overwrite,
                               n_layers_band=args.layers, token_max=args.tmax)


def cmd_token_probe(args):
    from pipeline import token_probe
    token_probe.run_cv(dataset=args.dataset)


def cmd_predict(args):
    from pipeline import predict
    predict.make_predictions(model_name=args.model, exp_name=args.exp)


def cmd_plots(args):
    from pipeline import plots
    plots.plot_all(model_name=args.model)


def cmd_compare(args):
    from pipeline import compare
    compare.run(model=args.model)


def cmd_all(args):
    cmd_extract(args)
    cmd_analyze(args)
    cmd_sweep(args)
    cmd_predict(args)


def _datasets():
    from pipeline import config
    return config.DATASETS


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    sub.add_parser("eda").set_defaults(func=cmd_eda)

    e = sub.add_parser("extract"); e.add_argument("--overwrite", action="store_true")
    e.add_argument("--dataset", default="smiles", choices=list(_datasets()))
    e.set_defaults(func=cmd_extract)

    a = sub.add_parser("analyze")
    a.add_argument("--model"); a.add_argument("--pooling", default="mean_resp")
    a.add_argument("--scheme", default="stratified", choices=["stratified", "group"])
    a.add_argument("--dataset", default="smiles", choices=list(_datasets()))
    a.set_defaults(func=cmd_analyze)

    s = sub.add_parser("sweep"); s.add_argument("--model")
    s.add_argument("--dataset", default="smiles", choices=list(_datasets()))
    s.add_argument("--scheme", default=None, choices=["stratified", "group"],
                   help="Override CV scheme for all experiments. "
                        "Use 'group' for SMILES only (GroupKFold invalid on RAGTruth).")
    s.set_defaults(func=cmd_sweep)

    et = sub.add_parser("extract-tokens",
                        help="SLOW (GPU): cache per-token response states for option (b).")
    et.add_argument("--overwrite", action="store_true")
    et.add_argument("--dataset", default="smiles", choices=list(_datasets()))
    et.add_argument("--layers", type=int, default=4,
                    help="number of mid-stack layers to cache token states for")
    et.add_argument("--tmax", type=int, default=96,
                    help="max response tokens kept per sample")
    et.set_defaults(func=cmd_extract_tokens)

    tp = sub.add_parser("token-probe",
                        help="OOF CV of the token-axis attention probe (needs extract-tokens).")
    tp.add_argument("--dataset", default="smiles", choices=list(_datasets()))
    tp.set_defaults(func=cmd_token_probe)

    pr = sub.add_parser("predict"); pr.add_argument("--model"); pr.add_argument("--exp")
    pr.set_defaults(func=cmd_predict)

    pl = sub.add_parser("plots"); pl.add_argument("--model")
    pl.set_defaults(func=cmd_plots)

    cp = sub.add_parser("compare"); cp.add_argument("--model")
    cp.set_defaults(func=cmd_compare)

    al = sub.add_parser("all")
    al.add_argument("--model"); al.add_argument("--overwrite", action="store_true")
    al.add_argument("--pooling", default="mean_resp")
    al.add_argument("--scheme", default="stratified", choices=["stratified", "group"])
    al.add_argument("--exp")
    al.add_argument("--dataset", default="smiles", choices=list(_datasets()))
    al.set_defaults(func=cmd_all)

    args = p.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
