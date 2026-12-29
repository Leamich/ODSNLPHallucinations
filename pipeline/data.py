"""
pipeline.data — dataset loading, ChatML parsing, surface features, and EDA.

The dataset is SQuAD-style: a context passage + a question are embedded in the
ChatML ``prompt`` and the model's ``response`` is judged truthful (0) or
hallucinated (1).  We parse context/question back out so we can build
group-aware splits (by context) and cheap lexical-grounding features.

Parser note (fix #4): SMILES and RAGTruth use different prompt templates.
Two per-dataset parsers are registered; ``parse_prompt`` auto-detects by
trying SMILES first then RAGTruth, and emits a warning if neither matches.
"""

from __future__ import annotations

import re
import warnings

import numpy as np
import pandas as pd

from . import config

# ---- SMILES / ChatML template -------------------------------------------------
# Pull the context (everything between the instruction and the "Note" line) and
# the question (between "Here is the question:" and "Your answer:").
_SMILES_CTX_RE = re.compile(
    r"single brief but complete sentence\.\s*(.*?)\s*Note that your answer",
    re.S,
)
_SMILES_Q_RE = re.compile(r"Here is the question:\s*(.*?)\s*Your answer:", re.S)

# ---- RAGTruth template --------------------------------------------------------
# "Below is a question: ...\nBelow are related passages: ...\nBelow is an answer:"
_RT_Q_RE = re.compile(r"Below is a question:\s*(.*?)\s*Below are related passages:", re.S)
_RT_CTX_RE = re.compile(r"Below are related passages:\s*(.*?)\s*Below is an answer:", re.S)

_WORD = re.compile(r"\w+")


def _parse_smiles(prompt: str) -> tuple[str, str] | None:
    c = _SMILES_CTX_RE.search(prompt)
    q = _SMILES_Q_RE.search(prompt)
    if c or q:
        return (c.group(1).strip() if c else "", q.group(1).strip() if q else "")
    return None


def _parse_ragtruth(prompt: str) -> tuple[str, str] | None:
    c = _RT_CTX_RE.search(prompt)
    q = _RT_Q_RE.search(prompt)
    if c or q:
        return (c.group(1).strip() if c else "", q.group(1).strip() if q else "")
    return None


def parse_prompt(prompt: str) -> tuple[str, str]:
    """Return (context, question) extracted from a ChatML prompt.

    Tries the SMILES template first, then the RAGTruth template.
    Returns ('', '') if neither matches (caller should warn).
    """
    r = _parse_smiles(prompt)
    if r is not None:
        return r
    r = _parse_ragtruth(prompt)
    if r is not None:
        return r
    return ("", "")


def load(path: str) -> pd.DataFrame:
    """Load a dataset CSV and add parsed columns + the LLM input text."""
    df = pd.read_csv(path)
    cq = df["prompt"].apply(lambda p: pd.Series(parse_prompt(p), index=["context", "question"]))
    df = pd.concat([df, cq], axis=1)
    df["text"] = df["prompt"].astype(str) + df["response"].astype(str)
    # Stable context id for group-aware CV (shared across train/test).
    df["context_id"] = pd.factorize(df["context"])[0]

    # Sanity check: warn if the parser silently failed for most rows (fix #4).
    empty_ctx_frac = (df["context"] == "").mean()
    if empty_ctx_frac > 0.05:
        warnings.warn(
            f"[data] {empty_ctx_frac:.0%} of rows have empty context after parsing "
            f"({path}). Surface grounding features will be degraded and GroupKFold "
            "will not split by context. Check that parse_prompt matches the prompt template.",
            stacklevel=2,
        )

    # Warn if GroupKFold by context would be degenerate (fix E).  RAGTruth gives
    # one unique passage-set per row, so grouping by context is effectively
    # leave-one-out — NOT a meaningful unseen-context generalization test.
    n = len(df)
    n_groups = df["context_id"].nunique()
    if n_groups >= 0.9 * n and n > 0:
        warnings.warn(
            f"[data] {n_groups}/{n} unique contexts — GroupKFold would be ~leave-one-out "
            f"and is NOT a meaningful unseen-context test for this dataset ({path}). "
            "Prefer stratified CV here.",
            stacklevel=2,
        )

    return df


# --------------------------------------------------------------------------- #
# Cheap text / grounding features (label-free; usable for train and test)
# --------------------------------------------------------------------------- #
def surface_features(df: pd.DataFrame) -> tuple[np.ndarray, list[str]]:
    """Hand-crafted lexical features, measured to carry real signal in EDA."""
    rows = []
    for _, r in df.iterrows():
        ctx_words = set(_WORD.findall(str(r["context"]).lower()))
        resp_words = _WORD.findall(str(r["response"]).lower())
        n_resp = max(len(resp_words), 1)
        grounding = sum(w in ctx_words for w in resp_words) / n_resp
        novel = 1.0 - grounding
        rows.append([
            grounding,
            novel,
            float(len(resp_words)),
            float(len(set(resp_words)) / n_resp),                 # lexical diversity
            float("unable to answer" in str(r["response"]).lower()),
            float("unable to answer" in str(r["context"]).lower()),
        ])
    names = [
        "surf_grounding", "surf_novelty", "surf_resp_len",
        "surf_diversity", "surf_resp_unable", "surf_ctx_unable",
    ]
    return np.asarray(rows, dtype=np.float32), names


# --------------------------------------------------------------------------- #
# EDA report
# --------------------------------------------------------------------------- #
def eda_report() -> dict:
    """Print and return a compact EDA summary of train + test sets."""
    train = load(config.DATA_FILE)
    test = load(config.TEST_FILE)
    y = train["label"].astype(int).values

    n_pos = int(y.sum())
    n = len(y)
    report = {
        "n_train": n, "n_test": len(test),
        "n_hallucinated": n_pos, "n_truthful": n - n_pos,
        "majority_baseline_acc": max(n_pos, n - n_pos) / n,
        "unique_contexts_train": int(train["context"].nunique()),
        "unique_questions_train": int(train["question"].nunique()),
        "test_ctx_in_train": int(test["context"].isin(set(train["context"])).sum()),
        "test_q_in_train": int(test["question"].isin(set(train["question"])).sum()),
    }

    train["rwords"] = train["response"].str.split().apply(len)
    by_label = train.groupby("label")["rwords"].median().to_dict()
    report["median_resp_words_truthful"] = by_label.get(0.0)
    report["median_resp_words_hallu"] = by_label.get(1.0)

    Xs, _ = surface_features(train)
    report["grounding_truthful"] = float(Xs[y == 0, 0].mean())
    report["grounding_hallu"] = float(Xs[y == 1, 0].mean())

    print("=" * 60)
    print(" EDA SUMMARY")
    print("=" * 60)
    for k, v in report.items():
        print(f"  {k:32s}: {v}")
    print("=" * 60)
    return report
