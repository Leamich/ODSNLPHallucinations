"""
pipeline.config — central configuration for the research pipeline.

The pipeline is split into a slow stage and a fast stage so that many
approaches can be compared cheaply:

  • slow  : run each LLM forward pass ONCE and cache rich per-layer pooled
            hidden states + geometric scalars to disk  (pipeline.extract).
  • fast  : assemble a feature matrix from the cache for a given FeatureConfig
            and score any ProbeConfig under cross-validation  (pipeline.run).

Because the cache stores *all* layers and *several* pooling strategies, a new
approach is just a new (FeatureConfig, ProbeConfig) pair — no re-extraction.
Multiple LLM backbones are first-class: list them in ``MODELS`` and each gets
its own cache file.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field

import numpy as np

# --------------------------------------------------------------------------- #
# Paths
# --------------------------------------------------------------------------- #
ROOT        = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_FILE   = os.path.join(ROOT, "data", "dataset.csv")
TEST_FILE   = os.path.join(ROOT, "data", "test.csv")
CACHE_DIR   = os.path.join(ROOT, "cache")
RESULTS_DIR = os.path.join(ROOT, "results")

# Datasets the pipeline can extract/evaluate.  Each names the backbone that
# GENERATED its responses (so the hidden states come from the same model) plus
# the max token length / batch used during extraction.
#   ragtruth — RAGTruth-QA, Llama-2-7B-chat, human labels (primary; built by
#              tools/build_ragtruth.py).
#   smiles   — SQuAD-derived, Qwen2.5-0.5B self-generations, auto labels (additional).
DATASETS = {
    "smiles": {
        "train": DATA_FILE, "test": TEST_FILE,
        "model": "Qwen/Qwen2.5-0.5B", "max_length": 512, "batch": 8,
        "n_hidden_states": 25,  # 24 layers + embeddings
    },
    # RAGTruth-QA, Llama-2-7B-chat slice: real generations with human response-level
    # hallucination labels, pooled from the SAME (open) model — the primary dataset.
    "ragtruth": {
        "train": os.path.join(ROOT, "data_ragtruth", "dataset.csv"),
        "model": "NousResearch/Llama-2-7b-chat-hf",  # ungated mirror of meta-llama
        "max_length": 1024, "batch": 8, "n_hidden_states": 33,  # 32 layers + embeddings
    },
}
DEFAULT_DATASET = "smiles"


def dataset_path(dataset: str, split: str) -> str:
    return DATASETS[dataset][split]


def dataset_model(dataset: str) -> str:
    return DATASETS[dataset].get("model", MODELS[0])


def dataset_maxlen(dataset: str) -> int:
    return DATASETS[dataset].get("max_length", MAX_LENGTH)


def dataset_batch(dataset: str) -> int:
    return DATASETS[dataset].get("batch", BATCH_SIZE)


def dataset_n_layers(dataset: str) -> int:
    """Number of hidden-state tensors (= transformer layers + 1 embedding layer)."""
    return DATASETS[dataset].get("n_hidden_states", 25)

# --------------------------------------------------------------------------- #
# Default backbone + extraction settings, used when a dataset does not override
# them (see the per-dataset "model"/"max_length"/"batch" keys above).
# --------------------------------------------------------------------------- #
MODELS: list[str] = ["Qwen/Qwen2.5-0.5B"]

MAX_LENGTH = 512
BATCH_SIZE = 8

# Pooling strategies computed and cached for every layer of every sample.
# Downstream FeatureConfigs select among these without re-extraction.
POOLINGS = ("mean_all", "mean_resp", "last", "max_resp", "std_resp")

# Layers on which the (more expensive) geometric scalars are computed.
# 0 = embeddings, 24 = final layer for Qwen2.5-0.5B (25 hidden states total).
GEO_LAYERS = (8, 12, 16, 20, 24)


def cache_path(model_name: str, split: str, dataset: str = DEFAULT_DATASET) -> str:
    """Cache file for a (dataset, model, split).  ``split`` ∈ {'train','test'}."""
    safe = model_name.replace("/", "__")
    return os.path.join(CACHE_DIR, f"{dataset}__{safe}__{split}.npz")


# --------------------------------------------------------------------------- #
# Per-token cache (opt-in, for the token-axis attention probe / option b).
# The default cache discards token-level states; this one keeps the response
# tokens for a small mid-stack band so a probe can LEARN the pooling instead of
# using fixed max/std.  It is large (gitignored) and written by `extract-tokens`.
#   N_TOKEN_LAYERS  evenly-spaced mid-stack layers cached (computed per backbone)
#   TOKEN_MAX       cap on response tokens kept per sample (pad/truncate)
# Size ≈ N * N_TOKEN_LAYERS * TOKEN_MAX * H * 2 bytes (float16).
# --------------------------------------------------------------------------- #
N_TOKEN_LAYERS = 4
TOKEN_MAX = 96


def token_cache_path(model_name: str, split: str, dataset: str = DEFAULT_DATASET) -> str:
    safe = model_name.replace("/", "__")
    return os.path.join(CACHE_DIR, f"{dataset}__{safe}__{split}__tokens.npz")


def mid_band_layers(n_layers: int, k: int = N_TOKEN_LAYERS) -> list[int]:
    """``k`` evenly-spaced layer indices in the middle third of an ``n_layers`` stack.

    Backbone-agnostic (25-layer Qwen → ~[8,11,14,16]; 33-layer Llama → ~[11,15,18,22]),
    so the same `extract-tokens` works for both datasets without hardcoding depths.
    """
    lo, hi = n_layers // 3, 2 * n_layers // 3
    return [int(round(x)) for x in np.linspace(lo, hi, k)]


# --------------------------------------------------------------------------- #
# Feature assembly config  (fast stage)
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class FeatureConfig:
    """How to turn the cached pooled states into one feature matrix."""
    layers: tuple[int, ...] | str = "last"   # tuple, or 'all' / 'last' / 'late'
    poolings: tuple[str, ...] = ("last",)     # subset of POOLINGS to concat
    use_geometric: bool = False               # append cached geometric scalars
    use_surface: bool = False                 # append text/grounding features
    standardize: bool = True
    pca: int | None = None                    # keep N components (None = off)


# --------------------------------------------------------------------------- #
# Probe config  (fast stage)
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class ProbeConfig:
    """Which classifier to train.  ``name`` is resolved in pipeline.probes."""
    name: str = "logreg"                      # logreg | mlp | mahalanobis | eigenscore | ensemble
    kwargs: dict = field(default_factory=dict)


# --------------------------------------------------------------------------- #
# Cross-validation config
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class CVConfig:
    scheme: str = "stratified"                # stratified | group (by context)
    n_splits: int = 5
    tune_metric: str = "accuracy"             # threshold tuned for this metric
    random_state: int = 42


@dataclass(frozen=True)
class Experiment:
    name: str
    feature: FeatureConfig
    probe: ProbeConfig
    cv: CVConfig = field(default_factory=CVConfig)
