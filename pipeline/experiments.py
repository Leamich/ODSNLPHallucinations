"""
pipeline.experiments — the registry of named approaches to sweep.

Add an approach by appending an Experiment.  Because the cache holds all layers
and poolings, none of these require re-extraction.  Run them all with:

    python run.py sweep
"""

from __future__ import annotations

from . import config
from .config import CVConfig, Experiment, FeatureConfig, ProbeConfig

STRAT = CVConfig(scheme="stratified")
GROUP = CVConfig(scheme="group")

# The empirically strongest layers from `run.py analyze` are mid-stack (single-
# layer AUROC peaks there for max_resp / std_resp), NOT the final layer.  On
# Qwen2.5-0.5B (25 hidden states) that band is layers 9–16.  We express it as a
# *depth fraction* so each backbone is judged on its own true mid-stack instead
# of Qwen's absolute indices: 9/25 .. 16/25 = 0.36 .. 0.64 of depth.  This
# reproduces (9..16) exactly for the 25-layer Qwen and yields (12..21) for the
# 33-layer Llama-2-7B, etc.
_BAND_LO, _BAND_HI = 0.36, 0.64


def mid_band(n_layers: int) -> tuple[int, ...]:
    """Depth-relative mid-stack band; (9..16) for n_layers=25 (SMILES/Qwen)."""
    return tuple(range(round(_BAND_LO * n_layers), round(_BAND_HI * n_layers) + 1))


def registry(dataset: str = config.DEFAULT_DATASET,
             n_layers: int | None = None) -> list[Experiment]:
    BEST = mid_band(n_layers if n_layers is not None
                    else config.dataset_n_layers(dataset))
    exps: list[Experiment] = []

    # 0. Baseline — last token, final layer (the common last-layer default).
    exps.append(Experiment(
        "baseline_last_lastlayer",
        FeatureConfig(layers="last", poolings=("last",)),
        ProbeConfig("logreg"), STRAT))

    # 1. Best single layer / pooling found by the analysis pass.
    exps.append(Experiment(
        "best_single_L13_max",
        FeatureConfig(layers=(13,), poolings=("max_resp",)),
        ProbeConfig("logreg", {"C": 0.5}), STRAT))

    # 2. Mid-band, single strong pooling, regularized logreg.
    for pool in ("max_resp", "std_resp", "mean_resp"):
        exps.append(Experiment(
            f"midband_{pool}",
            FeatureConfig(layers=BEST, poolings=(pool,), pca=128),
            ProbeConfig("logreg", {"C": 0.5}), STRAT))

    # 3. Mid-band, multi-pooling concat + PCA.
    exps.append(Experiment(
        "midband_multipool",
        FeatureConfig(layers=BEST, poolings=("max_resp", "std_resp", "mean_resp"), pca=128),
        ProbeConfig("logreg", {"C": 0.3}), STRAT))

    # 4. Geometric features only (EigenScore family) — orthogonal signal check.
    exps.append(Experiment(
        "geometric_only",
        FeatureConfig(layers="last", poolings=(), use_geometric=True),
        ProbeConfig("logreg"), STRAT))

    # 5. Surface (grounding/length) features only.
    exps.append(Experiment(
        "surface_only",
        FeatureConfig(layers="last", poolings=(), use_surface=True),
        ProbeConfig("logreg"), STRAT))

    # 6. Geometric + surface (cheap, no hidden states).
    exps.append(Experiment(
        "geo_plus_surface",
        FeatureConfig(layers="last", poolings=(), use_geometric=True, use_surface=True),
        ProbeConfig("logreg"), STRAT))

    # 7. Full fusion: mid-band pooled + geometric + surface, regularized logreg.
    exps.append(Experiment(
        "fusion_logreg",
        FeatureConfig(layers=BEST, poolings=("max_resp", "std_resp"),
                      use_geometric=True, use_surface=True, pca=128),
        ProbeConfig("logreg", {"C": 0.3}), STRAT))

    # 8. Full fusion, stronger-regularized MLP.
    exps.append(Experiment(
        "fusion_mlp",
        FeatureConfig(layers=BEST, poolings=("max_resp", "std_resp"),
                      use_geometric=True, use_surface=True, pca=128),
        ProbeConfig("mlp", {"hidden": (64,), "alpha": 1e-2}), STRAT))

    # 9. Full fusion, soft-vote ensemble of logreg + mlp.
    exps.append(Experiment(
        "fusion_ensemble",
        FeatureConfig(layers=BEST, poolings=("max_resp", "std_resp"),
                      use_geometric=True, use_surface=True, pca=128),
        ProbeConfig("ensemble", {"members": [
            {"name": "logreg", "kwargs": {"C": 0.3}},
            {"name": "mlp", "kwargs": {"hidden": (64,), "alpha": 1e-2}}]}),
        STRAT))

    # 10. Mahalanobis distance baseline on mid-band mean-resp.
    exps.append(Experiment(
        "mahalanobis_mid",
        FeatureConfig(layers=BEST, poolings=("mean_resp",), pca=64),
        ProbeConfig("mahalanobis"), STRAT))

    # 11. Fusion without PCA — let strong L2 handle the high-dim hidden block so
    #     the cheap geometric/surface signal is not crushed by PCA.
    exps.append(Experiment(
        "fusion_nopca_L2",
        FeatureConfig(layers=BEST, poolings=("max_resp", "std_resp"),
                      use_geometric=True, use_surface=True, pca=None),
        ProbeConfig("logreg", {"C": 0.05}), STRAT))

    # 12. Hidden (best single layer) + geometric + surface, no PCA, strong L2.
    exps.append(Experiment(
        "L13max_geo_surface",
        FeatureConfig(layers=(13,), poolings=("max_resp",),
                      use_geometric=True, use_surface=True, pca=None),
        ProbeConfig("logreg", {"C": 0.1}), STRAT))

    # 13. Geometric + surface + mid-band ensemble (orthogonal signals, soft vote).
    exps.append(Experiment(
        "ens_geo_surf_hidden",
        FeatureConfig(layers=BEST, poolings=("max_resp",),
                      use_geometric=True, use_surface=True, pca=128),
        ProbeConfig("ensemble", {"members": [
            {"name": "logreg", "kwargs": {"C": 0.3}},
            {"name": "mahalanobis"}]}),
        STRAT))

    # 14. Sequence model over the LAYER axis — learned attention pooling across
    #     depth instead of flattening (mid-band, max+std resp pooling).  Tests
    #     whether modeling the per-layer signal *shape* beats the linear fusion.
    exps.append(Experiment(
        "seq_attn_midband",
        FeatureConfig(layers=BEST, poolings=("max_resp", "std_resp")),
        ProbeConfig("seqlayer", {"arch": "attn"}), STRAT))

    # 15. Same, single pooling (apples-to-apples vs best_single / midband_max).
    exps.append(Experiment(
        "seq_attn_max",
        FeatureConfig(layers=BEST, poolings=("max_resp",)),
        ProbeConfig("seqlayer", {"arch": "attn"}), STRAT))

    # 16. GRU over the layer axis (higher-capacity recurrent variant).
    exps.append(Experiment(
        "seq_gru_midband",
        FeatureConfig(layers=BEST, poolings=("max_resp", "std_resp")),
        ProbeConfig("seqlayer", {"arch": "gru"}), STRAT))

    return exps


# Set to the winning experiment name after a sweep; used by predict + adapters.
# Selection rationale (see results/sweep.json, sweep_group.json):
#   - #1 by AUROC under context-grouped CV (0.773 — the honest unseen-context test).
#   - Within noise of the top stratified cluster (0.766); the top stratified entry is
#     ens_geo_surf_hidden at 0.767, but the top four are statistically tied
#     (paired-bootstrap p > 0.46 — see tools/significance_test.py).
#   - Chosen for interpretability: it fuses hidden-state + geometric + surface signal
#     with a single strong-L2 logistic regression and NO Mahalanobis component
#     (unlike ens_geo_surf_hidden), so coefficients are directly inspectable.
SELECTED = "fusion_nopca_L2"


def get(name: str, dataset: str = config.DEFAULT_DATASET,
        n_layers: int | None = None) -> Experiment:
    for e in registry(dataset, n_layers):
        if e.name == name:
            return e
    raise KeyError(name)
