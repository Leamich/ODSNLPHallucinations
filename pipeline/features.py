"""
pipeline.features — fast assembly of a feature matrix from a cache + FeatureConfig.

No model forward passes here: everything reads the cached pooled vectors, so a
new approach costs milliseconds.
"""

from __future__ import annotations

import numpy as np

from . import config, data
from .config import FeatureConfig


class Cache:
    """Lazy view over a single (dataset, model, split) ``.npz`` cache."""

    def __init__(self, model_name: str, split: str, dataset: str = config.DEFAULT_DATASET):
        self.model_name = model_name
        self.split = split
        self.dataset = dataset
        self._z = np.load(config.cache_path(model_name, split, dataset), allow_pickle=True)
        self.n_layers = self._z["pool/last"].shape[1]

    def pool(self, name: str) -> np.ndarray:
        return self._z[f"pool/{name}"]                 # (N, L, H) float16

    @property
    def geo(self) -> np.ndarray:
        return self._z["geo"]

    @property
    def geo_names(self) -> list[str]:
        return list(self._z["geo_names"])

    @property
    def labels(self) -> np.ndarray:
        return self._z["labels"].astype(int)

    @property
    def context_id(self) -> np.ndarray:
        return self._z["context_id"].astype(int)


def _resolve_layers(spec, n_layers: int) -> list[int]:
    if isinstance(spec, str):
        if spec == "all":
            return list(range(n_layers))
        if spec == "last":
            return [n_layers - 1]
        if spec == "late":                              # last third of the stack
            return list(range(2 * n_layers // 3, n_layers))
        if spec == "mid":
            return list(range(n_layers // 3, 2 * n_layers // 3))
        raise ValueError(f"unknown layer spec: {spec}")
    return list(spec)


def build_matrix(cache: Cache, cfg: FeatureConfig,
                 df=None) -> tuple[np.ndarray, list[str]]:
    """Assemble ``X`` and feature names for one cache under ``cfg``.

    Surface features need the parsed DataFrame; pass it for train/test as needed.
    Standardization/PCA are NOT applied here — they are fit inside CV folds by
    the probe to avoid leakage.
    """
    layers = _resolve_layers(cfg.layers, cache.n_layers)
    blocks, names = [], []

    for pool in cfg.poolings:
        arr = cache.pool(pool)[:, layers, :].astype(np.float32)   # (N, k, H)
        N = arr.shape[0]
        blocks.append(arr.reshape(N, -1))
        names += [f"{pool}_L{L}_{j}" for L in layers for j in range(arr.shape[2])]

    if cfg.use_geometric:
        blocks.append(cache.geo.astype(np.float32))
        names += cache.geo_names

    if cfg.use_surface:
        if df is None:
            raise ValueError("use_surface=True requires the parsed DataFrame")
        sf, sn = data.surface_features(df)
        blocks.append(sf)
        names += sn

    X = np.concatenate(blocks, axis=1)
    return X, names
