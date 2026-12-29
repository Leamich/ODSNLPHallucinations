"""Research pipeline for SMILES-2026 hallucination detection.

Stages:
  data       — load/parse dataset, surface features, EDA
  extract    — slow: cache rich per-layer pooled hidden states (once per model)
  analysis   — basic per-layer separability pass over the model
  features   — fast: assemble a feature matrix from the cache
  probes     — registry of interchangeable classifiers
  evaluation — cross-validated scoring with accuracy-tuned thresholds
  experiments— registry of named approaches to sweep
  predict    — fit the selected approach and emit predictions.csv

CLI entry point: run.py at the repo root.
"""
