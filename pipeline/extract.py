"""
pipeline.extract — the slow stage, run ONCE per (model, split).

For every sample we run a single LLM forward pass and cache, for all 25 hidden
layers, several pooled 896-d vectors plus a handful of geometric scalars.  The
token-level hidden states are discarded immediately (too large to store), but
everything the fast stage needs is kept.

Output cache (``.npz``) arrays:
  pool/<name>   : (N, n_layers, hidden)  float16   — one per config.POOLINGS
  geo           : (N, n_geo)             float32   — geometric scalars
  geo_names     : (n_geo,)               str
  labels        : (N,)                   int8      (-1 for the unlabelled test set)
  context_id    : (N,)                   int32     (group key for CV)
  n_resp_tokens : (N,)                   int32
  truncated     : (N,)                   int8      (1 if hit MAX_LENGTH)
"""

from __future__ import annotations

import os

import numpy as np
import torch
from tqdm import tqdm

from . import config, data


def _load_backbone(model_name: str):
    """Load any HF causal LM with hidden states enabled.

    Generalizes the default Qwen loader so a dataset can be probed with the
    model that actually generated its responses (e.g. Llama-2-7B for RAGTruth).
    """
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(
        model_name, output_hidden_states=True, torch_dtype=torch.bfloat16)
    model.eval()
    return model, tok


def _response_start(tokenizer, prompt: str, max_length: int) -> int:
    """Token index where the response begins (length of the tokenised prompt)."""
    ids = tokenizer(prompt, truncation=True, max_length=max_length)["input_ids"]
    return len(ids)


def _pool_sample(h: torch.Tensor, resp_from: int) -> dict[str, torch.Tensor]:
    """Pool one sample's real-token hidden states.

    Args:
        h:         (n_layers, n_real, hidden) — real tokens only, float32.
        resp_from: first response-token index within the real tokens.
    Returns dict of pooling-name -> (n_layers, hidden).
    """
    resp = h[:, resp_from:, :] if resp_from < h.size(1) else h[:, -1:, :]
    return {
        "mean_all":  h.mean(dim=1),
        "mean_resp": resp.mean(dim=1),
        "last":      h[:, -1, :],
        "max_resp":  resp.amax(dim=1),
        "std_resp":  resp.std(dim=1) if resp.size(1) > 1 else torch.zeros_like(h[:, -1, :]),
    }


def _geometric(h: torch.Tensor, resp_from: int) -> tuple[list[float], list[str]]:
    """Cheap geometry of the response-token cloud per config.GEO_LAYERS.

    Features per layer: mean response-token L2 norm, an EigenScore-style log-det
    of the response covariance (INSIDE, ICLR'24), and the cosine drift between
    the mean response vector of this layer and the previous geo-layer.
    """
    vals, names = [], []
    resp = h[:, resp_from:, :] if resp_from < h.size(1) else h[:, -1:, :]
    prev_mean = None
    for L in config.GEO_LAYERS:
        layer = resp[L]                                   # (n_resp, hidden)
        norm = layer.norm(dim=-1).mean().item()
        centered = layer - layer.mean(dim=0, keepdim=True)
        n = max(layer.size(0), 1)
        # EigenScore over the response-token cloud.  The (hidden x hidden)
        # covariance is huge and, for short responses (1–2 tokens, common in
        # HaluEval), rank-deficient → eigvalsh diverges.  The (n_resp x n_resp)
        # Gram matrix shares the same nonzero eigenvalues but is tiny, well
        # conditioned, and fast.  A small ridge + CPU fallback make it robust.
        gram = centered @ centered.T / n                  # (n_resp, n_resp)
        gram = gram + 1e-4 * torch.eye(gram.size(0), device=gram.device, dtype=gram.dtype)
        try:
            eig = torch.linalg.eigvalsh(gram)
        except Exception:
            eig = torch.linalg.eigvalsh(gram.double().cpu()).float()
        eigenscore = torch.log(eig.clamp_min(1e-6)).mean().item()
        cur_mean = layer.mean(dim=0)
        drift = (
            torch.nn.functional.cosine_similarity(cur_mean, prev_mean, dim=0).item()
            if prev_mean is not None else 1.0
        )
        prev_mean = cur_mean
        vals += [norm, eigenscore, drift]
        names += [f"geo_norm_L{L}", f"geo_eigen_L{L}", f"geo_drift_L{L}"]
    return vals, names


@torch.no_grad()
def extract(model_name: str, split: str, dataset: str = config.DEFAULT_DATASET,
            device: str | None = None, overwrite: bool = False) -> str:
    """Run extraction for one (dataset, model, split) and write the cache file."""
    out = config.cache_path(model_name, split, dataset)
    if os.path.exists(out) and not overwrite:
        print(f"[extract] cache exists, skipping: {out}")
        return out
    os.makedirs(config.CACHE_DIR, exist_ok=True)

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    max_length = config.dataset_maxlen(dataset)
    batch_size = config.dataset_batch(dataset)
    df = data.load(config.dataset_path(dataset, split))
    texts = df["text"].tolist()
    prompts = df["prompt"].astype(str).tolist()

    print(f"[extract] dataset={dataset} split={split} model={model_name}  "
          f"N={len(texts)} max_len={max_length} batch={batch_size}")
    model, tokenizer = _load_backbone(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model.to(device)

    pools: dict[str, list] = {p: [] for p in config.POOLINGS}
    geo, geo_names = [], None
    n_resp, trunc = [], []

    for s in tqdm(range(0, len(texts), batch_size),
                  desc=f"extract {model_name} [{split}]", unit="batch"):
        batch = texts[s:s + batch_size]
        enc = tokenizer(batch, return_tensors="pt", padding=True,
                        truncation=True, max_length=max_length)
        ids = enc["input_ids"].to(device)
        am = enc["attention_mask"].to(device)
        out_m = model(input_ids=ids, attention_mask=am)
        hs = out_m.hidden_states  # tuple of (B, T, H) in the model dtype

        for i in range(ids.size(0)):
            real = am[i].bool()
            n_real = int(real.sum())
            # Materialize only this sample's layers in float32 (memory-safe for
            # large backbones): (L, n_real, H).
            h = torch.stack([layer[i][real] for layer in hs], dim=0).float()
            rfrom = min(_response_start(tokenizer, prompts[s + i], max_length), n_real - 1)
            rfrom = max(rfrom, 0)
            pooled = _pool_sample(h, rfrom)
            for p in config.POOLINGS:
                pools[p].append(pooled[p].half().cpu().numpy())
            gv, gn = _geometric(h, rfrom)
            geo.append(gv)
            geo_names = gn
            n_resp.append(n_real - rfrom)
            trunc.append(int(n_real >= max_length))

    labels = (df["label"].fillna(-1).astype(float).astype(int).values
              if "label" in df else np.full(len(df), -1))

    np.savez_compressed(
        out,
        **{f"pool/{p}": np.stack(pools[p]).astype(np.float16) for p in config.POOLINGS},
        geo=np.asarray(geo, dtype=np.float32),
        geo_names=np.asarray(geo_names),
        labels=labels.astype(np.int8),
        context_id=df["context_id"].values.astype(np.int32),
        n_resp_tokens=np.asarray(n_resp, dtype=np.int32),
        truncated=np.asarray(trunc, dtype=np.int8),
    )
    print(f"[extract] wrote {out}  (N={len(texts)}, truncated={int(np.sum(trunc))})")
    return out


def extract_all(dataset: str = config.DEFAULT_DATASET, overwrite: bool = False) -> None:
    """Extract every split of *dataset* using the model that generated it."""
    model = config.dataset_model(dataset)
    splits = [s for s in config.DATASETS[dataset] if s in ("train", "test")]
    for split in splits:
        extract(model, split, dataset, overwrite=overwrite)


# --------------------------------------------------------------------------- #
# Option (b): per-token response hidden states for the token-axis attention probe.
# Separate cache file, opt-in (`run.py extract-tokens`), so the main pooled cache
# and every existing experiment are untouched.
# --------------------------------------------------------------------------- #
@torch.no_grad()
def extract_tokens(model_name: str, split: str, dataset: str = config.DEFAULT_DATASET,
                   device: str | None = None, overwrite: bool = False,
                   n_layers_band: int = config.N_TOKEN_LAYERS,
                   token_max: int = config.TOKEN_MAX) -> str:
    """Cache padded per-token response hidden states for a mid-stack band.

    Writes (gitignored, large):
      tokens      : (N, n_band, token_max, H)  float16  — response tokens, padded
      tok_len     : (N,)                        int32    — valid response tokens kept
      token_layers: (n_band,)                   int32    — which layers were cached
      labels, context_id, truncated            (mirror the pooled cache)

    Responses longer than ``token_max`` keep the FIRST ``token_max`` answer tokens.
    """
    out = config.token_cache_path(model_name, split, dataset)
    if os.path.exists(out) and not overwrite:
        print(f"[extract-tokens] cache exists, skipping: {out}")
        return out
    os.makedirs(config.CACHE_DIR, exist_ok=True)

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    max_length = config.dataset_maxlen(dataset)
    batch_size = config.dataset_batch(dataset)
    df = data.load(config.dataset_path(dataset, split))
    texts = df["text"].tolist()
    prompts = df["prompt"].astype(str).tolist()

    model, tokenizer = _load_backbone(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model.to(device)
    n_hs = model.config.num_hidden_layers + 1
    band = config.mid_band_layers(n_hs, n_layers_band)
    H = model.config.hidden_size
    print(f"[extract-tokens] dataset={dataset} split={split} model={model_name}  "
          f"N={len(texts)} band={band} token_max={token_max} H={H}  "
          f"(~{len(texts)*len(band)*token_max*H*2/1e9:.2f} GB)")

    tokens = np.zeros((len(texts), len(band), token_max, H), dtype=np.float16)
    tok_len, trunc = [], []
    row = 0
    for s in tqdm(range(0, len(texts), batch_size),
                  desc=f"extract-tokens {model_name} [{split}]", unit="batch"):
        batch = texts[s:s + batch_size]
        enc = tokenizer(batch, return_tensors="pt", padding=True,
                        truncation=True, max_length=max_length)
        ids = enc["input_ids"].to(device)
        am = enc["attention_mask"].to(device)
        hs = model(input_ids=ids, attention_mask=am).hidden_states

        for i in range(ids.size(0)):
            real = am[i].bool()
            n_real = int(real.sum())
            rfrom = min(_response_start(tokenizer, prompts[s + i], max_length), n_real - 1)
            rfrom = max(rfrom, 0)
            # (n_band, n_resp, H) float32 for this sample, response tokens only.
            h = torch.stack([hs[L][i][real][rfrom:] for L in band], dim=0).float()
            m = min(h.size(1), token_max)
            if m > 0:
                tokens[row, :, :m, :] = h[:, :m, :].half().cpu().numpy()
            tok_len.append(m)
            trunc.append(int(n_real >= max_length))
            row += 1

    labels = (df["label"].fillna(-1).astype(float).astype(int).values
              if "label" in df else np.full(len(df), -1))
    np.savez_compressed(
        out,
        tokens=tokens,
        tok_len=np.asarray(tok_len, dtype=np.int32),
        token_layers=np.asarray(band, dtype=np.int32),
        labels=labels.astype(np.int8),
        context_id=df["context_id"].values.astype(np.int32),
        truncated=np.asarray(trunc, dtype=np.int8),
    )
    print(f"[extract-tokens] wrote {out}  (N={len(texts)}, "
          f"median resp tokens kept={int(np.median(tok_len))})")
    return out


def extract_tokens_all(dataset: str = config.DEFAULT_DATASET, overwrite: bool = False,
                       **kw) -> None:
    model = config.dataset_model(dataset)
    splits = [s for s in config.DATASETS[dataset] if s in ("train", "test")]
    for split in splits:
        extract_tokens(model, split, dataset, overwrite=overwrite, **kw)
