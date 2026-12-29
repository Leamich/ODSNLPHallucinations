"""
pipeline.token_probe — option (b): a token-axis attention probe.

Every other probe in this project reduces the response tokens with a FIXED
pooling (max/std/mean) before the classifier ever sees them.  The layer-axis
sequence probe (probes.seqlayer) showed that modelling the *depth* dynamics does
not beat that fixed pooling (ties at AUROC ~0.77).  This module attacks the other
axis — it keeps the response tokens and *learns* the pooling with attention,
which is the direction flagged as having real headroom (Lookback-Lens / ITI).

It cannot use the pooled cache (those tokens are gone) nor the build_matrix →
(N, F) contract (the token tensor is far too wide to flatten), so it is fully
self-contained: it reads the separate token cache written by
``extract.extract_tokens`` and runs its own OOF cross-validation, reusing the
project's split logic and metrics so the numbers are comparable to ``run.py sweep``.

Run (after `python run.py extract-tokens --dataset smiles` on a GPU box):
    python run.py token-probe --dataset smiles
Verify the code path with no GPU / no cache:
    python -m pipeline.token_probe --selftest
"""

from __future__ import annotations

import numpy as np

from . import config


# numpy-2 / torch-1.x ABI bridge (see probes._LayerSeqProbe._t).
def _t(a):
    import torch
    a = np.ascontiguousarray(a, dtype=np.float32)
    return torch.frombuffer(bytearray(a.tobytes()), dtype=torch.float32).reshape(a.shape)


class TokenCache:
    """Memory-mapped view over a token cache (the array can be multi-GB)."""

    def __init__(self, model_name: str, split: str, dataset: str = config.DEFAULT_DATASET):
        self._z = np.load(config.token_cache_path(model_name, split, dataset),
                          allow_pickle=True, mmap_mode="r")
        self.tokens = self._z["tokens"]            # (N, Lb, T, H) float16, mmap
        self.tok_len = np.asarray(self._z["tok_len"])
        self.token_layers = np.asarray(self._z["token_layers"])
        self.labels = np.asarray(self._z["labels"]).astype(int)
        self.context_id = np.asarray(self._z["context_id"]).astype(int)

    @property
    def shape(self):
        return self.tokens.shape


def _build_net(H, Lb, d, dropout):
    import torch
    from torch import nn

    class TokenAttnNet(nn.Module):
        """Attention pooling over tokens, then over the layer band."""

        def __init__(self):
            super().__init__()
            self.norm = nn.LayerNorm(H)
            self.proj = nn.Linear(H, d)
            self.act = nn.GELU()
            self.drop = nn.Dropout(dropout)
            self.q_tok = nn.Parameter(torch.randn(d) * 0.02)
            self.q_lay = nn.Parameter(torch.randn(d) * 0.02)
            self.head = nn.Linear(d, 1)

        def forward(self, x, mask):                 # x:(B,Lb,T,H) mask:(B,T) bool
            h = self.drop(self.act(self.proj(self.norm(x))))   # (B,Lb,T,d)
            m = mask[:, None, :]                               # (B,1,T)
            # attention over tokens (masked), per layer
            st = (h @ self.q_tok) / (d ** 0.5)                 # (B,Lb,T)
            st = st.masked_fill(~m, float("-inf"))
            wt = torch.softmax(st, dim=-1)
            ctx_l = (wt.unsqueeze(-1) * h).sum(2)              # (B,Lb,d)
            # attention over the layer band
            sl = (ctx_l @ self.q_lay) / (d ** 0.5)            # (B,Lb)
            wl = torch.softmax(sl, dim=1)
            ctx = (wl.unsqueeze(-1) * ctx_l).sum(1)           # (B,d)
            return self.head(self.drop(ctx)).squeeze(-1)

    return TokenAttnNet()


def _masks(lengths, T):
    ar = np.arange(T)[None, :]
    return ar < np.asarray(lengths)[:, None]      # (B,T) bool


def _fit_predict(tokens, lengths, y, tr, te, *, d=48, dropout=0.4, weight_decay=1e-2,
                 lr=2e-3, max_epochs=200, patience=20, batch=64, val_frac=0.15, seed=0):
    """Train the token-attention net on ``tr`` indices, score ``te`` indices."""
    import torch
    from torch import nn
    from sklearn.model_selection import train_test_split

    torch.manual_seed(seed); np.random.seed(seed)
    N, Lb, T, H = tokens.shape

    itr, iva = train_test_split(tr, test_size=val_frac, stratify=y[tr], random_state=seed)
    net = _build_net(H, Lb, d, dropout)
    pos = float(y[itr].sum()); neg = float(len(itr) - pos)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([neg / max(pos, 1.0)]))
    opt = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=weight_decay)

    def batch_tensor(idx):
        xb = np.asarray(tokens[idx])              # pulls this slice off mmap
        mb = _masks(lengths[idx], T)
        return _t(xb), _t(mb.astype(np.float32)).bool(), _t(y[idx])

    def eval_loss(idx):
        net.eval(); tot = 0.0
        with torch.no_grad():
            for s in range(0, len(idx), batch):
                xb, mb, yb = batch_tensor(idx[s:s + batch])
                tot += float(loss_fn(net(xb, mb), yb)) * len(idx[s:s + batch])
        return tot / len(idx)

    best_state, best_val, wait = None, float("inf"), 0
    rng = np.random.RandomState(seed)
    for _ in range(max_epochs):
        net.train(); perm = rng.permutation(itr)
        for s in range(0, len(perm), batch):
            xb, mb, yb = batch_tensor(perm[s:s + batch])
            opt.zero_grad(); loss_fn(net(xb, mb), yb).backward(); opt.step()
        v = eval_loss(iva)
        if v < best_val - 1e-4:
            best_val, wait = v, 0
            best_state = {k: vv.detach().clone() for k, vv in net.state_dict().items()}
        else:
            wait += 1
            if wait >= patience:
                break
    if best_state is not None:
        net.load_state_dict(best_state)

    net.eval(); out = np.zeros(len(te))
    with torch.no_grad():
        for s in range(0, len(te), batch):
            xb, mb, _ = batch_tensor(te[s:s + batch])
            out[s:s + len(te[s:s + batch])] = torch.sigmoid(net(xb, mb)).tolist()
    return out


def run_cv(dataset: str = config.DEFAULT_DATASET, n_splits: int = 5, seed: int = 42,
           **net_kw) -> dict:
    """OOF cross-validation of the token-attention probe; comparable to run.py sweep."""
    from sklearn.metrics import roc_auc_score, accuracy_score
    from .config import CVConfig
    from .evaluation import make_splits, tune_threshold
    from . import metrics as M

    model = config.dataset_model(dataset)
    cache = TokenCache(model, "train", dataset)
    tokens, lengths, y = cache.tokens, cache.tok_len, cache.labels
    print(f"[token-probe] {dataset}: tokens {tokens.shape}  layers={cache.token_layers.tolist()}")

    splits = make_splits(y, cache.context_id, CVConfig("stratified", n_splits, random_state=seed))
    oof = np.zeros(len(y))
    for k, (tr, te) in enumerate(splits):
        oof[te] = _fit_predict(tokens, lengths, y, tr, te, seed=seed, **net_kw)
        print(f"  fold {k}: AUROC {roc_auc_score(y[te], oof[te]):.4f}")

    thr = tune_threshold(oof, y, "accuracy")
    res = {
        "name": "token_attn", "dataset": dataset,
        "oof_auc": float(roc_auc_score(y, oof)),
        "oof_acc": float(accuracy_score(y, (oof >= thr).astype(int))),
        "oof_auprc": M.auprc(y, oof), "oof_mcc": M.mcc_at(y, oof, thr),
    }
    print(f"[token-probe] OOF AUROC {res['oof_auc']:.4f}  acc {res['oof_acc']:.4f}  "
          f"AUPRC {res['oof_auprc']*100:.1f}  MCC {res['oof_mcc']:.3f}")
    return res


def _selftest():
    """Fabricate a tiny token cache with a planted signal and run CV (no GPU)."""
    rng = np.random.RandomState(0)
    N, Lb, T, H = 240, 2, 12, 16
    y = (rng.rand(N) < 0.5).astype(int)
    tokens = rng.randn(N, Lb, T, H).astype(np.float16)
    lengths = rng.randint(4, T + 1, size=N)
    # plant a class signal in the first few real tokens of layer 0
    for i in range(N):
        tokens[i, 0, :3, 0] += (2.0 if y[i] else -2.0)
    from sklearn.metrics import roc_auc_score
    from .config import CVConfig
    from .evaluation import make_splits
    splits = make_splits(y, np.arange(N), CVConfig("stratified", 4, random_state=0))
    oof = np.zeros(N)
    for tr, te in splits:
        oof[te] = _fit_predict(tokens, lengths, y, tr, te, d=16, max_epochs=60,
                               patience=12, batch=32, seed=0)
    auc = roc_auc_score(y, oof)
    print(f"[selftest] planted-signal OOF AUROC = {auc:.3f}  "
          f"({'PASS' if auc > 0.8 else 'FAIL'})")
    return auc


if __name__ == "__main__":
    import sys
    if "--selftest" in sys.argv:
        _selftest()
    else:
        ds = sys.argv[1] if len(sys.argv) > 1 else config.DEFAULT_DATASET
        run_cv(ds)
