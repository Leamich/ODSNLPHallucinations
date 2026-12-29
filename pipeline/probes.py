"""
pipeline.probes — a registry of interchangeable classifiers ("several models").

Every probe exposes the sklearn-style trio ``fit / predict_proba / predict`` so
the evaluation loop is probe-agnostic.  Standardization and optional PCA are
folded into each probe (fit on the training fold only — no leakage).

Available names:
  logreg       — L2 logistic regression (strong, low-variance on small data)
  mlp          — sklearn MLP with early stopping
  mahalanobis  — distance to the truthful class (unsupervised-flavoured score)
  eigenscore   — single cached geometric scalar as the score (sanity baseline)
  ensemble     — soft-vote average of several sub-probes
  seqlayer     — small torch attention/GRU over the LAYER axis (a "sequence
                 model" that learns how to combine depths instead of flattening)
"""

from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .config import FeatureConfig, ProbeConfig


def _pre(cfg: FeatureConfig) -> list:
    steps = []
    if cfg.standardize:
        steps.append(("scaler", StandardScaler()))
    if cfg.pca:
        steps.append(("pca", PCA(n_components=cfg.pca, random_state=0)))
    return steps


class _MahalanobisProbe(ClassifierMixin, BaseEstimator):
    """Score = Mahalanobis distance to the truthful (label 0) class mean."""

    def fit(self, X, y):
        self.classes_ = np.unique(y)
        Xt = X[y == 0]
        self.mu_ = Xt.mean(0)
        cov = np.cov(Xt.T) + 1e-3 * np.eye(X.shape[1])
        self.inv_ = np.linalg.pinv(cov)
        return self

    def _dist(self, X):
        d = X - self.mu_
        return np.einsum("ij,jk,ik->i", d, self.inv_, d)

    def predict_proba(self, X):
        s = self._dist(X)
        s = (s - s.min()) / (np.ptp(s) + 1e-9)
        return np.stack([1 - s, s], axis=1)

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


class _EigenScoreProbe(ClassifierMixin, BaseEstimator):
    """Use one cached geometric column directly as the hallucination score.

    Expects the feature matrix to contain that single column (FeatureConfig with
    only the chosen geo feature).  A sign is learned so higher => hallucinated.
    """

    def fit(self, X, y):
        self.classes_ = np.unique(y)
        s = X[:, 0]
        self.sign_ = 1.0 if np.corrcoef(s, y)[0, 1] >= 0 else -1.0
        z = self.sign_ * s
        self.lo_, self.hi_ = z.min(), z.max()
        return self

    def predict_proba(self, X):
        z = self.sign_ * X[:, 0]
        z = (z - self.lo_) / (self.hi_ - self.lo_ + 1e-9)
        z = np.clip(z, 0, 1)
        return np.stack([1 - z, z], axis=1)

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


class _Ensemble:
    """Soft-vote average of sub-probes (each a built probe object)."""

    def __init__(self, members):
        self.members = members

    def fit(self, X, y):
        for m in self.members:
            m.fit(X, y)
        return self

    def predict_proba(self, X):
        return np.mean([m.predict_proba(X) for m in self.members], axis=0)

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


class _LayerSeqProbe(ClassifierMixin, BaseEstimator):
    """A small sequence model over the LAYER axis of the pooled hidden states.

    Motivation: every other probe *flattens* the (layers × hidden) block and hands
    it to a linear model, throwing away the fact that layers form an ordered stack.
    The headline finding of this project is that the truthfulness signal has a
    characteristic *shape* across depth (rises, peaks mid-stack, falls).  This probe
    keeps the depth axis as a sequence and learns to combine it — either with a
    learned attention pooling over layers (``arch='attn'``, default; ~few-k params,
    "more expressive without being higher capacity") or a tiny GRU (``arch='gru'``).

    Contract: it receives the *flattened* matrix produced by ``build_matrix`` and
    reshapes it back to ``(N, k_layers, P_poolings * H)`` using the FeatureConfig.
    It therefore requires a HIDDEN-ONLY FeatureConfig (explicit ``layers`` tuple,
    one or more ``poolings``, and NO geometric/surface columns) so the reshape is
    unambiguous — fusion with the cheap features is a separate, later experiment.

    Heavy regularization is deliberate: with n≈700 the prior result is that MLPs
    overfit, so we lean on dropout + weight decay + early stopping on an internal
    stratified validation split, and keep the width small.
    """

    def __init__(self, n_layers: int, n_pool: int, arch: str = "attn",
                 d: int = 48, dropout: float = 0.4, weight_decay: float = 1e-2,
                 lr: float = 2e-3, max_epochs: int = 300, patience: int = 30,
                 val_frac: float = 0.15, seed: int = 0):
        self.n_layers = n_layers
        self.n_pool = n_pool
        self.arch = arch
        self.d = d
        self.dropout = dropout
        self.weight_decay = weight_decay
        self.lr = lr
        self.max_epochs = max_epochs
        self.patience = patience
        self.val_frac = val_frac
        self.seed = seed

    # torch<->numpy bridge: this repo runs numpy 2.x against a torch built for
    # numpy 1.x, so torch.from_numpy raises "Numpy is not available".  Go through
    # raw bytes instead (frombuffer doesn't touch the numpy C-API).
    @staticmethod
    def _t(a):
        import torch
        a = np.ascontiguousarray(a, dtype=np.float32)
        return torch.frombuffer(bytearray(a.tobytes()), dtype=torch.float32).reshape(a.shape)

    # -- reshape (N, P*k*H) -> (N, k, P*H) --------------------------------- #
    def _to_seq(self, X):
        N, ncol = X.shape
        k, P = self.n_layers, self.n_pool
        if ncol % (k * P):
            raise ValueError(
                f"seqlayer: {ncol} cols not divisible by n_layers*n_pool={k*P}; "
                "use a hidden-only FeatureConfig (no geometric/surface).")
        H = ncol // (k * P)
        # build_matrix order is [pool0: L0..Lk each H][pool1: ...] -> (N,P,k,H)
        x = X.reshape(N, P, k, H).transpose(0, 2, 1, 3).reshape(N, k, P * H)
        return x

    def _build_net(self, f_in):
        import torch
        from torch import nn

        arch, d, drop, k = self.arch, self.d, self.dropout, self.n_layers

        class Net(nn.Module):
            def __init__(self):
                super().__init__()
                self.norm = nn.LayerNorm(f_in)
                self.proj = nn.Linear(f_in, d)
                self.act = nn.GELU()
                self.drop = nn.Dropout(drop)
                self.pos = nn.Parameter(torch.zeros(k, d))  # depth matters
                if arch == "attn":
                    self.q = nn.Parameter(torch.randn(d) * 0.02)
                elif arch == "gru":
                    self.gru = nn.GRU(d, d, batch_first=True)
                else:
                    raise ValueError(f"seqlayer arch: {arch}")
                self.head = nn.Linear(d, 1)

            def forward(self, x):                       # x: (B, k, f_in)
                h = self.drop(self.act(self.proj(self.norm(x)))) + self.pos
                if arch == "attn":
                    score = (h @ self.q) / (d ** 0.5)   # (B, k)
                    w = torch.softmax(score, dim=1)
                    ctx = (w.unsqueeze(-1) * h).sum(1)  # (B, d)
                else:
                    _, hn = self.gru(h)
                    ctx = hn[-1]
                return self.head(self.drop(ctx)).squeeze(-1)

        return Net()

    def fit(self, X, y):
        import torch
        from torch import nn
        from sklearn.model_selection import train_test_split

        torch.manual_seed(self.seed)
        np.random.seed(self.seed)
        self.classes_ = np.unique(y)

        Xs = self._to_seq(np.asarray(X, dtype=np.float32))
        y = np.asarray(y, dtype=np.float32)
        # per-feature standardization (fit on this training fold only)
        flat = Xs.reshape(-1, Xs.shape[-1])
        self.mu_ = flat.mean(0)
        self.sd_ = flat.std(0) + 1e-6
        Xs = (Xs - self.mu_) / self.sd_

        # internal stratified val split for early stopping
        idx = np.arange(len(y))
        tr, va = train_test_split(idx, test_size=self.val_frac, stratify=y,
                                  random_state=self.seed)
        Xtr = self._t(Xs[tr]); ytr = self._t(y[tr])
        Xva = self._t(Xs[va]); yva = self._t(y[va])

        # class-imbalance weight (pos = hallucinated)
        pos = float(y[tr].sum()); neg = float(len(tr) - pos)
        pos_weight = torch.tensor([neg / max(pos, 1.0)])
        loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

        self.net_ = self._build_net(Xs.shape[-1])
        opt = torch.optim.Adam(self.net_.parameters(), lr=self.lr,
                               weight_decay=self.weight_decay)

        best_state, best_val, wait = None, float("inf"), 0
        for _ in range(self.max_epochs):
            self.net_.train()
            opt.zero_grad()
            loss = loss_fn(self.net_(Xtr), ytr)
            loss.backward()
            opt.step()
            self.net_.eval()
            with torch.no_grad():
                vloss = float(loss_fn(self.net_(Xva), yva))
            if vloss < best_val - 1e-4:
                best_val, wait = vloss, 0
                best_state = {k: v.detach().clone() for k, v in self.net_.state_dict().items()}
            else:
                wait += 1
                if wait >= self.patience:
                    break
        if best_state is not None:
            self.net_.load_state_dict(best_state)
        return self

    def predict_proba(self, X):
        import torch
        Xs = self._to_seq(np.asarray(X, dtype=np.float32))
        Xs = (Xs - self.mu_) / self.sd_
        self.net_.eval()
        with torch.no_grad():
            p = np.asarray(torch.sigmoid(self.net_(self._t(Xs))).tolist(), dtype=np.float64)
        return np.stack([1 - p, p], axis=1)

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


def build_probe(probe_cfg: ProbeConfig, feat_cfg: FeatureConfig):
    """Instantiate a probe from its config (used by the evaluation loop)."""
    name = probe_cfg.name
    kw = dict(probe_cfg.kwargs)

    if name == "logreg":
        clf = LogisticRegression(
            C=kw.get("C", 1.0), max_iter=kw.get("max_iter", 2000),
            class_weight=kw.get("class_weight", "balanced"),
        )
        return Pipeline(_pre(feat_cfg) + [("clf", clf)])

    if name == "mlp":
        clf = MLPClassifier(
            hidden_layer_sizes=kw.get("hidden", (128,)),
            alpha=kw.get("alpha", 1e-3), early_stopping=True,
            max_iter=kw.get("max_iter", 300), random_state=0,
        )
        return Pipeline(_pre(feat_cfg) + [("clf", clf)])

    if name == "mahalanobis":
        return Pipeline(_pre(feat_cfg) + [("clf", _MahalanobisProbe())])

    if name == "eigenscore":
        return _EigenScoreProbe()

    if name == "seqlayer":
        if not isinstance(feat_cfg.layers, tuple):
            raise ValueError("seqlayer needs an explicit `layers` tuple (got "
                             f"{feat_cfg.layers!r}) so the depth axis length is known.")
        if feat_cfg.use_geometric or feat_cfg.use_surface or feat_cfg.pca:
            raise ValueError("seqlayer expects a hidden-only FeatureConfig "
                             "(no geometric/surface/pca) for an unambiguous reshape.")
        return _LayerSeqProbe(n_layers=len(feat_cfg.layers),
                              n_pool=len(feat_cfg.poolings), **kw)

    if name == "ensemble":
        members = [build_probe(ProbeConfig(**m), feat_cfg) for m in kw["members"]]
        return _Ensemble(members)

    raise ValueError(f"unknown probe: {name}")
