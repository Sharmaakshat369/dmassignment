"""EASTKB (Xia & Mao, Knowledge-Based Systems 331, 2025): a course re-implementation.

Choices made where the paper is unclear are marked "CHOICE" and listed in README.md.
Section numbers refer to the paper.
"""
import copy
import math
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class Config:
    n_vars: int
    window: int = 16
    stride: int = 4
    d_model: int = 64          # knowledge dimension C = 2 * d_model
    heads: int = 4             # must divide both d_model and window
    layers: int = 1
    slots: int = 300
    min_seg: int = 10          # epsilon
    n_dims: int = 5            # variables that get the disturbance
    phi: float = 1.0
    noise_std: float = 0.1     # CHOICE: not given in the paper
    tau: float = 0.5           # CHOICE: not given in the paper
    lambdas: tuple = (0.5, 1.0, 0.5, 1.0)  # sparsity, contrast, diversity, class
    lr: float = 1e-4
    batch: int = 32
    epochs: int = 100
    patience: int = 5          # CHOICE


# ---------- Data (3.1) ----------
def sliding_windows(x, window, stride):
    """x: (T, N) -> windows (W, window, N) and their start indices. Covers the tail."""
    if len(x) < window:
        raise ValueError("series is shorter than the window")
    starts = list(range(0, len(x) - window + 1, stride))
    if starts[-1] != len(x) - window:
        starts.append(len(x) - window)
    return np.stack([x[s:s + window] for s in starts]).astype(np.float32), np.array(starts)


# ---------- Enhanced anomaly simulation (3.2) ----------
def simulate_anomalies(x, cfg, generator=None):
    """x: (B, L, N). Returns pseudo-anomalies and a (B, L) mask of replaced steps."""
    B, L, N = x.shape
    out = x.clone()
    mask = torch.zeros(B, L, dtype=torch.bool)

    def randint(low, high):  # inclusive
        return int(torch.randint(low, high + 1, (1,), generator=generator))

    for i in range(B):
        j = (i + randint(1, B - 1)) % B if B > 1 else i
        length = randint(min(cfg.min_seg + 1, L - 1), L - 1)
        src, dst = randint(0, L - length), randint(0, L - length)
        segment = x[j, src:src + length].clone()
        k = min(cfg.n_dims, N)
        dims = torch.randperm(N, generator=generator)[:k]
        # CHOICE: time index scaled to (0, 1] so the quadratic term stays bounded
        a = torch.arange(1, length + 1, dtype=x.dtype)[:, None] / length
        p = torch.rand(1, k, generator=generator) * 2 - 1
        q = torch.rand(1, k, generator=generator) * 2 - 1
        noise = torch.randn(length, k, generator=generator) * cfg.noise_std
        segment[:, dims] += cfg.phi * (p * a + q * a ** 2) + noise
        out[i, dst:dst + length] = segment
        mask[i, dst:dst + length] = True
    return out, mask


# ---------- Spatio-temporal features (3.3) ----------
def positional_encoding(length, dim, device):
    pos = torch.arange(length, device=device, dtype=torch.float32)[:, None]
    div = torch.exp(torch.arange(0, dim, 2, device=device) * (-math.log(10000.0) / dim))
    pe = torch.zeros(length, dim, device=device)
    pe[:, 0::2] = torch.sin(pos * div)
    pe[:, 1::2] = torch.cos(pos * div[:dim // 2])
    return pe


def add_pe(x):
    return x + positional_encoding(x.shape[1], x.shape[2], x.device)


def transformer(dim, heads, layers):
    layer = nn.TransformerEncoderLayer(dim, heads, dim * 4, dropout=0.1, batch_first=True)
    return nn.TransformerEncoder(layer, layers)


class STFE(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        n, d, w, h, k = cfg.n_vars, cfg.d_model, cfg.window, cfg.heads, cfg.layers
        self.embed_ts = nn.Linear(n, d)
        self.time_ts = transformer(d, h, k)
        self.space_ts = transformer(w, h, k)
        self.space_st = transformer(w, h, k)
        self.embed_st = nn.Linear(n, d)
        self.time_st = transformer(d, h, k)
        self.fuse = nn.Linear(2 * d, 2 * d)

    def forward(self, x):                                   # (B, L, N)
        a = self.time_ts(add_pe(self.embed_ts(x)))          # (B, L, D)
        a = self.space_ts(add_pe(a.transpose(1, 2))).transpose(1, 2)
        b = self.space_st(add_pe(x.transpose(1, 2)))        # (B, N, L)
        b = self.time_st(add_pe(self.embed_st(b.transpose(1, 2))))
        return self.fuse(torch.cat([a, b], dim=-1))         # (B, L, 2D)


# ---------- Knowledge bases (3.4) ----------
class AdditiveSimilarity(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.wq = nn.Linear(dim, dim, bias=False)
        self.wk = nn.Linear(dim, dim, bias=False)
        self.v = nn.Linear(dim, 1, bias=False)

    def forward(self, q, k):
        """q: (..., C), k: (S, C) -> (..., S)."""
        # CHOICE: tanh added to Eq. 18. Without it q cancels in the Eq. 17 softmax.
        return self.v(torch.tanh(self.wq(q).unsqueeze(-2) + self.wk(k))).squeeze(-1)


class EASTKB(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        c = 2 * cfg.d_model
        self.stfe = STFE(cfg)
        self.sim = AdditiveSimilarity(c)
        self.normal = nn.Parameter(torch.randn(cfg.slots, c) * 0.1)
        self.abnormal = nn.Parameter(torch.randn(cfg.slots, c) * 0.1)
        self.general = nn.Parameter(torch.randn(cfg.slots, c) * 0.1)
        self.gate = nn.Linear(2 * c, 2)
        self.head = nn.Linear(c, 1)

    def read(self, z, memory):
        theta = torch.softmax(self.sim(z, memory), dim=-1)          # Eq. 17
        entropy = -(theta * torch.log(theta + 1e-12)).sum(-1).mean()  # Eq. 19
        return theta @ memory, entropy                              # Eq. 16

    def branch(self, x, memory):
        z = self.stfe(x)
        specific, h1 = self.read(z, memory)
        shared, h2 = self.read(z, self.general)
        w = torch.softmax(self.gate(torch.cat([specific, shared], -1)), -1)
        fused = w[..., :1] * specific + w[..., 1:] * shared         # Eq. 25
        return self.head(fused.mean(dim=1)).squeeze(-1), h1 + h2

    def contrast_loss(self):                                        # Eq. 20
        s = len(self.normal)
        slots = torch.cat([self.normal, self.abnormal])
        logits = self.sim(slots, slots) / self.cfg.tau
        logits = logits.masked_fill(torch.eye(2 * s, dtype=torch.bool, device=slots.device), -1e9)
        # CHOICE: the positive is the next slot in the same base
        idx = torch.arange(s, device=slots.device)
        positive = torch.cat([(idx + 1) % s, (idx + 1) % s + s])
        return F.cross_entropy(logits, positive)

    def diversity_loss(self):                                       # Eq. 21-22
        total = 0.0
        for m in (self.normal, self.abnormal, self.general):
            # CHOICE: tanh bounds the scores; raw variance grows without limit
            scores = torch.tanh(self.sim(m, m))
            off = scores[~torch.eye(len(m), dtype=torch.bool, device=m.device)]
            off = off.view(len(m), len(m) - 1)
            total = total - off.var(dim=1, unbiased=False).mean()
        return total / 3

    def loss(self, x_normal, x_abnormal):                           # Eq. 26-27
        la, ha = self.branch(x_normal, self.normal)
        le, he = self.branch(x_abnormal, self.abnormal)
        logits = torch.cat([la, le])
        labels = torch.cat([torch.zeros_like(la), torch.ones_like(le)])
        parts = ((ha + he) / 2, self.contrast_loss(), self.diversity_loss(),
                 F.binary_cross_entropy_with_logits(logits, labels))
        return sum(w * p for w, p in zip(self.cfg.lambdas, parts))

    def score(self, x):                                             # Eq. 28
        """Distance of each time step to its nearest normal slot: (B, L)."""
        z = self.stfe(x)
        return torch.cdist(z.reshape(-1, z.shape[-1]), self.normal).min(1).values.view(z.shape[:2])


# ---------- Training and inference (3.5) ----------
class Detector:
    def __init__(self, cfg, seed=0):
        torch.manual_seed(seed)
        self.cfg, self.seed = cfg, seed
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = EASTKB(cfg).to(self.device)

    def _scale(self, x):
        x = np.asarray(x, dtype=np.float32)
        if x.ndim == 1:
            x = x[:, None]
        return (x - self.mean) / self.std

    def _epoch(self, windows, gen, opt=None):
        self.model.train(opt is not None)
        order = torch.randperm(len(windows), generator=gen) if opt else torch.arange(len(windows))
        total = 0.0
        for i in range(0, len(order), self.cfg.batch):
            xa = windows[order[i:i + self.cfg.batch]]
            xe, _ = simulate_anomalies(xa, self.cfg, gen)
            with torch.set_grad_enabled(opt is not None):
                loss = self.model.loss(xa.to(self.device), xe.to(self.device))
            if opt:
                opt.zero_grad()
                loss.backward()
                opt.step()
            total += loss.item() * len(xa)
        return total / len(windows)

    def fit(self, train, verbose=False):
        raw = np.asarray(train, dtype=np.float32)
        raw = raw[:, None] if raw.ndim == 1 else raw
        cut = int(len(raw) * 0.8)                      # last 20% for validation
        self.mean = raw[:cut].mean(0)
        self.std = raw[:cut].std(0)
        self.std[self.std < 1e-8] = 1.0
        data = self._scale(raw)
        tr = torch.from_numpy(sliding_windows(data[:cut], self.cfg.window, self.cfg.stride)[0])
        va = torch.from_numpy(sliding_windows(data[cut:], self.cfg.window, self.cfg.stride)[0])
        opt = torch.optim.Adam(self.model.parameters(), lr=self.cfg.lr)
        gen = torch.Generator().manual_seed(self.seed)
        best, state, bad, self.history = float("inf"), None, 0, []
        for epoch in range(self.cfg.epochs):
            tl = self._epoch(tr, gen, opt)
            vl = self._epoch(va, torch.Generator().manual_seed(123))
            self.history.append((tl, vl))
            if verbose:
                print(f"epoch {epoch + 1}: train {tl:.4f}  val {vl:.4f}")
            if vl < best:
                best, state, bad = vl, copy.deepcopy(self.model.state_dict()), 0
            else:
                bad += 1
                if bad >= self.cfg.patience:
                    break
        self.model.load_state_dict(state)
        val_scores = self._raw_scores(data[cut:])
        self.score_mean, self.score_std = val_scores.mean(), val_scores.std() + 1e-8
        return self

    @torch.no_grad()
    def _raw_scores(self, data):
        self.model.eval()
        windows, starts = sliding_windows(data, self.cfg.window, self.cfg.stride)
        total, count = np.zeros(len(data)), np.zeros(len(data))
        for i in range(0, len(windows), self.cfg.batch):
            batch = torch.from_numpy(windows[i:i + self.cfg.batch]).to(self.device)
            for s, row in zip(starts[i:i + self.cfg.batch], self.model.score(batch).cpu().numpy()):
                total[s:s + self.cfg.window] += row
                count[s:s + self.cfg.window] += 1
        return total / np.maximum(count, 1)

    def score(self, series):
        """Standardised anomaly score per time step (validation mean/std)."""
        return (self._raw_scores(self._scale(series)) - self.score_mean) / self.score_std

    def predict(self, series, threshold=3.0):
        return (self.score(series) > threshold).astype(int)


# ---------- Metrics (4.1.2) ----------
def point_adjust(pred, truth):
    pred, truth = np.array(pred, dtype=int), np.array(truth, dtype=int)
    edges = np.diff(np.concatenate([[0], truth, [0]]))
    for s, e in zip(np.where(edges == 1)[0], np.where(edges == -1)[0]):
        if pred[s:e].any():
            pred[s:e] = 1
    return pred


def precision_recall_f1(pred, truth, adjust=False):
    pred, truth = np.array(pred, dtype=int), np.array(truth, dtype=int)
    if adjust:
        pred = point_adjust(pred, truth)
    tp = int(((pred == 1) & (truth == 1)).sum())
    p = tp / max(int(pred.sum()), 1)
    r = tp / max(int(truth.sum()), 1)
    return p, r, 2 * p * r / (p + r) if p + r else 0.0
