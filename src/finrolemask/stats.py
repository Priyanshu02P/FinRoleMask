from __future__ import annotations
import numpy as np
from .metrics import statistic


def _as4(a):
    a = np.asarray(a, dtype=float)
    return a[None] if a.ndim == 3 else a  # (S, D, L, 4)


def _stat_over_seeds(sums, stat):  # sums (S, L, 4) -> scalar (mean over seeds)
    return statistic(sums, stat).mean(axis=-1)


def bootstrap(a, b=None, stat="macro_f1", n_boot=2000, seed=0, ci=0.95, chunk=200):
    """Paired bootstrap over documents. a, b: counts (D,L,4) or (S,D,L,4) for ONE metric mode, same document order.
    Seeds are averaged inside every resample. Returns point estimate and percentile interval (in points)."""
    A = _as4(a); B = _as4(b) if b is not None else None
    D = A.shape[1]
    point = 100 * _stat_over_seeds(A.sum(1), stat)
    if B is not None:
        assert B.shape[1] == D, "paired bootstrap needs the same documents"
        point = point - 100 * _stat_over_seeds(B.sum(1), stat)
    rng = np.random.default_rng(seed)
    vals, done = [], 0
    while done < n_boot:
        c = min(chunk, n_boot - done)
        idx = rng.integers(0, D, size=(c, D))
        v = statistic(A[:, idx].sum(2), stat).mean(0)          # (c,)
        if B is not None:
            v = v - statistic(B[:, idx].sum(2), stat).mean(0)
        vals.append(100 * v); done += c
    vals = np.concatenate(vals)[:n_boot]
    lo, hi = np.percentile(vals, [(1 - ci) / 2 * 100, (1 + ci) / 2 * 100])
    return {"estimate": float(point), "lo": float(lo), "hi": float(hi), "n_boot": int(len(vals))}


def bootstrap_vector(x, y=None, n_boot=2000, seed=0, ci=0.95):
    """Bootstrap the mean of per-item values (e.g. per role-swap pair), optionally of the difference x-y (paired)."""
    x = np.asarray(x, float); v = x if y is None else x - np.asarray(y, float)
    rng = np.random.default_rng(seed)
    m = v[rng.integers(0, len(v), size=(n_boot, len(v)))].mean(1)
    lo, hi = np.percentile(m, [(1 - ci) / 2 * 100, (1 + ci) / 2 * 100])
    return {"estimate": float(v.mean()), "lo": float(lo), "hi": float(hi)}
