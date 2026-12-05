"""Exact FP64 clustering evaluation metrics (centered shortlist + direct FP64 argmin & SSE)."""

import numpy as np
from . import _native


def exact_mse_and_stats(x, centroids):
    """Compute EXACT L2 MSE in FP64 against final centroids (ground truth evaluator).

    Uses centered FP32 SGEMM to shortlist the top-8 candidates per vector, then evaluates
    direct FP64 sum((double(x[l]) - double(c[l]))^2) across all top-8 candidates to pick
    the provably exact FP64 nearest centroid (lower-ID tie-breaking) and accumulate exact
    FP64 SSE and int64 cluster counts — zero FP32 norm-cancellation bias even on shifted
    or tightly-split centroids.

    Returns dict with:
      - mse: float (mean squared L2 distance in FP64)
      - dead_zero: int (clusters with 0 points)
      - dead_lt10: int (clusters with <10 points)
      - imbalance: float (k * sum(counts^2) / n^2)
      - counts: ndarray (k,) int64
    """
    x = np.ascontiguousarray(x, dtype=np.float32)
    c = np.ascontiguousarray(centroids, dtype=np.float32)
    n = x.shape[0]
    k = c.shape[0]
    total_sse, counts = _native.exact_eval_f64(x, c)
    mse = total_sse / n
    imbalance = float(k * np.dot(counts.astype(np.float64), counts.astype(np.float64)) / (n * n))
    return {
        "mse": mse,
        "dead_zero": int((counts == 0).sum()),
        "dead_lt10": int((counts < 10).sum()),
        "imbalance": imbalance,
        "counts": counts,
    }


def spectrum_summary(x, sample_size=16384, seed=0):
    """Measure eigenvalue spectrum concentration of a dataset."""
    rng = np.random.default_rng(seed)
    n, d = x.shape
    idx = rng.choice(n, size=min(n, sample_size), replace=False)
    xs = x[idx].astype(np.float64)
    xs -= xs.mean(axis=0, keepdims=True)
    cov = (xs.T @ xs) / len(xs)
    eigvals = np.linalg.eigvalsh(cov)[::-1]
    eigvals = np.maximum(eigvals, 0.0)
    cum = np.cumsum(eigvals) / max(eigvals.sum(), 1e-30)
    eff_rank = float((eigvals.sum() ** 2) / max((eigvals ** 2).sum(), 1e-30))
    return {
        "d": d,
        "eff_rank": eff_rank,
        "top16_var": float(cum[min(15, d - 1)]),
        "top32_var": float(cum[min(31, d - 1)]),
        "top64_var": float(cum[min(63, d - 1)]),
        "d_for_80pct": int(np.searchsorted(cum, 0.80) + 1),
        "d_for_90pct": int(np.searchsorted(cum, 0.90) + 1),
    }
