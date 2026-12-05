"""Dataset loaders for real benchmark datasets, e-means paper synthetics, and adversarial LLM embeddings."""

import os
from pathlib import Path
import numpy as np

DATA_DIR = Path(os.environ.get("JMEANS_DATA_DIR", Path(__file__).resolve().parent.parent / "data"))


def _dedup_split(x_all, n_train, n_test, seed=0):
    """Split array into disjoint train and test sets (matching e-means protocol)."""
    rng = np.random.default_rng(seed)
    total = len(x_all)
    n_test = min(n_test, max(1000, total // 10))
    n_train = min(n_train, total - n_test)
    perm = rng.permutation(total)
    x_test = np.ascontiguousarray(x_all[perm[:n_test]], dtype=np.float32)
    x_train = np.ascontiguousarray(x_all[perm[n_test : n_test + n_train]], dtype=np.float32)
    return x_train, x_test


def load_real_dataset(name, n_train=None, n_test=10_000, seed=0):
    """Load a real HDF5 benchmark dataset (sift, glove, gist, fashion_mnist).

    Returns (x_train, x_test) as contiguous float32 arrays.
    """
    import h5py

    file_map = {
        "sift": DATA_DIR / "sift-128-euclidean.hdf5",
        "glove": DATA_DIR / "glove-100-angular.hdf5",
        "gist": DATA_DIR / "gist-960-euclidean.hdf5",
        "fashion_mnist": DATA_DIR / "fashion-mnist-784-euclidean.hdf5",
    }
    if name not in file_map:
        raise ValueError(f"Unknown dataset {name!r}; choose from {list(file_map)}")
    path = file_map[name]
    with h5py.File(path, "r") as f:
        ds = f["train"]
        total = ds.shape[0]
        if n_train is None:
            n_train = total - n_test
        need = min(total, n_train + n_test)
        if need < total:
            rng = np.random.default_rng(seed)
            idx = np.sort(rng.choice(total, size=need, replace=False))
            x_all = np.asarray(ds[idx], dtype=np.float32)
        else:
            x_all = np.asarray(ds[:], dtype=np.float32)

    x_train, x_test = _dedup_split(x_all, n_train, n_test, seed=seed + 17)
    return x_train, x_test


def generate_synthetic(kind, n_train, d, k=None, n_test=10_000, seed=0):
    """Generate synthetic datasets following Appendix E.2 of arXiv:2611.09501 + adversarial LLM embeddings.

    Supported kinds:
      - 'isotropic': standard Gaussian N(0, I_d)
      - 'uniform': uniform cube U(-sqrt(3), sqrt(3))^d
      - 'stretched_0.5', 'stretched_1', 'stretched_2': anisotropic Gaussian
      - 'gmm': k well-separated Gaussians (sigma_mu^2 = 2/3, sigma_w^2 = 1/3)
      - 'zipf_gmm': same as gmm with Zipf-1/g cluster weights
      - 'llm_outlier': adversarial shifted narrow-cone high-d embeddings with
        power-law spectrum (rank ~ 128), non-zero mean shift ||mu|| ~ 10*sigma,
        and 8 rogue outlier channels at 35x RMS (stress-tests naive INT8/FP32 cancellation!)
    """
    rng = np.random.default_rng(seed)
    n_total = n_train + n_test

    if kind == "isotropic":
        x = rng.standard_normal((n_total, d), dtype=np.float32)
    elif kind == "uniform":
        bound = np.float32(np.sqrt(3.0))
        x = rng.uniform(-bound, bound, size=(n_total, d)).astype(np.float32)
    elif kind.startswith("stretched_"):
        alpha = float(kind.split("_")[1])
        idx = np.arange(1, d + 1, dtype=np.float64)
        lam = idx ** (-alpha)
        lam = d * lam / lam.sum()
        scales = np.sqrt(lam).astype(np.float32)
        x = rng.standard_normal((n_total, d), dtype=np.float32) * scales[None, :]
    elif kind in ("gmm", "zipf_gmm"):
        if k is None:
            raise ValueError("k is required for gmm / zipf_gmm")
        sigma_mu = np.float32(np.sqrt(2.0 / 3.0))
        sigma_w = np.float32(np.sqrt(1.0 / 3.0))
        centers = rng.standard_normal((k, d), dtype=np.float32) * sigma_mu
        if kind == "gmm":
            probs = np.full(k, 1.0 / k, dtype=np.float64)
        else:
            w = 1.0 / np.arange(1, k + 1, dtype=np.float64)
            probs = w / w.sum()
        g = rng.choice(k, size=n_total, p=probs)
        x = centers[g] + rng.standard_normal((n_total, d), dtype=np.float32) * sigma_w
    elif kind == "llm_outlier":
        # Structured semantic clusters on a realistic power-law embedding spectrum,
        # shifted into a narrow cone (||mu|| = 10 * sigma) with 8 rogue outlier channels (35x RMS).
        k_modes = k if k is not None else 2048
        r_sig = min(128, d // 2)
        # Orthonormal semantic basis
        A = rng.standard_normal((d, r_sig), dtype=np.float32)
        Q, _ = np.linalg.qr(A, mode="reduced")
        Q = np.ascontiguousarray(Q, dtype=np.float32)
        spec = (np.arange(1, r_sig + 1, dtype=np.float32) ** -0.6)
        spec /= np.sqrt(np.mean(spec ** 2))
        centers_low = rng.standard_normal((k_modes, r_sig), dtype=np.float32) * (spec[None, :] * 0.9)
        w = 1.0 / (np.arange(1, k_modes + 1, dtype=np.float64) ** 0.5)
        probs = w / w.sum()
        g = rng.choice(k_modes, size=n_total, p=probs)
        z_low = centers_low[g] + rng.standard_normal((n_total, r_sig), dtype=np.float32) * (spec[None, :] * 0.35)
        x = z_low @ Q.T
        # Add mild full-d isotropic background variance (~15% total variance)
        x += rng.standard_normal((n_total, d), dtype=np.float32) * np.float32(0.12)
        # Add 8 rogue transformer outlier channels (35x coordinate RMS)
        rms = float(np.sqrt(np.mean(x.astype(np.float64) ** 2)))
        outlier_ch = rng.choice(d, size=min(8, d), replace=False)
        x[:, outlier_ch] += rng.standard_normal((n_total, len(outlier_ch)), dtype=np.float32) * np.float32(35.0 * rms)
        # Shift global mean far from origin (narrow cone ||mu|| = 10 * ||x_centered||_rms)
        row_rms = float(np.sqrt(np.mean(np.sum(x.astype(np.float64) ** 2, axis=1))))
        mu_dir = rng.standard_normal(d).astype(np.float64)
        mu_dir /= np.linalg.norm(mu_dir)
        mu_shift = (mu_dir * (10.0 * row_rms)).astype(np.float32)
        x += mu_shift[None, :]
    else:
        raise ValueError(f"Unknown synthetic kind {kind!r}")

    return (
        np.ascontiguousarray(x[:n_train], dtype=np.float32),
        np.ascontiguousarray(x[n_train:], dtype=np.float32),
    )
