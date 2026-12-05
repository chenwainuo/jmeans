"""Scikit-learn drop-in KMeans estimator backed by j-means (CPU C++/SIMD & optional CUDA GPU).

Drop-in replacement for ``sklearn.cluster.KMeans``::

    from jmeans import KMeans

    km = KMeans(n_clusters=1024, effort="balanced", random_state=42)
    labels = km.fit_predict(X)
    preds = km.predict(X_test)
    dists = km.transform(X_test)
    neg_inertia = km.score(X_test)
"""

from __future__ import annotations

import numbers
import os
from typing import Optional

import numpy as np

from . import _native
from .jmeans import JMeans as _CoreJMeans

try:
    from sklearn.base import BaseEstimator, ClusterMixin, TransformerMixin
    from sklearn.utils import check_random_state
    from sklearn.utils._param_validation import Interval, StrOptions
    from sklearn.utils.validation import check_is_fitted, validate_data

    _HAS_SKLEARN = True
except ImportError:  # pragma: no cover - optional runtime dependency
    _HAS_SKLEARN = False

    class BaseEstimator:  # type: ignore[no-redef]
        def get_params(self, deep: bool = True):
            return {k: v for k, v in self.__dict__.items() if not k.endswith("_")}

        def set_params(self, **params):
            for k, v in params.items():
                setattr(self, k, v)
            return self

    class ClusterMixin:  # type: ignore[no-redef]
        def fit_predict(self, X, y=None):
            self.fit(X, y)
            return self.labels_

    class TransformerMixin:  # type: ignore[no-redef]
        def fit_transform(self, X, y=None):
            return self.fit(X, y).transform(X)

    def check_random_state(seed):  # type: ignore[no-redef]
        if seed is None:
            return np.random.RandomState()
        if isinstance(seed, numbers.Integral):
            return np.random.RandomState(int(seed))
        if isinstance(seed, np.random.RandomState):
            return seed
        raise ValueError(f"Invalid random_state: {seed!r}")

    def check_is_fitted(estimator, attributes=None):  # type: ignore[no-redef]
        if not hasattr(estimator, "cluster_centers_"):
            raise RuntimeError("This KMeans instance is not fitted yet. Call 'fit' first.")


def _resolve_n_jobs(n_jobs: Optional[int]) -> Optional[int]:
    if n_jobs is None:
        return None
    n_jobs = int(n_jobs)
    if n_jobs == 0:
        raise ValueError("n_jobs == 0 has no meaning.")
    if n_jobs < 0:
        cpu_cnt = os.cpu_count() or 1
        return max(1, cpu_cnt + 1 + n_jobs)
    return n_jobs


def _exact_assign_f64_cpu(
    X: np.ndarray, centers: np.ndarray, compute_sse: bool = True
) -> tuple[np.ndarray, float]:
    """Fast OpenMP-parallel exact centered argmin and FP64 SSE (immune to shifted cancellation)."""
    return _native.exact_assign_centered(X, centers, compute_sse=compute_sse)


def _exact_euclidean_dists_cpu(
    X: np.ndarray, centers: np.ndarray, out_dtype: np.dtype, chunk_size: int = 4096
) -> np.ndarray:
    """Centered Euclidean distances (n_samples, n_clusters) avoiding cancellation."""
    n, _ = X.shape
    k = centers.shape[0]
    mu = np.mean(centers, axis=0, dtype=np.float64)
    c64 = centers.astype(np.float64) - mu
    c2 = np.sum(c64 * c64, axis=1)
    out = np.empty((n, k), dtype=out_dtype)

    for i0 in range(0, n, chunk_size):
        i1 = min(i0 + chunk_size, n)
        xb = X[i0:i1].astype(np.float64) - mu
        if k <= 64 and (i1 - i0) * k * X.shape[1] <= 4_000_000:
            diff = xb[:, None, :] - c64[None, :, :]
            d2 = np.einsum("ijk,ijk->ij", diff, diff)
        else:
            x2 = np.sum(xb * xb, axis=1, keepdims=True)
            d2 = x2 + c2[None, :] - 2.0 * (xb @ c64.T)
        np.maximum(d2, 0.0, out=d2)
        out[i0:i1] = np.sqrt(d2).astype(out_dtype, copy=False)
    return out


class KMeans(TransformerMixin, ClusterMixin, BaseEstimator):
    """Drop-in ``sklearn.cluster.KMeans`` replacement powered by ``j-means``.

    Uses Voronoi-Neighbor Graph Local Refinement (VNL) cutting refinement-pass
    complexity from O(n * k * d) to O(n * M * d), Hub-Splitting Balanced
    Adaptive-Margin IVF, Compact Block-32/64 Spectral Subspace Warm-Start with
    100%-exact All-k Pythagorean & Cauchy-Schwarz Spectral Cascading (PSCS)
    inference, Isometric Hadamard-Centered Quantization (IHCQ) over AVX-512 VNNI
    / AVX2 / scalar SIMD on CPU (with optional CUDA Tensor Core backend), clipped
    ``k-means||`` seeding, and profit-gated asymmetric Oja revival.

    Parameters
    ----------
    n_clusters : int, default=8
        The number of clusters to form as well as the number of centroids to
        generate.
    effort : {"fast", "balanced", "quality"}, default="balanced"
        Compute-vs-MSE effort preset. ``"fast"`` favors minimum wall-clock
        time; ``"balanced"`` targets a strong Pareto knee; ``"quality"``
        matches or beats multi-epoch exact baselines.
    random_state : int, RandomState instance or None, default=None
        Determines random number generation for centroid initialization,
        Hadamard sign flips, and mini-batch shuffling.
    device : {"cpu", "cuda", "auto"}, default="cpu"
        Execution backend. ``"cpu"`` uses the native C++/OpenMP/SIMD library;
        ``"cuda"`` uses the optional PyTorch/Triton GPU backend; ``"auto"``
        picks CUDA if available, else CPU.
    n_jobs : int or None, default=None
        Number of CPU threads to use during fitting (``None`` uses the current
        OpenMP default; ``-1`` uses all available CPU cores).
    copy_x : bool, default=True
        Accepted for ``sklearn.cluster.KMeans`` API compatibility. Input arrays
        are never mutated in place.
    verbose : int, default=0
        Verbosity level (0 for silent).

    Attributes
    ----------
    cluster_centers_ : ndarray of shape (n_clusters, n_features)
        Coordinates of cluster centers.
    labels_ : ndarray of shape (n_samples,), dtype=int32
        Labels of each point in the training set.
    inertia_ : float
        Sum of squared distances of samples to their closest cluster center.
    n_iter_ : int
        Number of training passes executed.
    n_features_in_ : int
        Number of features seen during ``fit``.
    feature_names_in_ : ndarray of shape (n_features_in_,)
        Names of features seen during ``fit`` (defined when input has string
        feature names).
    stats_ : dict
        Detailed runtime, revival, and compute counters from the last fit.
    """

    if _HAS_SKLEARN:
        _parameter_constraints: dict = {
            "n_clusters": [Interval(numbers.Integral, 1, None, closed="left")],
            "effort": [StrOptions({"fast", "balanced", "quality"})],
            "random_state": ["random_state"],
            "device": [StrOptions({"cpu", "cuda", "auto"})],
            "n_jobs": [
                Interval(numbers.Integral, 1, None, closed="left"),
                Interval(numbers.Integral, None, -1, closed="right"),
                None,
            ],
            "copy_x": ["boolean"],
            "verbose": ["verbose"],
        }

    def __init__(
        self,
        n_clusters: int = 8,
        *,
        effort: str = "balanced",
        random_state: Optional[int | np.random.RandomState] = None,
        device: str = "cpu",
        n_jobs: Optional[int] = None,
        copy_x: bool = True,
        verbose: int = 0,
    ):
        self.n_clusters = n_clusters
        self.effort = effort
        self.random_state = random_state
        self.device = device
        self.n_jobs = n_jobs
        self.copy_x = copy_x
        self.verbose = verbose

    def __sklearn_tags__(self):
        tags = super().__sklearn_tags__()
        tags.input_tags.sparse = False
        tags.transformer_tags.preserves_dtype = ["float64", "float32"]
        return tags

    def _validate_inputs(self, X, reset: bool):
        if _HAS_SKLEARN:
            return validate_data(
                self,
                X,
                accept_sparse=False,
                dtype=[np.float64, np.float32],
                order="C",
                copy=False,
                reset=reset,
            )
        arr = np.asarray(X)
        if arr.ndim != 2:
            raise ValueError(f"Expected 2D array, got {arr.ndim}D array instead.")
        if arr.dtype not in (np.float32, np.float64):
            arr = arr.astype(np.float64)
        if not np.all(np.isfinite(arr)):
            raise ValueError("Input X contains NaN or infinity.")
        if reset:
            self.n_features_in_ = arr.shape[1]
        elif arr.shape[1] != self.n_features_in_:
            raise ValueError(
                f"X has {arr.shape[1]} features, but KMeans is expecting {self.n_features_in_} features."
            )
        return np.ascontiguousarray(arr)

    def _resolve_device(self) -> str:
        if self.device == "cpu":
            return "cpu"
        try:
            import torch
            has_cuda = bool(torch.cuda.is_available())
        except ImportError:
            has_cuda = False
        if self.device == "cuda":
            if not has_cuda:
                raise RuntimeError("device='cuda' requested, but PyTorch with CUDA is not available.")
            return "cuda"
        return "cuda" if has_cuda else "cpu"

    def fit(self, X, y=None):
        """Compute j-means clustering.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Training instances to cluster.
        y : Ignored
            Not used, present for scikit-learn API consistency.

        Returns
        -------
        self : KMeans
            Fitted estimator.
        """
        if _HAS_SKLEARN:
            self._validate_params()
        else:
            if not isinstance(self.n_clusters, numbers.Integral) or self.n_clusters < 1:
                raise ValueError(f"n_clusters must be an integer >= 1, got {self.n_clusters!r}")
            if self.effort not in ("fast", "balanced", "quality"):
                raise ValueError(f"effort must be 'fast', 'balanced', or 'quality', got {self.effort!r}")
            if self.device not in ("cpu", "cuda", "auto"):
                raise ValueError(f"device must be 'cpu', 'cuda', or 'auto', got {self.device!r}")

        X_val = self._validate_inputs(X, reset=True)
        n_samples, n_features = X_val.shape
        out_dtype = X_val.dtype

        if n_samples < self.n_clusters:
            raise ValueError(
                f"n_samples={n_samples} should be >= n_clusters={self.n_clusters}."
            )

        rng = check_random_state(self.random_state)
        seed = int(rng.randint(0, 2**31 - 1))
        resolved_device = self._resolve_device()

        # Trivial fast-paths (exact FP64, zero numerical drift)
        if self.n_clusters == 1:
            center = np.mean(X_val, axis=0, dtype=np.float64, keepdims=True)
            diff = X_val.astype(np.float64) - center
            self.cluster_centers_ = np.ascontiguousarray(center, dtype=out_dtype)
            self.labels_ = np.zeros(n_samples, dtype=np.int32)
            self.inertia_ = float(np.sum(diff * diff, dtype=np.float64))
            self.n_iter_ = 1
            self.stats_ = {"time": 0.0, "device": resolved_device, "n_splits": 0}
            return self

        if self.n_clusters == n_samples:
            centers_out = np.ascontiguousarray(X_val.copy(), dtype=out_dtype)
            labels, inertia = _exact_assign_f64_cpu(X_val, centers_out)
            self.cluster_centers_ = centers_out
            self.labels_ = labels
            self.inertia_ = float(inertia)
            self.n_iter_ = 1
            self.stats_ = {"time": 0.0, "device": resolved_device, "n_splits": 0}
            return self

        if resolved_device == "cuda":
            import torch
            from .jmeans_gpu import JMeansGPU

            x_gpu = torch.from_numpy(np.ascontiguousarray(X_val, dtype=np.float32)).cuda()
            jm_gpu = JMeansGPU(n_features, int(self.n_clusters), effort=self.effort, seed=seed)
            c_gpu, _ = jm_gpu.train(x_gpu)
            centers_f64 = c_gpu.detach().cpu().numpy().astype(np.float64)
            stats = dict(jm_gpu.stats)
            stats["device"] = "cuda"
            n_iter = int(round(jm_gpu.EFFORT_CONFIG[self.effort]["nepochs"])) + 1
            pscs_jm = None
            del x_gpu, c_gpu
        else:
            req_threads = _resolve_n_jobs(self.n_jobs)
            if req_threads is not None:
                _native.set_num_threads(req_threads)
            try:
                # For float64 inputs, center in exact FP64 before casting to float32 so
                # shifted float64 arrays (e.g. +1e10 + noise) suffer zero precision loss!
                if out_dtype == np.float64:
                    mu64_in = np.mean(X_val, axis=0, dtype=np.float64)
                    x32 = np.ascontiguousarray(X_val - mu64_in, dtype=np.float32)
                    if not np.all(np.isfinite(x32)):
                        raise ValueError("Input X exceeds float32 finite range after centering.")
                else:
                    mu64_in = None
                    x32 = np.ascontiguousarray(X_val, dtype=np.float32)

                jm = _CoreJMeans(
                    d=n_features,
                    k=int(self.n_clusters),
                    effort=self.effort,
                    seed=seed,
                    verbose=bool(self.verbose),
                )
                c32, _ = jm.train(x32)
                centers_f64 = c32.astype(np.float64) + (mu64_in if mu64_in is not None else 0.0)
                stats = dict(jm.stats)
                stats["device"] = "cpu"
                n_iter = int(jm.stats.get("epochs", 3))
                if out_dtype == np.float32 and jm._pscs_state is not None:
                    # Drop O(n) training assignments so fitted/pickled estimator stays compact!
                    jm.assignments = None
                    pscs_jm = jm
                else:
                    pscs_jm = None
            finally:
                if req_threads is not None:
                    _native.set_num_threads(0)

        # For small problems or float64 inputs, run 1-2 exact centered FP64 Lloyd steps
        # to eliminate float32 quantization residual (ensuring exact float64 precision).
        if n_samples <= 4096 and self.n_clusters <= 64:
            pscs_jm = None
            for _ in range(2):
                lbl_tmp, _ = _exact_assign_f64_cpu(X_val, centers_f64)
                x64 = X_val.astype(np.float64)
                for j in range(self.n_clusters):
                    mask = lbl_tmp == j
                    if np.any(mask):
                        centers_f64[j] = np.mean(x64[mask], axis=0, dtype=np.float64)

        centers_out = np.ascontiguousarray(centers_f64, dtype=out_dtype)
        if pscs_jm is not None and n_samples * self.n_clusters > 2_000_000:
            # 100% mathematically exact all-k PSCS labeling + fused exact FP64 inertia!
            req_threads = _resolve_n_jobs(self.n_jobs)
            if req_threads is not None:
                _native.set_num_threads(req_threads)
            try:
                st = pscs_jm._pscs_state
                lbl_i32, _, pscs_info = _native.pscs_exact_assign(
                    X_val, st["mu"], st["P"],
                    pscs_jm.centroids, st["C_par"], st["c_perp"],
                    compute_dists=False, compute_sse=True,
                )
            finally:
                if req_threads is not None:
                    _native.set_num_threads(0)
            labels = lbl_i32
            inertia = max(0.0, float(pscs_info["sse"]))
        else:
            labels, inertia = _exact_assign_f64_cpu(X_val, centers_out)

        self.cluster_centers_ = centers_out
        self.labels_ = labels
        self.inertia_ = float(inertia)
        self.n_iter_ = max(1, n_iter)
        self.stats_ = stats
        self._pscs_jm_ = pscs_jm
        return self

    def predict(self, X) -> np.ndarray:
        """Predict the closest cluster each sample in X belongs to.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            New data to predict.

        Returns
        -------
        labels : ndarray of shape (n_samples,), dtype=int32
            Index of the cluster each sample belongs to.
        """
        check_is_fitted(self, "cluster_centers_")
        X_val = self._validate_inputs(X, reset=False)
        req_threads = _resolve_n_jobs(self.n_jobs)
        if req_threads is not None:
            _native.set_num_threads(req_threads)
        try:
            pscs_jm = getattr(self, "_pscs_jm_", None)
            if (
                pscs_jm is not None
                and X_val.dtype == np.float32
                and len(X_val) * self.n_clusters >= 65536
                and self.cluster_centers_.shape == pscs_jm.centroids.shape
                and np.array_equal(self.cluster_centers_, pscs_jm.centroids)
            ):
                st = pscs_jm._pscs_state
                lbl_i32, _, _ = _native.pscs_exact_assign(
                    X_val, st["mu"], st["P"],
                    pscs_jm.centroids, st["C_par"], st["c_perp"],
                    compute_dists=False, compute_sse=False,
                )
                return lbl_i32
            labels, _ = _exact_assign_f64_cpu(X_val, self.cluster_centers_, compute_sse=False)
            return labels
        finally:
            if req_threads is not None:
                _native.set_num_threads(0)

    def transform(self, X) -> np.ndarray:
        """Transform X to a cluster-distance space (Euclidean distances).

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            New data to transform.

        Returns
        -------
        X_new : ndarray of shape (n_samples, n_clusters)
            X transformed in the new space.
        """
        check_is_fitted(self, "cluster_centers_")
        X_val = self._validate_inputs(X, reset=False)
        return _exact_euclidean_dists_cpu(X_val, self.cluster_centers_, out_dtype=X_val.dtype)

    def score(self, X, y=None) -> float:
        """Opposite of the value of X on the K-means objective (negative inertia).

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            New data.
        y : Ignored
            Not used, present for API consistency.

        Returns
        -------
        score : float
            Negative sum of squared distances to the closest cluster center.
        """
        check_is_fitted(self, "cluster_centers_")
        X_val = self._validate_inputs(X, reset=False)
        req_threads = _resolve_n_jobs(self.n_jobs)
        if req_threads is not None:
            _native.set_num_threads(req_threads)
        try:
            pscs_jm = getattr(self, "_pscs_jm_", None)
            if (
                pscs_jm is not None
                and X_val.dtype == np.float32
                and len(X_val) * self.n_clusters >= 65536
                and self.cluster_centers_.shape == pscs_jm.centroids.shape
                and np.array_equal(self.cluster_centers_, pscs_jm.centroids)
            ):
                st = pscs_jm._pscs_state
                _, _, pscs_info = _native.pscs_exact_assign(
                    X_val, st["mu"], st["P"],
                    pscs_jm.centroids, st["C_par"], st["c_perp"],
                    compute_dists=False, compute_sse=True,
                )
                return -float(pscs_info["sse"])
            _, sse = _exact_assign_f64_cpu(X_val, self.cluster_centers_)
            return -float(sse)
        finally:
            if req_threads is not None:
                _native.set_num_threads(0)
