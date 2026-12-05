"""j-means v2: Isometric Hadamard-Centered Quantization (IHCQ) + Principled Spectral Warm-Start
+ Stateless Batch-Inverted Block-GEMM IVF + Profit-Gated Asymmetric Oja Revival
+ Stationary Top-R Exact-FP32 Polish.
"""

import math
import time
import numpy as np

from . import _native
from .baselines import (
    resolve_emeans_recipe,
    _epoch_seed,
    _CHECK_UNUSED_EVERY,
    _INIT_USAGE,
)


def _round_pow2(v):
    if v <= 1:
        return 1
    lo = 2 ** int(math.floor(math.log2(v)))
    hi = 2 * lo
    return lo if v / lo < hi / v else hi


def _make_hadamard_signs(d_pad64, seed):
    rng = np.random.default_rng(seed)
    return np.where(rng.integers(0, 2, size=d_pad64) == 0, -1.0, 1.0).astype(np.float32)


def _compute_spectral_subspace(x, mu, k, E_sub, cand_k, sample_size=8192, force_pca="auto", seed=0):
    """Principled thin randomized SVD with variance + analytical cost gate.

    Returns (use_subspace, d_low, P, captured_var, fp32_macs).
    Guarantees d_low is always a multiple of 64 (or disables subspace if impossible).
    """
    n, d = x.shape
    if force_pca is False or d < 256 or k < 64:
        return False, d, None, 1.0, 0

    ns = min(n, sample_size)
    max_aligned = ((min(d // 2, 256, ns) // 64) * 64)
    if max_aligned < 64:
        return False, d, None, 1.0, 0

    rng = np.random.default_rng(seed)
    idx = rng.choice(n, size=ns, replace=False) if ns < n else np.arange(n)
    xs = np.ascontiguousarray(x[idx], dtype=np.float32)
    xc = xs - mu[None, :]
    tot_var = float(np.einsum("ij,ij->", xc.astype(np.float64), xc.astype(np.float64)) / ns)
    if tot_var <= 1e-30:
        return False, d, None, 1.0, 0

    r = max_aligned
    oversamp = min(d, ns, r + 16)
    omega = np.ascontiguousarray(rng.standard_normal((d, oversamp)), dtype=np.float32)
    Y = _native.project_subspace(xs, mu, omega)
    Q, _ = np.linalg.qr(Y, mode="reduced")
    Z = np.ascontiguousarray(xc.T @ Q, dtype=np.float32)
    Qz, _ = np.linalg.qr(Z, mode="reduced")
    Y = _native.project_subspace(xs, mu, Qz)
    Q, _ = np.linalg.qr(Y, mode="reduced")
    B = Q.T @ xc
    _, svals, vt = np.linalg.svd(B, full_matrices=False)
    eigvals = (svals.astype(np.float64) ** 2) / ns
    P_all = np.ascontiguousarray(vt[:r].T.astype(np.float32))
    eigvals = eigvals[: P_all.shape[1]]
    svd_macs = int(ns) * int(d) * int(oversamp) * 4

    cum = np.cumsum(eigvals) / tot_var
    # Choose smallest 64-aligned d_low <= max_aligned reaching >= 0.70 variance,
    # else max_aligned if it reaches >= 0.55 variance.
    d_low = None
    cap_var = 0.0
    for cand in range(64, P_all.shape[1] + 1, 64):
        cv = float(cum[cand - 1])
        if cv >= 0.70:
            d_low = cand
            cap_var = cv
            break
    if d_low is None:
        cand = (P_all.shape[1] // 64) * 64
        if cand >= 64:
            cv = float(cum[cand - 1])
            if cv >= 0.55 or force_pca is True:
                d_low = cand
                cap_var = cv

    if d_low is None:
        return False, d, None, float(cum[-1]) if len(cum) else 0.0, svd_macs

    # Analytical cost gate: subspace projection (FP32) + E_sub subspace passes (INT8)
    # must beat running E_sub full-d passes directly in INT8.
    d_pad64 = ((d + 63) // 64) * 64
    proj_cost_equiv = 4 * int(n) * int(d) * int(d_low)
    sub_cost = int(E_sub) * int(n) * int(cand_k) * int(d_low)
    full_cost = int(E_sub) * int(n) * int(cand_k) * int(d_pad64)
    pays_off = (proj_cost_equiv + sub_cost) < int(0.75 * full_cost)

    if force_pca is True or (cap_var >= 0.55 and pays_off):
        P = np.ascontiguousarray(P_all[:, :d_low], dtype=np.float32)
        return True, d_low, P, cap_var, svd_macs

    return False, d, None, cap_var, svd_macs


def _fast_mini_lloyd(x_centered, k, n_iter=6, seed=0):
    """Fast exact FP32 mini-Lloyd on centered vectors for coarse IVF meta-centroids."""
    n, d = x_centered.shape
    rng = np.random.default_rng(seed)
    if n <= k:
        if n == k:
            return x_centered.copy(), 0
        extra = x_centered[rng.choice(n, size=k - n, replace=True)]
        return np.ascontiguousarray(np.vstack([x_centered, extra]), dtype=np.float32), 0

    c = np.ascontiguousarray(x_centered[rng.choice(n, size=k, replace=False)], dtype=np.float32)
    x_norms = _native.row_norms_sq(x_centered)
    fp32_macs = int(n) * int(d)
    for _ in range(n_iter):
        c_norms = _native.row_norms_sq(c)
        l1, _ = _native.exact_assign_top2(x_centered, c, x_norms, c_norms, need_top2=False)
        fp32_macs += int(n) * int(k) * int(d)
        sums, counts = _native.batch_sums_counts(x_centered, l1, k)
        ne = counts > 0
        c[ne] = sums[ne] / counts[ne, None]
        em = np.flatnonzero(~ne)
        if len(em) > 0:
            non_em = np.flatnonzero(ne)
            if len(non_em) > 0:
                order_big = non_em[np.argsort(-counts[non_em])]
                donors = order_big[np.arange(len(em)) % len(order_big)]
                eps = rng.standard_normal((len(em), d)).astype(np.float32)
                scale = np.maximum(np.linalg.norm(c[donors], axis=1, keepdims=True) * 1e-4, 1e-5)
                eps /= np.maximum(np.linalg.norm(eps, axis=1, keepdims=True), 1e-12)
                c[em] = c[donors] + eps * scale
    return c, fp32_macs


def _clipped_kmeans_parallel_init(x, mu, qx, xn, sx, signs, k, seed=0):
    """Quantile-clipped 2-round sketch k-means|| initialization using fast IHCQ VNNI.

    Seeds separated rare modes at t=0 without outlier poisoning (98th-percentile distance clip).
    Returns (centroids_centered, int8_macs, fp32_macs).
    """
    n, d = x.shape
    d_pad64 = qx.shape[1]
    rng = np.random.default_rng(seed)

    # For very small n/k or tiny k, uniform without replacement is optimal & instant
    if k <= 4 or n <= 2 * k:
        init_ids = rng.choice(n, size=k, replace=False)
        c = np.ascontiguousarray(x[init_ids] - mu[None, :] if mu is not None else x[init_ids], dtype=np.float32)
        return c, 0, int(k) * int(d)

    m = min(n, max(4 * k, 16384))
    sample_ids = rng.choice(n, size=m, replace=False) if m < n else np.arange(n, dtype=np.int64)
    sample_ids = np.ascontiguousarray(sample_ids, dtype=np.int64)

    int8_macs = 0
    fp32_macs = 0

    # Round 1: pick s1 initial centers uniformly from sample
    s1 = min(max(16, k // 8), 1024, k)
    chosen_local = rng.choice(m, size=s1, replace=False)
    chosen_mask = np.zeros(m, dtype=bool)
    chosen_mask[chosen_local] = True

    c_r1_ids = sample_ids[chosen_local]
    c_r1 = np.ascontiguousarray(x[c_r1_ids] - mu[None, :] if mu is not None else x[c_r1_ids], dtype=np.float32)
    qc_pk, cn, sc, bc = _native.ihcq_pack_c(c_r1, None, signs)
    _, d1, _, _ = _native.ihcq_assign_topR(qx, xn, sx, qc_pk, cn, sc, bc, s1, topR=2, row_ids=sample_ids)
    int8_macs += m * s1 * d_pad64
    fp32_macs += s1 * d_pad64 * 2

    def _sample_clipped(d_cur, count):
        avail = np.flatnonzero(~chosen_mask)
        if len(avail) <= count:
            return avail
        w = d_cur[avail].astype(np.float64)
        w = np.where(np.isfinite(w) & (w > 0.0), w, 0.0)
        q98 = float(np.quantile(w, 0.98)) if len(w) > 0 else 0.0
        if q98 > 0.0:
            w = np.minimum(w, q98)
        # Add small uniform floor (5% of mean) so dense regions keep healthy coverage
        w_mean = float(w.mean()) if len(w) > 0 else 0.0
        w = w + (0.05 * w_mean if w_mean > 0.0 else 1.0)
        s = float(w.sum())
        if not math.isfinite(s) or s <= 0.0:
            return rng.choice(avail, size=count, replace=False)
        probs = w / s
        return rng.choice(avail, size=count, replace=False, p=probs)

    # Round 2 (only if more than s1 centers needed): pick s2 centers via clipped D^2, update d1
    rem1 = k - s1
    if rem1 > 0:
        s2 = min(max(16, k // 4), 2048, rem1)
        pick2 = _sample_clipped(d1, s2)
        chosen_mask[pick2] = True
        rem2 = k - int(chosen_mask.sum())
        if rem2 > 0:
            c_r2_ids = sample_ids[pick2]
            c_r2 = np.ascontiguousarray(
                x[c_r2_ids] - mu[None, :] if mu is not None else x[c_r2_ids], dtype=np.float32
            )
            qc_pk2, cn2, sc2, bc2 = _native.ihcq_pack_c(c_r2, None, signs)
            _, d1_r2, _, _ = _native.ihcq_assign_topR(
                qx, xn, sx, qc_pk2, cn2, sc2, bc2, len(pick2), topR=2, row_ids=sample_ids
            )
            int8_macs += m * len(pick2) * d_pad64
            fp32_macs += len(pick2) * d_pad64 * 2
            d1 = np.minimum(d1, d1_r2)
            pick3 = _sample_clipped(d1, rem2)
            chosen_mask[pick3] = True

    final_local = np.flatnonzero(chosen_mask)
    final_ids = sample_ids[final_local[:k]]
    c_init = np.ascontiguousarray(
        x[final_ids] - mu[None, :] if mu is not None else x[final_ids], dtype=np.float32
    )
    return c_init, int8_macs, fp32_macs + int(k) * int(d)


class JMeans:
    """j-means v2: Stateless Streaming Quantized Clustering with Zero O(n) Mutable State.

    Four orthogonal pillars:
      1. Isometric Hadamard-Centered Quantization (IHCQ): global FP64 mean-centering +
         orthonormal block-64 signed FWHT + overflow-free <=512-dim chunked uint8 x int8 VNNI.
      2. Principled Spectral Warm-Start (d >= 256): variance- and cost-gated thin SVD with
         free full-d conditional-mean lift on the final subspace epoch.
      3. Stateless Batch-Inverted Block-GEMM IVF (k >= 2048): on-the-fly coarse routing +
         per-bucket packed 4x32 tiles with guaranteed non-empty buckets.
      4. Profit-Gated Asymmetric Oja Revival + Clipped Sketch k-means|| Init +
         Stationary Top-R Exact-FP32 Rerank Polish.

    Drop-in replacement for e-means / k-means with zero required hyperparameters beyond (d, k):
        jm = JMeans(d, k, effort="balanced")
        centroids, labels = jm.train(x)
        sq_dists, new_labels = jm.assign(x_new)
    """

    def __init__(
        self,
        d,
        k,
        nepochs=None,
        *,
        effort="balanced",
        seed=1234,
        n_threads=None,
        use_pca="auto",
        use_ivf="auto",
        use_init="kmeans||",
        use_polish=True,
        gain_margin=1.05,
        verbose=False,
    ):
        self.d = int(d)
        self.k = int(k)
        self.nepochs = None if nepochs is None else float(nepochs)
        self.effort = effort
        self.seed = int(seed)
        self.n_threads = n_threads
        self.use_pca = use_pca
        self.use_ivf = use_ivf
        self.use_init = use_init
        self.use_polish = bool(use_polish)
        self.gain_margin = float(gain_margin)
        self.verbose = bool(verbose)

        self.centroids = None
        self.assignments = None
        self.stats = {}

    def _resolve_preset(self):
        presets = {
            "fast": dict(
                sub_ep=2, full_ep_after_sub=0, full_ep_direct=2, polish_ep=1,
                probe_frac=0.0625, min_probes=6, rerank_R=4,
            ),
            "balanced": dict(
                sub_ep=3, full_ep_after_sub=1, full_ep_direct=4, polish_ep=1,
                probe_frac=0.10, min_probes=8, rerank_R=4,
            ),
            "quality": dict(
                sub_ep=3, full_ep_after_sub=2, full_ep_direct=5, polish_ep=1,
                probe_frac=0.14, min_probes=10, rerank_R=6,
            ),
        }
        if self.effort not in presets:
            raise ValueError(f"Unknown effort {self.effort!r}; choose from {list(presets)}")
        p = dict(presets[self.effort])

        if self.nepochs is not None:
            tot = max(1, int(round(self.nepochs)))
            pol = min(p["polish_ep"], tot) if self.use_polish else 0
            ema_tot = max(0, tot - pol)
            p["polish_ep"] = pol
            p["full_ep_direct"] = ema_tot
            if ema_tot >= 2:
                p["sub_ep"] = max(1, ema_tot - 1) if self.effort != "fast" else ema_tot
                p["full_ep_after_sub"] = max(0, ema_tot - p["sub_ep"])
            else:
                p["sub_ep"] = ema_tot
                p["full_ep_after_sub"] = 0

        if not self.use_polish:
            p["polish_ep"] = 0
        return p

    def _ivf_for_space(self, k, d_space, preset):
        """Enable Stateless Batch-Inverted IVF iff packed INT8 centroids exceed 512 KB (L2 cache)."""
        d_pad64 = ((d_space + 63) // 64) * 64
        if self.use_ivf == "auto":
            use_ivf = (k >= 1024) and (int(k) * int(d_pad64) > 524_288)
        else:
            use_ivf = bool(self.use_ivf) and (k >= 64)
        if not use_ivf:
            return False, 0, 0
        K_c = min(256, max(32, _round_pow2(math.sqrt(k))))
        L_ivf = min(K_c, max(preset["min_probes"], int(math.ceil(preset["probe_frac"] * K_c))))
        return True, K_c, L_ivf

    def train(self, x):
        """Train j-means v2 on float32 array x of shape (n, d). Returns (centroids, labels)."""
        if self.n_threads is not None:
            _native.set_num_threads(int(self.n_threads))

        x = np.ascontiguousarray(x, dtype=np.float32)
        if x.ndim != 2:
            raise ValueError(f"Expected 2D array, got shape {x.shape}")
        n, d = x.shape
        k = self.k
        if d != self.d:
            raise ValueError(f"Expected dim {self.d}, got {d}")
        if k < 1 or k > n:
            raise ValueError(f"k={k} must satisfy 1 <= k <= n={n}")

        t_start = time.perf_counter()
        timings = {}
        fp32_macs = 0
        int8_macs = 0

        # Exact trivial edge cases
        if k == 1:
            mu1 = _native.compute_mean_f64(x)[None, :]
            self.centroids = np.ascontiguousarray(mu1, dtype=np.float32)
            self.assignments = np.zeros(n, dtype=np.int64)
            dt = time.perf_counter() - t_start
            self.stats = {
                "time": dt, "timings": {"total": dt},
                "fp32_macs": int(n) * int(d), "int8_macs": 0,
                "raw_macs": int(n) * int(d), "byte_weighted_ops": int(n) * int(d),
                "dist_ops": int(n) * int(d),
                "use_subspace": False, "d_low": d, "use_ivf": False, "K_c": 0, "L_ivf": 0,
                "n_splits": 0, "isa_level": _native.isa_level(),
            }
            return self.centroids, self.assignments

        if k == n:
            self.centroids = x.copy()
            self.assignments = np.arange(n, dtype=np.int64)
            dt = time.perf_counter() - t_start
            self.stats = {
                "time": dt, "timings": {"total": dt},
                "fp32_macs": 0, "int8_macs": 0, "raw_macs": 0, "byte_weighted_ops": 0,
                "dist_ops": 0,
                "use_subspace": False, "d_low": d, "use_ivf": False, "K_c": 0, "L_ivf": 0,
                "n_splits": 0, "isa_level": _native.isa_level(),
            }
            return self.centroids, self.assignments

        preset = self._resolve_preset()
        use_ivf_full, K_c_full, L_ivf_full = self._ivf_for_space(k, d, preset)
        cand_k_full = (K_c_full + int(math.ceil(k * L_ivf_full / max(1, K_c_full)))) if use_ivf_full else k

        # ---- Stage 0: Global FP64 Mean + Spectral Gate + IHCQ Quantization + Seeding ----
        t0 = time.perf_counter()
        mu = _native.compute_mean_f64(x)
        fp32_macs += int(n) * int(d)

        use_subspace = False
        d_low = d
        P = None
        cap_var = 1.0
        if preset["sub_ep"] > 0:
            use_subspace, d_low, P, cap_var, svd_macs = _compute_spectral_subspace(
                x, mu, k, preset["sub_ep"], cand_k_full, sample_size=8192,
                force_pca=self.use_pca, seed=self.seed + 3,
            )
            fp32_macs += svd_macs

        use_ivf_sub, K_c_sub, L_ivf_sub = (
            self._ivf_for_space(k, d_low, preset) if use_subspace else (False, 0, 0)
        )

        if use_subspace:
            x_sub = _native.project_subspace(x, mu, P)
            fp32_macs += int(n) * int(d) * int(d_low)
            d_sub_pad64 = ((d_low + 63) // 64) * 64
            signs_sub = _make_hadamard_signs(d_sub_pad64, self.seed + 7)
            qx_sub, sx_sub, xn_sub, _ = _native.ihcq_quantize_x(x_sub, None, signs_sub)
            fp32_macs += int(n) * int(d_sub_pad64) * 2
        else:
            x_sub = signs_sub = qx_sub = sx_sub = xn_sub = None

        d_full_pad64 = ((d + 63) // 64) * 64
        signs_full = _make_hadamard_signs(d_full_pad64, self.seed + 11)

        if not use_subspace:
            qx_full, sx_full, xn_full, _ = _native.ihcq_quantize_x(x, mu, signs_full)
            fp32_macs += int(n) * int(d_full_pad64) * 2
        else:
            qx_full = sx_full = xn_full = None

        # Seeding in starting space (x_sub if use_subspace else x)
        if self.use_init == "kmeans||":
            if use_subspace:
                c_cur, im_init, fm_init = _clipped_kmeans_parallel_init(
                    x_sub, None, qx_sub, xn_sub, sx_sub, signs_sub, k, seed=self.seed + 17
                )
            else:
                c_cur, im_init, fm_init = _clipped_kmeans_parallel_init(
                    x, mu, qx_full, xn_full, sx_full, signs_full, k, seed=self.seed + 17
                )
            int8_macs += im_init
            fp32_macs += fm_init
        else:
            rng_i = np.random.default_rng(self.seed + 17)
            ids_i = rng_i.choice(n, size=k, replace=False)
            if use_subspace:
                c_cur = np.ascontiguousarray(x_sub[ids_i], dtype=np.float32)
            else:
                c_cur = np.ascontiguousarray(x[ids_i] - mu[None, :], dtype=np.float32)

        timings["stage0_prep"] = time.perf_counter() - t0

        # EMA + Profit-Gated Asymmetric Oja Revival state
        E_sub = preset["sub_ep"] if use_subspace else 0
        E_full = preset["full_ep_after_sub"] if use_subspace else preset["full_ep_direct"]
        E_polish = preset["polish_ep"]
        total_ema_ep = E_sub + E_full

        d_start = d_low if use_subspace else d
        usage = np.full(k, _INIT_USAGE, dtype=np.float32)
        rem_cost = np.zeros(k, dtype=np.float64)
        U = np.zeros((k, d_start), dtype=np.float32)
        rng_ax = np.random.default_rng(self.seed + 29)
        axes = rng_ax.standard_normal((k, d_start)).astype(np.float32)
        axes /= np.maximum(np.linalg.norm(axes, axis=1, keepdims=True), 1e-12)
        split_stats = np.zeros((k, 5), dtype=np.float64)
        visited = np.zeros(k, dtype=np.uint8)

        min_revival_points = min(n // 4, max(n // 8, 4 * k))
        points_seen = 0
        total_splits = 0
        step = 0
        ep_counter = 0

        if total_ema_ep > 0:
            recipe = resolve_emeans_recipe(n, k, d_start, float(total_ema_ep))
            B = recipe["batch_size"]
            if use_ivf_full or use_ivf_sub:
                B = min(n, max(B, max(K_c_full, K_c_sub) * 64))
            alpha0 = recipe["alpha0"]
            steps_per_ep = (n + B - 1) // B
            total_steps = steps_per_ep * total_ema_ep
        else:
            B = min(n, 32768)
            alpha0 = 0.1
            total_steps = 1

        # ---- Stage 1: Subspace Organization + Free Full-d Conditional-Mean Lift ----
        t1 = time.perf_counter()
        if use_subspace and E_sub > 0:
            coarse_sub = coarse_sub_norms = None
            if use_ivf_sub:
                rng_g = np.random.default_rng(self.seed + 37)
                ng = min(n, max(8192, 64 * K_c_sub))
                g_idx = rng_g.choice(n, size=ng, replace=False) if ng < n else np.arange(n)
                coarse_sub, fm_g = _fast_mini_lloyd(
                    np.ascontiguousarray(x_sub[g_idx]), K_c_sub, n_iter=6, seed=self.seed + 41
                )
                coarse_sub_norms = _native.row_norms_sq(coarse_sub)
                fp32_macs += fm_g

            lift_sums = np.zeros((k, d), dtype=np.float64)
            lift_counts = np.zeros(k, dtype=np.int64)

            for s_ep in range(E_sub):
                is_last_sub = (s_ep == E_sub - 1)
                order = np.random.RandomState(_epoch_seed(self.seed, ep_counter)).permutation(n).astype(np.int64)
                ep_counter += 1
                mode_ep = 1 if use_ivf_sub else 0
                points_seen, step, sp, im, fm = _native.jmeans_v2_epoch(
                    x_sub, None, qx_sub, xn_sub, sx_sub, signs_sub,
                    order, n, B,
                    c_cur, usage, rem_cost, U, axes, split_stats, visited,
                    mode_ep, 2, True, _CHECK_UNUSED_EVERY, self.gain_margin, min_revival_points, points_seen,
                    coarse_sub, coarse_sub_norms, L_ivf_sub,
                    alpha0, step, total_steps,
                    lift_x=x if is_last_sub else None,
                    lift_mu=mu if is_last_sub else None,
                    lift_sums=lift_sums if is_last_sub else None,
                    lift_counts=lift_counts if is_last_sub else None,
                )
                total_splits += sp
                int8_macs += im
                fp32_macs += fm

            # Lift to full R^d using exact accumulated conditional means (never blind to span(P)^perp!)
            c_full = np.empty((k, d), dtype=np.float32)
            ne_l = lift_counts > 0
            c_full[ne_l] = (lift_sums[ne_l] / lift_counts[ne_l, None]).astype(np.float32)
            if not ne_l.all():
                em_l = np.flatnonzero(~ne_l)
                c_full[em_l] = (c_cur[em_l] @ P.T).astype(np.float32)
            fp32_macs += int((~ne_l).sum()) * d_low * d

            # Lift Oja state with orthogonal perturbation in span(P)^perp to escape u_perp = 0 saddle!
            U_full = np.ascontiguousarray(U @ P.T, dtype=np.float32)
            axes_base = np.ascontiguousarray(axes @ P.T, dtype=np.float32)
            g_orth = rng_ax.standard_normal((k, d)).astype(np.float32)
            # Project g_orth orthogonal to P: g_orth -= (g_orth @ P) @ P.T
            g_orth -= (g_orth @ P) @ P.T
            g_orth /= np.maximum(np.linalg.norm(g_orth, axis=1, keepdims=True), 1e-12)
            axes_full = np.ascontiguousarray(axes_base + 0.1 * g_orth, dtype=np.float32)
            axes_full /= np.maximum(np.linalg.norm(axes_full, axis=1, keepdims=True), 1e-12)
            fp32_macs += 3 * int(k) * int(d) * int(d_low)

            c_cur = c_full
            U = U_full
            axes = axes_full
            split_stats.fill(0.0)
        timings["stage1_subspace"] = time.perf_counter() - t1

        # Materialize full-d IHCQ codes if deferred (for Stage 2 & Stage 3)
        t_qfull = time.perf_counter()
        if qx_full is None and (E_full > 0 or E_polish > 0):
            qx_full, sx_full, xn_full, _ = _native.ihcq_quantize_x(x, mu, signs_full)
            fp32_macs += int(n) * int(d_full_pad64) * 2

        # Fresh full-d coarse IVF centers G in R^d (never reusing subspace coarse centers!)
        coarse_full = coarse_full_norms = None
        if use_ivf_full and (E_full > 0 or E_polish > 0):
            rng_gf = np.random.default_rng(self.seed + 53)
            ng = min(n, max(8192, 64 * K_c_full))
            g_idx = rng_gf.choice(n, size=ng, replace=False) if ng < n else np.arange(n)
            xg_c = np.ascontiguousarray(x[g_idx] - mu[None, :], dtype=np.float32)
            coarse_full, fm_gf = _fast_mini_lloyd(xg_c, K_c_full, n_iter=6, seed=self.seed + 59)
            coarse_full_norms = _native.row_norms_sq(coarse_full)
            fp32_macs += fm_gf + ng * d
        timings["stage2_full_prep"] = time.perf_counter() - t_qfull

        # ---- Stage 2: Full-d Streaming EMA + Profit-Gated Asymmetric Oja Revival ----
        t2 = time.perf_counter()
        if E_full > 0:
            mode_full = 1 if use_ivf_full else 0
            for _ in range(E_full):
                order = np.random.RandomState(_epoch_seed(self.seed, ep_counter)).permutation(n).astype(np.int64)
                ep_counter += 1
                points_seen, step, sp, im, fm = _native.jmeans_v2_epoch(
                    x, mu, qx_full, xn_full, sx_full, signs_full,
                    order, n, B,
                    c_cur, usage, rem_cost, U, axes, split_stats, visited,
                    mode_full, 2, True, _CHECK_UNUSED_EVERY, self.gain_margin, min_revival_points, points_seen,
                    coarse_full, coarse_full_norms, L_ivf_full,
                    alpha0, step, total_steps,
                )
                total_splits += sp
                int8_macs += im
                fp32_macs += fm
        timings["stage2_full_ema"] = time.perf_counter() - t2

        # ---- Stage 3: Stationary Top-R Exact-FP32 Rerank Polish ----
        t3 = time.perf_counter()
        labels = np.zeros(n, dtype=np.int64)
        if E_polish > 0:
            polish_sums = np.zeros((k, d), dtype=np.float64)
            polish_counts = np.zeros(k, dtype=np.int64)
            seq_order = np.arange(n, dtype=np.int64)
            rng_rep = np.random.default_rng(self.seed + 71)
            for p_it in range(E_polish):
                is_final_p = (p_it == E_polish - 1)
                points_seen, step, _, im, fm = _native.jmeans_v2_epoch(
                    x, mu, qx_full, xn_full, sx_full, signs_full,
                    seq_order, n, B,
                    c_cur, usage, rem_cost, U, axes, split_stats, visited,
                    2, preset["rerank_R"], False, _CHECK_UNUSED_EVERY, self.gain_margin, min_revival_points, points_seen,
                    coarse_full if use_ivf_full else None, coarse_full_norms if use_ivf_full else None, L_ivf_full,
                    alpha0, step, total_steps,
                    polish_sums=polish_sums, polish_counts=polish_counts,
                    out_labels=labels if is_final_p else None,
                )
                int8_macs += im
                fp32_macs += fm
                ne = polish_counts > 0
                c_cur[ne] = (polish_sums[ne] / polish_counts[ne, None]).astype(np.float32)
                # Revive any dead cluster before next polish pass (or split largest on final pass)
                if not ne.all():
                    em = np.flatnonzero(~ne)
                    non_em = np.flatnonzero(ne)
                    if len(non_em) > 0:
                        donors = non_em[np.argsort(-polish_counts[non_em])]
                        src = donors[np.arange(len(em)) % len(donors)]
                        eps = rng_rep.standard_normal((len(em), d)).astype(np.float32)
                        eps /= np.maximum(np.linalg.norm(eps, axis=1, keepdims=True), 1e-12)
                        scale = np.maximum(np.linalg.norm(c_cur[src], axis=1, keepdims=True) * 1e-4, 1e-5)
                        c_cur[em] = c_cur[src] + eps * scale
        timings["stage3_polish"] = time.perf_counter() - t3

        # Restore original coordinates (+mu)
        centroids_orig = np.ascontiguousarray(c_cur + mu[None, :], dtype=np.float32)
        timings["total"] = time.perf_counter() - t_start

        raw_macs = int(fp32_macs) + int(int8_macs)
        byte_weighted = int(fp32_macs) + int(int8_macs) // 4

        self.centroids = centroids_orig
        self.assignments = labels
        self.stats = {
            "time": timings["total"],
            "timings": timings,
            "fp32_macs": int(fp32_macs),
            "int8_macs": int(int8_macs),
            "raw_macs": raw_macs,
            "byte_weighted_ops": byte_weighted,
            "dist_ops": raw_macs,  # Strictly hardware-independent raw MACs!
            "use_subspace": use_subspace,
            "d_low": d_low,
            "captured_var": float(cap_var),
            "use_ivf": use_ivf_full,
            "use_ivf_sub": use_ivf_sub,
            "K_c": K_c_full,
            "L_ivf": L_ivf_full,
            "E_sub": E_sub,
            "E_full": E_full,
            "E_polish": E_polish,
            "rerank_R": preset["rerank_R"],
            "n_splits": total_splits,
            "isa_level": _native.isa_level(),
        }
        return self.centroids, self.assignments

    def assign(self, x):
        """Exact FP32 nearest-centroid assignment for new vectors (returns squared distances, labels)."""
        if self.centroids is None:
            raise RuntimeError("JMeans model has not been trained yet; call train(x) first.")
        if self.n_threads is not None:
            _native.set_num_threads(int(self.n_threads))
        x = np.ascontiguousarray(x, dtype=np.float32)
        if x.ndim != 2 or x.shape[1] != self.d:
            raise ValueError(f"Expected shape (n, {self.d}), got {x.shape}")
        # Center by centroid mean to prevent FP32 norm cancellation on shifted inputs!
        mu_c = _native.compute_mean_f64(self.centroids)
        xc = np.ascontiguousarray(x - mu_c[None, :], dtype=np.float32)
        cc = np.ascontiguousarray(self.centroids - mu_c[None, :], dtype=np.float32)
        l1, d1 = _native.exact_assign_top2(xc, cc, need_top2=False)
        return d1, l1.astype(np.int64)
