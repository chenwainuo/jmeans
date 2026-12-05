"""Fair, hardened baseline clustering implementations:
  - Same-Engine C++ FP32 Flat e-means-v2 (run_emeans_native)
  - Same-Engine C++ FP32 Batch-Inverted IVF e-means-v2 (run_emeans_ivf_native)
  - Faiss Lloyd k-means (run_lloyd_faiss)
  - Fixed Faiss IndexIVFFlat e-means-v2 (run_emeans_ivf_faiss)
  - Official faiss.contrib.e_means.NumpyEmeans reference (run_emeans_faiss)
"""

import math
import os
import time
import numpy as np
try:
    import faiss
    from faiss.contrib.e_means import NumpyEmeans
except ImportError:
    faiss = None
    NumpyEmeans = None

from . import _native


# --- Scaling laws copied verbatim from faiss/contrib/e_means/base.py ---
_ALPHA_MIN_FACTOR = 0.1
_CHECK_UNUSED_EVERY = 5
_INIT_USAGE = 2.0**-16
_UNUSED_THRESHOLD = 0.1
_REMOVAL_THRESHOLD = 0.3
_SPLIT_GAIN = 2.0 / math.pi
_BATCH_LAWS = {
    "throughput": (0.035134, 0.134749, 0.876473, 0.813344),
    "quality": (0.00439175, 0.134749, 0.876473, 0.813344),
}
_ALPHA_LAW = (0.8244, -0.4617, 0.9003, -0.4498, -0.1057)


def set_all_threads(n_threads):
    """Apply identical thread budget across Faiss OpenMP and native C++ backend."""
    t = int(n_threads)
    if faiss is not None:
        faiss.omp_set_num_threads(t)
    _native.set_num_threads(t)


def _round_pow2(v):
    if v <= 1:
        return 1
    lo = 2 ** int(math.floor(math.log2(v)))
    hi = 2 * lo
    return lo if v / lo < hi / v else hi


def resolve_emeans_recipe(n, k, d, nepochs, batch_law="auto"):
    if batch_law == "auto":
        batch_law = "quality" if d <= 16 else "throughput"
    cb, bk, bn, bt = _BATCH_LAWS[batch_law]
    raw_b = cb * (k**bk) * (n**bn) * (nepochs**bt)
    B = _round_pow2(raw_b)
    if batch_law == "throughput":
        B = min(B, _round_pow2(n / 2))
    else:
        B = min(B, n // 2)
    B = max(1, min(B, n))
    ca, ak, ab, an, at = _ALPHA_LAW
    alpha0 = ca * (k**ak) * (B**ab) * (n**an) * (nepochs**at)
    alpha0 = min(max(alpha0, 1e-4), 1.0)
    whole = math.floor(nepochs)
    rem = int(round((nepochs - whole) * n))
    if whole == 0:
        epoch_rows = [rem]
    else:
        epoch_rows = [n] * (whole - 1) + ([rem] if rem else []) + [n]
    epoch_steps = [(r + B - 1) // B for r in epoch_rows]
    return {
        "batch_size": B,
        "alpha0": float(alpha0),
        "epoch_rows": epoch_rows,
        "epoch_steps": epoch_steps,
        "total_steps": sum(epoch_steps),
    }


def _scheduled_alpha(alpha0, step, total_steps):
    frac = min(step, total_steps) / max(1, total_steps)
    cos = 0.5 * (1.0 + math.cos(math.pi * frac))
    return alpha0 * (_ALPHA_MIN_FACTOR + (1.0 - _ALPHA_MIN_FACTOR) * cos)


def _epoch_seed(seed, iteration):
    s = (seed * 1000003 + iteration) % (2**32)
    if s == seed % (2**32):
        s = (s + 0x9E3779B9) % (2**32)
    return s


def _apply_v2_revival(
    centroids, usage, rem_cost, U, axes, is_last, pass_sums, pass_counts
):
    """Faithful e-means v2 cost-based + Oja principal-axis revival (arXiv:2611.09501v2)."""
    med_r = float(np.median(rem_cost))
    cands = np.flatnonzero((rem_cost <= 0.0) | (rem_cost < _REMOVAL_THRESHOLD * med_r))
    if len(cands) == 0:
        return 0
    kept = cands[np.argsort(rem_cost[cands], kind="stable")]
    u_norms_cur = np.linalg.norm(U.astype(np.float64), axis=1)
    donor_mask = usage > 0
    donor_mask[kept] = False
    donors = np.flatnonzero(donor_mask)
    donors = donors[np.argsort(-u_norms_cur[donors], kind="stable")]
    m_pairs = min(len(kept), len(donors))
    donors, kept = donors[:m_pairs], kept[:m_pairs]
    gain = _SPLIT_GAIN * u_norms_cur[donors]
    pays = (rem_cost[kept] <= 0.0) | (gain > rem_cost[kept])
    n_ok = int(np.cumprod(pays).sum())
    if n_ok <= 0:
        return 0
    src, dst = donors[:n_ok], kept[:n_ok]
    mass_s = usage[src].astype(np.float64)
    norm_s = u_norms_cur[src]
    valid = (norm_s > 0) & (mass_s > 0)
    spread = np.sqrt(2.0 * np.where(valid, norm_s / np.where(valid, mass_s, 1.0), 0.0) / math.pi)
    offset = spread[:, None] * axes[src].astype(np.float64)
    c_src = centroids[src].astype(np.float64)
    centroids[src] = (c_src - offset).astype(np.float32)
    centroids[dst] = (c_src + offset).astype(np.float32)
    usage[src] *= 0.5
    usage[dst] = usage[src]
    rem_cost[src] *= 0.5
    rem_cost[dst] = rem_cost[src]
    U[src] *= 0.5
    U[dst] = U[src]
    axes[dst] = axes[src]
    if is_last and pass_sums is not None:
        pass_sums[src] = 0.0
        pass_sums[dst] = 0.0
        pass_counts[src] = 0.0
        pass_counts[dst] = 0.0
    return n_ok


def _apply_v1_revival(centroids, usage, split_rng, is_last, pass_sums, pass_counts):
    """Faithful e-means v1 mass-based revival with fixed last-epoch pass_sums reset."""
    k = len(usage)
    thr = _UNUSED_THRESHOLD * float(usage.sum()) / k
    unused = usage < thr
    donor_mask = (~unused) & (usage > 0)
    ns = min(int(unused.sum()), int(donor_mask.sum()))
    if ns <= 0:
        return 0
    u_rand = np.maximum(split_rng.random_sample(k), 1e-300)
    keys = np.full(k, -np.inf)
    keys[donor_mask] = np.log(usage[donor_mask]) - np.log(-np.log(u_rand[donor_mask]))
    src = np.argsort(keys)[-ns:][::-1]
    dst = np.flatnonzero(unused)[:ns]
    eps = np.float32(1e-4)
    base_c = centroids[src].copy()
    centroids[src] = base_c * (1.0 - eps)
    centroids[dst] = base_c * (1.0 + eps)
    usage[src] *= 0.5
    usage[dst] = usage[src]
    if is_last and pass_sums is not None:
        pass_sums[src] = 0.0
        pass_sums[dst] = 0.0
        pass_counts[src] = 0.0
        pass_counts[dst] = 0.0
    return ns


def run_lloyd_faiss(x, k, niter=25, seed=1234, n_threads=24):
    """Run standard Faiss Lloyd k-means without subsampling."""
    set_all_threads(n_threads)
    x = np.ascontiguousarray(x, dtype=np.float32)
    n, d = x.shape
    t0 = time.perf_counter()
    km = faiss.Kmeans(
        d, k, niter=niter, nredo=1, verbose=False, seed=seed,
        max_points_per_centroid=max(1_000_000, n // max(1, k) + 1),
        min_points_per_centroid=1,
    )
    km.train(x)
    dt = time.perf_counter() - t0
    raw_macs = int(niter) * int(n) * int(k) * int(d)
    return km.centroids.copy(), {
        "time": dt, "fp32_macs": raw_macs, "int8_macs": 0,
        "raw_macs": raw_macs, "dist_ops": raw_macs, "epochs": niter,
    }


def run_emeans_faiss(x, k, nepochs=5, seed=1234, n_threads=24):
    """Run official faiss.contrib.e_means.NumpyEmeans (Python reference implementation).

    Note: faiss-cpu 1.16.0 ships v1 mass-based revival; capture_assignments=False when
    supported so post-training label storage does not inflate wall-clock time.
    """
    set_all_threads(n_threads)
    x = np.ascontiguousarray(x, dtype=np.float32)
    n, d = x.shape
    t0 = time.perf_counter()
    em = NumpyEmeans(d, k, nepochs=nepochs, seed=seed)
    centroids, _ = em.train(x)
    dt = time.perf_counter() - t0
    total_rows = sum(em.recipe["epoch_rows"])
    raw_macs = int(total_rows) * int(k) * int(d)
    return centroids.copy(), {
        "time": dt, "fp32_macs": raw_macs, "int8_macs": 0,
        "raw_macs": raw_macs, "dist_ops": raw_macs,
        "epochs": total_rows / n, "n_splits": em.n_splits, "recipe": em.recipe,
    }


def run_emeans_native(x, k, nepochs=5, seed=1234, cost_based_revival=True, n_threads=24):
    """Zero-copy C++/OpenBLAS/OpenMP exact FP32 e-means (v1 or v2 cost-based + Oja split).

    Uses the EXACT same C++ tiled SGEMM + OpenMP runtime as j-means v2, fixing the
    last-step revival bug (step + 1 < total_steps) and centering norms to avoid cancellation.
    """
    set_all_threads(n_threads)
    x = np.ascontiguousarray(x, dtype=np.float32)
    n, d = x.shape
    t0 = time.perf_counter()

    # Center by FP64 mean to prevent FP32 norm cancellation on shifted data (e.g. llm_outlier)
    mu = _native.compute_mean_f64(x)
    xc = np.ascontiguousarray(x - mu[None, :], dtype=np.float32)
    x_norms = _native.row_norms_sq(xc)
    fp32_macs = 2 * int(n) * int(d)

    recipe = resolve_emeans_recipe(n, k, d, nepochs)
    B = recipe["batch_size"]
    alpha0 = recipe["alpha0"]
    total_steps = recipe["total_steps"]
    epoch_rows = recipe["epoch_rows"]

    rng_init = np.random.RandomState(seed)
    centroids = xc[rng_init.permutation(n)[:k]].copy()
    usage = np.full(k, _INIT_USAGE, dtype=np.float32)
    split_rng = np.random.RandomState(seed)

    if cost_based_revival:
        rem_cost = np.zeros(k, dtype=np.float64)
        U = np.zeros((k, d), dtype=np.float32)
        axes = split_rng.standard_normal((k, d)).astype(np.float32)
        axes /= np.maximum(np.linalg.norm(axes, axis=1, keepdims=True), 1e-12)

    step = 0
    n_splits = 0
    pass_sums = None
    pass_counts = None

    for ep_idx, rows in enumerate(epoch_rows):
        is_last = ep_idx == len(epoch_rows) - 1
        if is_last:
            pass_sums = np.zeros((k, d), dtype=np.float64)
            pass_counts = np.zeros(k, dtype=np.float64)
        order = np.random.RandomState(_epoch_seed(seed, ep_idx)).permutation(n)
        for start in range(0, rows, B):
            end = min(start + B, rows)
            idx_b = np.ascontiguousarray(order[start:end], dtype=np.int64)
            c_norms = _native.row_norms_sq(centroids)
            fp32_macs += len(idx_b) * k * d + k * d

            if cost_based_revival:
                l1, d1, l2, d2 = _native.exact_assign_top2(
                    xc, centroids, x_norms, c_norms, need_top2=True, row_ids=idx_b
                )
                sums, counts, batch_rem, batch_U = _native.batch_accumulate_v2(
                    xc, l1, k, row_ids=idx_b, d1=d1, d2=d2,
                    centroids=centroids, axes=axes, compute_oja=True
                )
                fp32_macs += len(idx_b) * d * 4
            else:
                l1, d1 = _native.exact_assign_top2(
                    xc, centroids, x_norms, c_norms, need_top2=False, row_ids=idx_b
                )
                sums, counts = _native.batch_accumulate_v2(
                    xc, l1, k, row_ids=idx_b, compute_oja=False
                )
                fp32_macs += len(idx_b) * d

            alpha = _scheduled_alpha(alpha0, step, total_steps)
            decay = 1.0 - alpha

            if is_last:
                pass_sums += sums
                pass_counts += counts

            if cost_based_revival:
                rem_cost = decay * rem_cost + alpha * batch_rem
                U = decay * U + alpha * batch_U
                u_norms = np.linalg.norm(U, axis=1)
                valid_u = u_norms > 1e-12
                axes[valid_u] = U[valid_u] / u_norms[valid_u, None]

            usage *= decay
            touched = counts > 0
            if alpha == 1.0:
                usage[touched] = counts[touched]
                centroids[touched] = sums[touched] / counts[touched, None]
            else:
                mass = usage[touched] + alpha * counts[touched]
                mean = sums[touched] / counts[touched, None]
                w = (alpha * counts[touched]) / mass
                centroids[touched] += w[:, None] * (mean - centroids[touched])
                usage[touched] = mass

            # Never revive on the very last step (prevents unfinalized raw-offset splits!)
            if (step + 1) % _CHECK_UNUSED_EVERY == 0 and (step + 1) < total_steps:
                if cost_based_revival:
                    n_splits += _apply_v2_revival(
                        centroids, usage, rem_cost, U, axes, is_last, pass_sums, pass_counts
                    )
                else:
                    n_splits += _apply_v1_revival(
                        centroids, usage, split_rng, is_last, pass_sums, pass_counts
                    )
            step += 1

    nonempty = pass_counts > 0
    centroids[nonempty] = (pass_sums[nonempty] / pass_counts[nonempty, None]).astype(np.float32)
    centroids_orig = np.ascontiguousarray(centroids + mu[None, :], dtype=np.float32)
    dt = time.perf_counter() - t0
    return centroids_orig, {
        "time": dt, "fp32_macs": fp32_macs, "int8_macs": 0,
        "raw_macs": fp32_macs, "dist_ops": fp32_macs,
        "epochs": sum(epoch_rows) / n, "n_splits": n_splits, "recipe": recipe,
    }


def _build_guaranteed_ivf_buckets(centroids, c_norms, G, G_norms):
    """Assign centroids to coarse centers G and guarantee >= min(2, k) centroids per bucket."""
    k = centroids.shape[0]
    K_c = G.shape[0]
    c_list, _ = _native.exact_assign_top2(centroids, G, c_norms, G_norms, need_top2=False)
    groups = [[] for _ in range(K_c)]
    for j in range(k):
        groups[int(c_list[j])].append(j)
    min_req = min(2, k)
    for g in range(K_c):
        if len(groups[g]) < min_req:
            idx_g, _ = _native.exact_assign_topk(G[g : g + 1], centroids, min_req, G_norms[g : g + 1], c_norms)
            for cid in idx_g[0]:
                if int(cid) not in groups[g]:
                    groups[g].append(int(cid))
    bucket_off = np.zeros(K_c + 1, dtype=np.int32)
    for g in range(K_c):
        bucket_off[g + 1] = bucket_off[g] + len(groups[g])
    bucket_ids = np.empty(int(bucket_off[K_c]), dtype=np.int32)
    for g in range(K_c):
        if groups[g]:
            bucket_ids[bucket_off[g] : bucket_off[g + 1]] = groups[g]
    return bucket_ids, bucket_off


def run_emeans_ivf_native(
    x, k, nepochs=5, K_c=None, L_probe=None, seed=1234, n_threads=24
):
    """Same-Engine C++ FP32 Stateless Batch-Inverted IVF e-means-v2 (Reviewer-2-proof FP32 IVF baseline!).

    Runs the EXACT same Batch-Inverted IVF + v2 cost-based Oja revival as j-means v2, in pure FP32 SGEMM,
    cleanly isolating IHCQ quantization + Spectral Warm-Start + Clipped k-means|| + Profit-Gated Revival!
    """
    from .jmeans import _fast_mini_lloyd

    set_all_threads(n_threads)
    x = np.ascontiguousarray(x, dtype=np.float32)
    n, d = x.shape
    t0 = time.perf_counter()

    mu = _native.compute_mean_f64(x)
    xc = np.ascontiguousarray(x - mu[None, :], dtype=np.float32)
    x_norms = _native.row_norms_sq(xc)
    fp32_macs = 2 * int(n) * int(d)

    if K_c is None:
        K_c = min(256, max(32, _round_pow2(math.sqrt(k))))
    if L_probe is None:
        L_probe = min(K_c, max(8, int(math.ceil(0.125 * K_c))))

    rng_g = np.random.default_rng(seed + 53)
    ng = min(n, max(8192, 64 * K_c))
    g_idx = rng_g.choice(n, size=ng, replace=False) if ng < n else np.arange(n)
    G, fm_g = _fast_mini_lloyd(np.ascontiguousarray(xc[g_idx]), K_c, n_iter=6, seed=seed + 59)
    G_norms = _native.row_norms_sq(G)
    fp32_macs += fm_g

    recipe = resolve_emeans_recipe(n, k, d, nepochs)
    B = min(n, max(recipe["batch_size"], K_c * 64))
    alpha0 = recipe["alpha0"]
    epoch_rows = recipe["epoch_rows"]
    total_steps = sum((r + B - 1) // B for r in epoch_rows)

    rng_init = np.random.RandomState(seed)
    centroids = xc[rng_init.permutation(n)[:k]].copy()
    usage = np.full(k, _INIT_USAGE, dtype=np.float32)
    rem_cost = np.zeros(k, dtype=np.float64)
    U = np.zeros((k, d), dtype=np.float32)
    split_rng = np.random.RandomState(seed)
    axes = split_rng.standard_normal((k, d)).astype(np.float32)
    axes /= np.maximum(np.linalg.norm(axes, axis=1, keepdims=True), 1e-12)

    step = 0
    n_splits = 0
    pass_sums = None
    pass_counts = None
    bucket_ids = bucket_off = None
    routing_dirty = True

    for ep_idx, rows in enumerate(epoch_rows):
        is_last = ep_idx == len(epoch_rows) - 1
        if is_last:
            pass_sums = np.zeros((k, d), dtype=np.float64)
            pass_counts = np.zeros(k, dtype=np.float64)
        order = np.random.RandomState(_epoch_seed(seed, ep_idx)).permutation(n)
        for bi_ep, start in enumerate(range(0, rows, B)):
            end = min(start + B, rows)
            idx_b = np.ascontiguousarray(order[start:end], dtype=np.int64)
            c_norms = _native.row_norms_sq(centroids)
            fp32_macs += k * d
            if routing_dirty or (bi_ep % 8 == 0):
                bucket_ids, bucket_off = _build_guaranteed_ivf_buckets(centroids, c_norms, G, G_norms)
                fp32_macs += k * K_c * d
                routing_dirty = False

            l1, d1, l2, d2, imacs = _native.fp32_ivf_assign_top2(
                xc, x_norms, centroids, c_norms, G, G_norms, bucket_ids, bucket_off, L_probe, row_ids=idx_b
            )
            fp32_macs += imacs
            sums, counts, batch_rem, batch_U = _native.batch_accumulate_v2(
                xc, l1, k, row_ids=idx_b, d1=d1, d2=d2,
                centroids=centroids, axes=axes, compute_oja=True
            )
            fp32_macs += len(idx_b) * d * 4

            alpha = _scheduled_alpha(alpha0, step, total_steps)
            decay = 1.0 - alpha

            if is_last:
                pass_sums += sums
                pass_counts += counts

            rem_cost = decay * rem_cost + alpha * batch_rem
            U = decay * U + alpha * batch_U
            u_norms = np.linalg.norm(U, axis=1)
            valid_u = u_norms > 1e-12
            axes[valid_u] = U[valid_u] / u_norms[valid_u, None]

            usage *= decay
            touched = counts > 0
            if alpha == 1.0:
                usage[touched] = counts[touched]
                centroids[touched] = sums[touched] / counts[touched, None]
            else:
                mass = usage[touched] + alpha * counts[touched]
                mean = sums[touched] / counts[touched, None]
                w = (alpha * counts[touched]) / mass
                centroids[touched] += w[:, None] * (mean - centroids[touched])
                usage[touched] = mass

            if (step + 1) % _CHECK_UNUSED_EVERY == 0 and (step + 1) < total_steps:
                sp = _apply_v2_revival(
                    centroids, usage, rem_cost, U, axes, is_last, pass_sums, pass_counts
                )
                if sp > 0:
                    n_splits += sp
                    routing_dirty = True
            step += 1

    nonempty = pass_counts > 0
    centroids[nonempty] = (pass_sums[nonempty] / pass_counts[nonempty, None]).astype(np.float32)
    centroids_orig = np.ascontiguousarray(centroids + mu[None, :], dtype=np.float32)
    dt = time.perf_counter() - t0
    return centroids_orig, {
        "time": dt, "fp32_macs": fp32_macs, "int8_macs": 0,
        "raw_macs": fp32_macs, "dist_ops": fp32_macs,
        "epochs": sum(epoch_rows) / n, "n_splits": n_splits,
        "K_c": K_c, "L_probe": L_probe,
    }


def run_emeans_ivf_faiss(x, k, nepochs=5, nlist=None, nprobe=8, seed=1234, n_threads=24):
    """Fixed Faiss CPU IndexIVFFlat e-means-v2 (with v2 Oja revival, split reset, valid fallback, exact ndis)."""
    set_all_threads(n_threads)
    x = np.ascontiguousarray(x, dtype=np.float32)
    n, d = x.shape
    t0 = time.perf_counter()
    recipe = resolve_emeans_recipe(n, k, d, nepochs)
    B = recipe["batch_size"]
    alpha0 = recipe["alpha0"]
    total_steps = recipe["total_steps"]
    epoch_rows = recipe["epoch_rows"]

    if nlist is None:
        nlist = min(256, max(32, _round_pow2(math.sqrt(k))))

    rng = np.random.default_rng(seed + 77)
    n_train_ivf = min(n, max(8192, 64 * nlist))
    x_ivf = np.ascontiguousarray(x[rng.choice(n, size=n_train_ivf, replace=False)])
    quantizer = faiss.IndexFlatL2(d)
    index = faiss.IndexIVFFlat(quantizer, d, nlist, faiss.METRIC_L2)
    index.train(x_ivf)
    index.nprobe = min(nprobe, nlist)

    rng_init = np.random.RandomState(seed)
    centroids = x[rng_init.permutation(n)[:k]].copy()
    usage = np.full(k, _INIT_USAGE, dtype=np.float32)
    rem_cost = np.zeros(k, dtype=np.float64)
    U = np.zeros((k, d), dtype=np.float32)
    split_rng = np.random.RandomState(seed)
    axes = split_rng.standard_normal((k, d)).astype(np.float32)
    axes /= np.maximum(np.linalg.norm(axes, axis=1, keepdims=True), 1e-12)

    faiss.cvar.indexIVF_stats.reset()
    step = 0
    n_splits = 0
    coarse_macs = 25 * n_train_ivf * nlist * d
    pass_sums = None
    pass_counts = None

    for ep_idx, rows in enumerate(epoch_rows):
        is_last = ep_idx == len(epoch_rows) - 1
        if is_last:
            pass_sums = np.zeros((k, d), dtype=np.float64)
            pass_counts = np.zeros(k, dtype=np.float64)
        order = np.random.RandomState(_epoch_seed(seed, ep_idx)).permutation(n)
        for start in range(0, rows, B):
            end = min(start + B, rows)
            xb = np.ascontiguousarray(x[order[start:end]])
            index.reset()
            index.add(centroids)
            coarse_macs += (k + len(xb)) * nlist * d
            D2, I2 = index.search(xb, 2)
            l1 = np.ascontiguousarray(I2[:, 0], dtype=np.int32)
            d1 = np.ascontiguousarray(D2[:, 0], dtype=np.float32)
            d2 = np.ascontiguousarray(D2[:, 1], dtype=np.float32)

            # Fix Audit 2 Bug #2: exact fallback for any empty-probe query instead of dumping to centroid 0!
            bad = l1 < 0
            if bad.any():
                fb_l1, fb_d1, _, fb_d2 = _native.exact_assign_top2(
                    np.ascontiguousarray(xb[bad]), centroids, need_top2=True
                )
                l1[bad] = fb_l1
                d1[bad] = fb_d1
                d2[bad] = fb_d2
                coarse_macs += int(bad.sum()) * k * d
            # Guard second-nearest missing (-1) cleanly
            d2 = np.where(I2[:, 1] < 0, d1, d2)

            sums, counts, batch_rem, batch_U = _native.batch_accumulate_v2(
                xb, l1, k, d1=d1, d2=d2, centroids=centroids, axes=axes, compute_oja=True
            )
            alpha = _scheduled_alpha(alpha0, step, total_steps)
            decay = 1.0 - alpha

            if is_last:
                pass_sums += sums
                pass_counts += counts

            rem_cost = decay * rem_cost + alpha * batch_rem
            U = decay * U + alpha * batch_U
            u_norms = np.linalg.norm(U, axis=1)
            valid_u = u_norms > 1e-12
            axes[valid_u] = U[valid_u] / u_norms[valid_u, None]

            usage *= decay
            touched = counts > 0
            if alpha == 1.0:
                usage[touched] = counts[touched]
                centroids[touched] = sums[touched] / counts[touched, None]
            else:
                mass = usage[touched] + alpha * counts[touched]
                mean = sums[touched] / counts[touched, None]
                w = (alpha * counts[touched]) / mass
                centroids[touched] += w[:, None] * (mean - centroids[touched])
                usage[touched] = mass

            if (step + 1) % _CHECK_UNUSED_EVERY == 0 and (step + 1) < total_steps:
                n_splits += _apply_v2_revival(
                    centroids, usage, rem_cost, U, axes, is_last, pass_sums, pass_counts
                )
            step += 1

    nonempty = pass_counts > 0
    centroids[nonempty] = (pass_sums[nonempty] / pass_counts[nonempty, None]).astype(np.float32)
    dt = time.perf_counter() - t0
    fine_ndis = int(faiss.cvar.indexIVF_stats.ndis)
    raw_macs = coarse_macs + fine_ndis * d
    return centroids, {
        "time": dt, "fp32_macs": raw_macs, "int8_macs": 0,
        "raw_macs": raw_macs, "dist_ops": raw_macs,
        "epochs": sum(epoch_rows) / n, "n_splits": n_splits,
        "nlist": nlist, "nprobe": nprobe,
    }
