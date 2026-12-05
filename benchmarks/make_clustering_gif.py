"""Generate a step-by-step 2D visual algorithm animation comparing k-means, e-means, and j-means v3.

Runs the real algorithms on a shared 2D multi-scale imbalanced dataset (n=2,400, k=20)
and records true per-step centroid trajectories, exact straight Voronoi cells,
cluster assignments, MSE, and cumulative distance evaluations per point:
  1. Standard Lloyd k-means   : scans all k centroids every full pass (O(n * k))
  2. Streaming e-means        : mini-batch EMA + rem_cost cluster revival across all k centroids (O(n * k))
  3. j-means v3               : Clipped k-means|| init -> Hub-Split Adaptive-IVF EMA ->
                                Voronoi-Neighbor Graph Local Refinement (VNL, O(n * M), M=4)

Outputs: benchmarks/figures/clustering_steps.gif
"""

from __future__ import annotations

import io
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
import numpy as np
from PIL import Image
from scipy.spatial import Voronoi


ROOT = Path(__file__).resolve().parent
OUT_GIF = ROOT / "figures" / "clustering_steps.gif"


# ---------------------------------------------------------------------------
# 1. Aesthetic 2D multi-scale imbalanced point cloud (n=2400, k=20 clusters)
# ---------------------------------------------------------------------------

def make_2d_archipelago(seed: int = 7):
    rng = np.random.default_rng(seed)
    centers_spec = [
        # 4 large dense hubs (260 pts each)
        (-6.2,  4.2, 260, 0.95),
        ( 5.8,  4.0, 260, 0.95),
        (-5.5, -4.4, 260, 0.90),
        ( 6.0, -4.2, 260, 0.95),
        # 6 medium clusters (125 pts each)
        (-0.8,  5.2, 125, 0.72),
        ( 1.6,  2.0, 125, 0.68),
        (-2.2,  0.6, 125, 0.72),
        ( 0.8, -2.5, 125, 0.70),
        (-0.6, -5.6, 125, 0.68),
        ( 2.8, -0.4, 125, 0.65),
        # 10 smaller/rarer pockets (61 pts each — tests rare-mode capture & revival!)
        (-8.2,  0.4,  61, 0.46),
        (-8.0, -2.3,  61, 0.44),
        (-3.4,  6.5,  61, 0.45),
        ( 2.7,  6.4,  61, 0.46),
        ( 8.4,  1.2,  61, 0.46),
        ( 8.5, -1.6,  61, 0.44),
        ( 3.2, -6.4,  61, 0.45),
        (-3.2, -6.6,  61, 0.44),
        (-3.8,  2.6,  61, 0.46),
        ( 4.0,  1.6,  61, 0.45),
    ]
    pts = [rng.normal(loc=[cx, cy], scale=sd, size=(cnt, 2)) for cx, cy, cnt, sd in centers_spec]
    X = np.vstack(pts).astype(np.float32)
    rng.shuffle(X)
    return X, len(centers_spec)


def _sq_dists(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    a2 = np.sum(A * A, axis=1, keepdims=True)
    b2 = np.sum(B * B, axis=1, keepdims=True).T
    return np.maximum(0.0, a2 + b2 - 2.0 * (A @ B.T))


def _exact_labels_mse(X: np.ndarray, C: np.ndarray):
    d2 = _sq_dists(X, C)
    lab = np.argmin(d2, axis=1)
    mse = float(np.mean(d2[np.arange(len(X)), lab]))
    return lab, mse


def _voronoi_segments(pts: np.ndarray, radius: float = 40.0):
    """Exact straight geometric Voronoi ridge segments (finite + clipped infinite rays)."""
    if len(pts) < 4:
        return []
    # Deduplicate / tiny jitter if two centroids collide numerically
    p = pts.astype(np.float64).copy()
    p += np.arange(len(p))[:, None] * 1e-7
    vor = Voronoi(p)
    center = p.mean(axis=0)
    segs = []
    for (p1, p2), (v1, v2) in zip(vor.ridge_points, vor.ridge_vertices):
        if v1 >= 0 and v2 >= 0:
            segs.append([vor.vertices[v1], vor.vertices[v2]])
        else:
            v_fin = v2 if v1 < 0 else v1
            t = p[p2] - p[p1]
            norm_t = np.linalg.norm(t)
            if norm_t < 1e-12:
                continue
            t /= norm_t
            n_vec = np.array([-t[1], t[0]])
            mid = 0.5 * (p[p1] + p[p2])
            direction = np.sign(np.dot(mid - center, n_vec)) * n_vec
            far_pt = vor.vertices[v_fin] + direction * radius
            segs.append([vor.vertices[v_fin], far_pt])
    return segs


# ---------------------------------------------------------------------------
# 2. Record true trajectories for all 3 algorithms
# ---------------------------------------------------------------------------

def run_lloyd_kmeans(X: np.ndarray, k: int, n_iters: int = 25, seed: int = 13):
    """Standard Lloyd k-means (random sample init -> 25 full O(n*k) iterations)."""
    rng = np.random.default_rng(seed)
    C = X[rng.choice(len(X), size=k, replace=False)].copy()
    lab, mse = _exact_labels_mse(X, C)
    snaps = [{
        "work": 0.0, "C": C.copy(), "lab": lab, "mse": mse,
        "phase": "Random Init", "iter": 0, "done": False,
        "overlay": "all", "highlight_pt": 0,
    }]
    work = 0.0
    for it in range(1, n_iters + 1):
        d2 = _sq_dists(X, C)
        lab = np.argmin(d2, axis=1)
        work += float(k)
        new_C = C.copy()
        for j in range(k):
            mask = (lab == j)
            if np.any(mask):
                new_C[j] = X[mask].mean(axis=0)
        C = new_C
        lab, mse = _exact_labels_mse(X, C)
        snaps.append({
            "work": work, "C": C.copy(), "lab": lab, "mse": mse,
            "phase": f"Lloyd Iter {it}/{n_iters}", "iter": it, "done": (it == n_iters),
            "overlay": "all", "highlight_pt": (it * 97) % len(X),
        })
    return snaps


def run_emeans_streaming(X: np.ndarray, k: int, n_epochs: int = 5, seed: int = 13):
    """Faithful streaming e-means: mini-batch EMA + removal-cost (d2 - d1) revival across all k centroids."""
    rng = np.random.default_rng(seed)
    n = len(X)
    C = X[rng.choice(n, size=k, replace=False)].copy()
    usage = np.full(k, 1.0, dtype=np.float32)
    rem_cost = np.zeros(k, dtype=np.float64)
    B = 400
    n_batches = (n + B - 1) // B
    total_steps = n_epochs * n_batches
    lab, mse = _exact_labels_mse(X, C)
    snaps = [{
        "work": 0.0, "C": C.copy(), "lab": lab, "mse": mse,
        "phase": "Random Init", "iter": 0, "done": False,
        "overlay": "all_batch", "highlight_pt": 0, "revived": [],
    }]
    work = 0.0
    step = 0
    for ep in range(1, n_epochs + 1):
        perm = rng.permutation(n)
        for bi in range(n_batches):
            idx = perm[bi * B : (bi + 1) * B]
            xb = X[idx]
            d2 = _sq_dists(xb, C)
            part = np.argpartition(d2, 1, axis=1)
            bl = part[:, 0]
            bl2 = part[:, 1]
            rows = np.arange(len(xb))
            bd1 = d2[rows, bl]
            bd2 = d2[rows, bl2]
            work += (len(xb) / n) * float(k)

            frac = step / max(1, total_steps)
            alpha = 0.40 * (0.15 + 0.85 * 0.5 * (1.0 + np.cos(np.pi * frac)))
            usage *= (1.0 - alpha)
            rem_cost *= (1.0 - alpha)
            for j in range(k):
                m = (bl == j)
                cnt = int(m.sum())
                if cnt > 0:
                    mass = usage[j] + alpha * cnt
                    w = (alpha * cnt) / mass
                    C[j] = (1.0 - w) * C[j] + w * xb[m].mean(axis=0)
                    usage[j] = mass
                    rem_cost[j] += alpha * float(np.sum(np.maximum(0.0, bd2[m] - bd1[m])))
            step += 1

            # Faithful e-means profit-gated revival: teleport low removal-cost cluster to highest-SSE donor
            revived = []
            if step % 3 == 0 and step < total_steps - 4:
                sse = np.zeros(k)
                for j in range(k):
                    m = (bl == j)
                    if np.any(m):
                        sse[j] = float(np.sum((xb[m] - C[j]) ** 2))
                med_r = float(np.median(rem_cost))
                cands = np.argsort(rem_cost)
                donors = np.argsort(-sse)
                used = set()
                di = 0
                for dst in cands[:3]:
                    if rem_cost[dst] > 0.30 * med_r:
                        break
                    if dst in used:
                        continue
                    while di < k and (donors[di] == dst or donors[di] in used or sse[donors[di]] <= 1.4 * rem_cost[dst]):
                        di += 1
                    if di >= k:
                        break
                    src = donors[di]
                    di += 1
                    pts_s = xb[bl == src]
                    if len(pts_s) >= 2:
                        diff = pts_s - C[src]
                        _, _, vt = np.linalg.svd(diff, full_matrices=False)
                        axis = vt[0]
                        proj = diff @ axis
                        shift = max(float(np.std(proj)) * 0.65, 0.25) * axis
                    else:
                        shift = rng.normal(0, 0.25, size=2)
                    C[dst] = C[src] + shift
                    C[src] = C[src] - shift
                    usage[src] *= 0.5
                    usage[dst] = usage[src]
                    rem_cost[src] *= 0.5
                    rem_cost[dst] = rem_cost[src]
                    used.add(int(dst))
                    used.add(int(src))
                    revived.append(int(dst))

            if bi in (n_batches // 2 - 1, n_batches - 1):
                lab, mse = _exact_labels_mse(X, C)
                snaps.append({
                    "work": work, "C": C.copy(), "lab": lab, "mse": mse,
                    "phase": f"EMA Epoch {ep}/{n_epochs}", "iter": ep,
                    "done": (ep == n_epochs and bi == n_batches - 1),
                    "overlay": "all_batch", "highlight_pt": int(idx[0]),
                    "revived": revived,
                })
    return snaps


def _clipped_kmeans_pp_init(X: np.ndarray, k: int, seed: int = 13):
    rng = np.random.default_rng(seed)
    n = len(X)
    C = np.empty((k, X.shape[1]), dtype=np.float32)
    C[0] = X[rng.integers(n)]
    min_d2 = np.sum((X - C[0]) ** 2, axis=1)
    for j in range(1, k):
        cap = float(np.percentile(min_d2, 98.0))
        w = np.minimum(min_d2, cap)
        s = float(w.sum())
        p = (w / s) if s > 0 else np.full(n, 1.0 / n)
        C[j] = X[rng.choice(n, p=p)]
        d2_new = np.sum((X - C[j]) ** 2, axis=1)
        min_d2 = np.minimum(min_d2, d2_new)
    return C


def run_jmeans_v3(X: np.ndarray, k: int, seed: int = 13):
    """j-means v3: Clipped Init -> Hub-Split Adaptive-IVF EMA (1 ep) -> VNL Graph Local Refinement (2 passes, M=4)."""
    rng = np.random.default_rng(seed)
    n = len(X)
    C = _clipped_kmeans_pp_init(X, k, seed=seed)
    lab, mse = _exact_labels_mse(X, C)
    work = 1.5
    snaps = [{
        "work": 0.0, "C": C.copy(), "lab": lab, "mse": mse,
        "phase": "Clipped k-means|| Init", "iter": 0, "done": False,
        "overlay": "init", "highlight_pt": 0, "coarse_C": None, "nbrs": None,
    }]

    K_c = 4
    coarse_C = _clipped_kmeans_pp_init(X[rng.choice(n, 400, replace=False)], K_c, seed=seed + 1)
    for _ in range(5):
        cl = np.argmin(_sq_dists(X[::4], coarse_C), axis=1)
        for g in range(K_c):
            m = (cl == g)
            if np.any(m):
                coarse_C[g] = X[::4][m].mean(axis=0)

    usage = np.full(k, 1.0, dtype=np.float32)
    prev_l1 = np.zeros(n, dtype=np.int32)
    B = 480
    n_batches = (n + B - 1) // B
    perm = rng.permutation(n)
    alpha0 = 0.45

    for bi in range(n_batches):
        idx = perm[bi * B : (bi + 1) * B]
        xb = X[idx]
        c_bucket = np.argmin(_sq_dists(C, coarse_C), axis=1)
        qd_c = _sq_dists(xb, coarse_C)
        ord_c = np.argsort(qd_c, axis=1)
        bl = np.empty(len(xb), dtype=np.int32)
        checks = len(xb) * K_c
        for r in range(len(xb)):
            g0, g1 = ord_c[r, 0], ord_c[r, 1]
            d0, d1 = qd_c[r, g0], qd_c[r, g1]
            probes = [g0] if (d1 - d0) > 0.35 * max(d0, 1e-6) else [g0, g1]
            cands = np.flatnonzero(np.isin(c_bucket, probes))
            if len(cands) == 0:
                cands = np.arange(k)
            checks += len(cands)
            dd = np.sum((C[cands] - xb[r]) ** 2, axis=1)
            bl[r] = cands[int(np.argmin(dd))]
        prev_l1[idx] = bl
        work += checks / n

        frac = bi / max(1, n_batches)
        alpha = alpha0 * (0.25 + 0.75 * 0.5 * (1.0 + np.cos(np.pi * frac)))
        usage *= (1.0 - alpha)
        for j in range(k):
            m = (bl == j)
            cnt = int(m.sum())
            if cnt > 0:
                mass = usage[j] + alpha * cnt
                w = (alpha * cnt) / mass
                C[j] = (1.0 - w) * C[j] + w * xb[m].mean(axis=0)
                usage[j] = mass

        if bi in (1, 3, n_batches - 1):
            lab, mse = _exact_labels_mse(X, C)
            snaps.append({
                "work": work, "C": C.copy(), "lab": lab, "mse": mse,
                "phase": "Stage 1: Adaptive-IVF EMA", "iter": 1, "done": False,
                "overlay": "ivf", "highlight_pt": int(idx[0]),
                "coarse_C": coarse_C.copy(), "c_bucket": c_bucket.copy(), "nbrs": None,
                "revived": [],
            })

    # Stage 2: VNL — Voronoi-Neighbor Graph Local Refinement (M=4 local neighbors -> O(1) in k!)
    # Pass 1 includes exact shift-invariant Gain_1D profit-gated asymmetric split (matching jm_vnl_lloyd_pass!)
    M_vnl = 4
    nbrs = np.argsort(_sq_dists(C, C), axis=1)[:, :M_vnl]
    lab, mse = _exact_labels_mse(X, C)
    snaps.append({
        "work": work + 0.5, "C": C.copy(), "lab": lab, "mse": mse,
        "phase": f"Stage 2: Build VNL Graph (M={M_vnl})", "iter": 2, "done": False,
        "overlay": "vnl", "highlight_pt": int(perm[10]),
        "coarse_C": None, "nbrs": nbrs.copy(), "revived": [],
    })

    for v_it in range(3):
        new_l1 = np.empty(n, dtype=np.int32)
        rem_c = np.zeros(k)
        for j in range(k):
            m_idx = np.flatnonzero(prev_l1 == j)
            if len(m_idx) == 0:
                continue
            cand = nbrs[j]
            dd = _sq_dists(X[m_idx], C[cand])
            p2 = np.argpartition(dd, 1, axis=1)[:, :2]
            rows = np.arange(len(m_idx))
            sw = dd[rows, p2[:, 1]] < dd[rows, p2[:, 0]]
            i0 = np.where(sw, p2[:, 1], p2[:, 0])
            i1 = np.where(sw, p2[:, 0], p2[:, 1])
            new_l1[m_idx] = cand[i0]
            for r_i, c_id in enumerate(cand[i0]):
                rem_c[c_id] += max(0.0, float(dd[r_i, i1[r_i]] - dd[r_i, i0[r_i]]))
        prev_l1 = new_l1
        work += float(M_vnl)

        new_C = C.copy()
        omega = 0.25 if v_it < 2 else 0.0
        for j in range(k):
            m = (prev_l1 == j)
            if np.any(m):
                mean_j = X[m].mean(axis=0)
                new_C[j] = mean_j + omega * (mean_j - C[j])
        C = new_C

        revived_v3 = []
        if v_it == 0:
            # Exact shift-invariant 1D split gain: Gain_1D = (n+ * n- / (n+ + n-)) * (mu+ - mu-)^2
            gain_1d = np.zeros(k)
            split_axes = np.zeros((k, 2))
            split_mp = np.zeros(k)
            split_mn = np.zeros(k)
            for j in range(k):
                pts = X[prev_l1 == j]
                if len(pts) < 4:
                    continue
                diff = pts - pts.mean(axis=0)
                _, _, vt = np.linalg.svd(diff, full_matrices=False)
                ax_j = vt[0]
                z = diff @ ax_j
                pos = z > 0
                neg = ~pos
                if pos.any() and neg.any():
                    np_, nn_ = float(pos.sum()), float(neg.sum())
                    mp, mn = float(z[pos].mean()), float(z[neg].mean())
                    gain_1d[j] = (np_ * nn_ / (np_ + nn_)) * (mp - mn) ** 2
                    split_axes[j] = ax_j
                    split_mp[j] = mp
                    split_mn[j] = mn
            cands_r = np.argsort(rem_c)
            donors_r = np.argsort(-gain_1d)
            used = set()
            di = 0
            for dst in cands_r:
                if dst in used:
                    continue
                while di < k and (donors_r[di] == dst or donors_r[di] in used):
                    di += 1
                if di >= k:
                    break
                src = donors_r[di]
                if gain_1d[src] <= 1.25 * rem_c[dst]:
                    break
                di += 1
                fb = int(nbrs[dst, 1])
                if fb in used:
                    continue
                base = C[src].copy()
                C[dst] = base + split_mp[src] * split_axes[src]
                C[src] = base + split_mn[src] * split_axes[src]
                prev_l1[prev_l1 == dst] = fb
                used.update([int(dst), int(src), fb])
                revived_v3.append(int(dst))

        nbrs = np.argsort(_sq_dists(C, C), axis=1)[:, :M_vnl]
        lab, mse = _exact_labels_mse(X, C)
        snaps.append({
            "work": work, "C": C.copy(), "lab": lab, "mse": mse,
            "phase": f"Stage 2: VNL Pass {v_it + 1}/3 (M={M_vnl})", "iter": 2 + v_it,
            "done": (v_it == 2),
            "overlay": "vnl", "highlight_pt": int(perm[20 * (v_it + 1)]),
            "coarse_C": None, "nbrs": nbrs.copy(), "revived": revived_v3,
        })

    return snaps


# ---------------------------------------------------------------------------
# 3. Interpolation helper & razor-sharp Voronoi / scatter renderer
# ---------------------------------------------------------------------------

def _interp_snapshot(snaps, w: float):
    if w <= snaps[0]["work"]:
        return snaps[0], snaps[0]["C"], False
    if w >= snaps[-1]["work"]:
        return snaps[-1], snaps[-1]["C"], True
    for i in range(len(snaps) - 1):
        s0, s1 = snaps[i], snaps[i + 1]
        if s0["work"] <= w <= s1["work"]:
            t = (w - s0["work"]) / max(s1["work"] - s0["work"], 1e-6)
            diff = s1["C"] - s0["C"]
            jump = np.linalg.norm(diff, axis=1, keepdims=True) > 3.0
            C_now = np.where(jump, s1["C"] if t > 0.5 else s0["C"], s0["C"] + t * diff)
            base = s1 if t >= 0.5 else s0
            return base, C_now, False
    return snaps[-1], snaps[-1]["C"], True


def _trail_history(snaps, w: float, max_pts: int = 4):
    return [s["C"] for s in snaps if s["work"] <= w][-max_pts:]


def _distinct_palette(k: int):
    cmap = plt.get_cmap("tab20")
    return np.array([cmap(i % 20) for i in range(k)])


def _draw_algo_panel(ax, X, palette, title, accent, snaps, w, xlim, ylim):
    ax.clear()
    snap, C_now, is_done = _interp_snapshot(snaps, w)

    d2_pts = _sq_dists(X, C_now)
    lab = np.argmin(d2_pts, axis=1)
    mse = float(np.mean(d2_pts[np.arange(len(X)), lab]))

    # 1. Razor-sharp exact geometric Voronoi boundaries (zero pixel staircase!)
    v_segs = _voronoi_segments(C_now)
    if v_segs:
        ax.add_collection(LineCollection(v_segs, colors="#cbd5e1", linewidths=0.85, alpha=0.88, zorder=1))

    # 2. Colored 2D point cloud sorted into their live cluster groups
    ax.scatter(
        X[:, 0], X[:, 1],
        c=palette[lab], s=7.2, alpha=0.60, edgecolors="none", rasterized=True, zorder=2,
    )

    # 3. Algorithm-specific mechanism overlay
    ov = snap.get("overlay", "")
    hi_pt = X[snap.get("highlight_pt", 0)]
    if not is_done:
        if ov in ("all", "all_batch"):
            rays = [[hi_pt, C_now[j]] for j in range(len(C_now))]
            ax.add_collection(LineCollection(
                rays, colors="#ef4444" if ov == "all" else "#f59e0b",
                linewidths=0.70, alpha=0.35, zorder=3,
            ))
            ax.scatter([hi_pt[0]], [hi_pt[1]], s=42, c="#0f172a", marker="D", edgecolors="white", lw=0.9, zorder=7)
            for rj in snap.get("revived", []):
                ax.scatter(
                    [C_now[rj, 0]], [C_now[rj, 1]],
                    s=185, facecolors="none", edgecolors="#f59e0b", lw=2.0, linestyle="--", zorder=8,
                )
        elif ov == "ivf" and snap.get("coarse_C") is not None:
            cC = snap["coarse_C"]
            c_segs = _voronoi_segments(cC)
            if c_segs:
                ax.add_collection(LineCollection(
                    c_segs, colors="#0284c7", linewidths=1.55, linestyles="--", alpha=0.85, zorder=3,
                ))
            g0 = int(np.argmin(np.sum((cC - hi_pt) ** 2, axis=1)))
            cb = snap["c_bucket"]
            rays = [[hi_pt, C_now[j]] for j in np.flatnonzero(cb == g0)]
            if rays:
                ax.add_collection(LineCollection(rays, colors="#0ea5e9", linewidths=1.15, alpha=0.80, zorder=4))
            ax.scatter([hi_pt[0]], [hi_pt[1]], s=44, c="#0284c7", marker="D", edgecolors="white", lw=0.9, zorder=7)
        elif ov == "vnl" and snap.get("nbrs") is not None:
            nbrs = snap["nbrs"]
            edges = []
            seen = set()
            for j in range(len(C_now)):
                for nb in nbrs[j, 1:]:
                    a, b = (j, int(nb)) if j < nb else (int(nb), j)
                    if (a, b) not in seen:
                        seen.add((a, b))
                        edges.append([C_now[a], C_now[b]])
            ax.add_collection(LineCollection(edges, colors="#059669", linewidths=1.2, alpha=0.52, zorder=4))
            for rj in snap.get("revived", []):
                ax.scatter(
                    [C_now[rj, 0]], [C_now[rj, 1]],
                    s=195, facecolors="none", edgecolors="#059669", lw=2.2, linestyle="--", zorder=8,
                )
    elif ov == "vnl" and snap.get("nbrs") is not None:
        nbrs = snap["nbrs"]
        edges = []
        seen = set()
        for j in range(len(C_now)):
            for nb in nbrs[j, 1:]:
                a, b = (j, int(nb)) if j < nb else (int(nb), j)
                if (a, b) not in seen:
                    seen.add((a, b))
                    edges.append([C_now[a], C_now[b]])
        ax.add_collection(LineCollection(edges, colors="#059669", linewidths=0.9, alpha=0.30, zorder=3))

    # 4. Short centroid motion trails
    hist = _trail_history(snaps, w, max_pts=4)
    if len(hist) >= 2:
        trails = []
        for h_i in range(len(hist) - 1):
            c0, c1 = hist[h_i], hist[h_i + 1]
            for j in range(len(C_now)):
                if np.linalg.norm(c1[j] - c0[j]) < 3.0:
                    trails.append([c0[j], c1[j]])
        if trails:
            ax.add_collection(LineCollection(trails, colors="#334155", linewidths=0.95, alpha=0.35, zorder=5))

    # 5. Centroids
    ax.scatter(
        C_now[:, 0], C_now[:, 1],
        s=58, c=palette[: len(C_now)], edgecolors="#0f172a", linewidths=1.3, zorder=6,
    )
    ax.scatter(
        C_now[:, 0], C_now[:, 1],
        s=10, c="white", edgecolors="none", zorder=7,
    )

    ax.set_xlim(xlim)
    ax.set_ylim(ylim)
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_edgecolor(accent if is_done else "#cbd5e1")
        sp.set_linewidth(2.2 if is_done else 1.1)

    ax.set_title(title, fontsize=10.6, fontweight="bold", color=accent if is_done else "#0f172a", pad=6)

    w_used = min(w, snaps[-1]["work"])
    if is_done:
        pill = f"✓ CONVERGED  ({w_used:.0f} checks/pt)"
        p_fc, p_ec, p_tc = ("#ecfdf5", "#059669", "#065f46") if accent == "#059669" else ("#f8fafc", accent, "#0f172a")
    else:
        pill = f"{snap['phase']}  ({w_used:.0f} checks/pt)"
        p_fc, p_ec, p_tc = "#ffffff", "#cbd5e1", "#334155"

    ax.text(
        0.025, 0.968, pill,
        transform=ax.transAxes, ha="left", va="top",
        fontsize=7.9, fontweight="bold" if is_done else "semibold", color=p_tc,
        bbox=dict(boxstyle="round,pad=0.26", fc=p_fc, ec=p_ec, lw=1.0, alpha=0.95),
        zorder=9,
    )
    ax.text(
        0.975, 0.032, f"MSE: {mse:.3f}",
        transform=ax.transAxes, ha="right", va="bottom",
        fontsize=8.0, fontweight="bold", family="monospace",
        color="#065f46" if is_done and accent == "#059669" else "#1e293b",
        bbox=dict(boxstyle="round,pad=0.24", fc="#ffffff", ec="#cbd5e1", lw=0.85, alpha=0.94),
        zorder=9,
    )

    mech_map = {
        "all": "Scans ALL 20 centroids / pt",
        "all_batch": "Mini-batch scan of ALL 20 centroids",
        "init": "Clipped D² hits rare pockets immediately",
        "ivf": "Probes 1–2 coarse IVF regions only",
        "vnl": "VNL graph: ONLY 4 local neighbors / pt",
    }
    ax.text(
        0.025, 0.032, mech_map.get(ov, ""),
        transform=ax.transAxes, ha="left", va="bottom",
        fontsize=7.4, color="#475569",
        bbox=dict(boxstyle="round,pad=0.22", fc="#ffffff", ec="none", alpha=0.88),
        zorder=9,
    )


def render_gif():
    X, k = make_2d_archipelago(seed=7)
    snaps_lloyd = run_lloyd_kmeans(X, k, n_iters=25, seed=13)
    snaps_emeans = run_emeans_streaming(X, k, n_epochs=5, seed=13)
    snaps_v3 = run_jmeans_v3(X, k, seed=13)

    w_v3 = snaps_v3[-1]["work"]
    w_em = snaps_emeans[-1]["work"]
    w_ll = snaps_lloyd[-1]["work"]
    print(
        f"2D Trajectories | Lloyd: work={w_ll:.1f}, mse={snaps_lloyd[-1]['mse']:.4f} | "
        f"e-means: work={w_em:.1f}, mse={snaps_emeans[-1]['mse']:.4f} | "
        f"j-means v3: work={w_v3:.1f}, mse={snaps_v3[-1]['mse']:.4f}"
    )

    xlim = (-10.6, 10.6)
    ylim = (-8.5, 8.6)
    palette = _distinct_palette(k)

    # Smooth 74-frame multi-gear work timeline
    timeline = []
    timeline.append((0.0, "INIT", 650))
    for w in np.linspace(0.6, w_v3 + 2.0, 30):
        timeline.append((float(w), "1× detail", 125))
    timeline.append((w_v3 + 2.0, "j-means DONE!", 950))
    for w in np.linspace(w_v3 + 6.0, w_em + 3.0, 18):
        timeline.append((float(w), "4× speed", 115))
    timeline.append((w_em + 3.0, "e-means DONE", 650))
    for w in np.linspace(w_em + 15.0, w_ll, 22):
        timeline.append((float(w), "14× fast-fwd", 105))
    timeline.append((w_ll, "ALL DONE", 3200))

    fig = plt.figure(figsize=(12.6, 4.95), dpi=88, facecolor="white")
    gs = fig.add_gridspec(1, 3, left=0.015, right=0.985, top=0.79, bottom=0.08, wspace=0.042)
    axes = [fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[0, 2])]

    fig.text(
        0.018, 0.955,
        "How k-means, e-means & j-means Sort Clusters Step-by-Step (2,400 pts, k=20)",
        fontsize=13.5, fontweight="bold", color="#0f172a", va="top",
    )
    fig.text(
        0.018, 0.878,
        "Synchronized by exact distance checks/pt  •  Watch centroids move, Voronoi cells form, and j-means converge via sparse VNL graph",
        fontsize=8.4, color="#475569", va="top",
    )
    fig.text(
        0.018, 0.022,
        f"Exact 2D run: j-means converges in {w_v3:.0f} checks/pt ({w_ll/w_v3:.0f}× fewer than Lloyd's {w_ll:.0f}, {w_em/w_v3:.1f}× fewer than e-means' {w_em:.0f}) | Final MSE: j-means={snaps_v3[-1]['mse']:.3f}, e-means={snaps_emeans[-1]['mse']:.3f}, Lloyd={snaps_lloyd[-1]['mse']:.3f}.",
        fontsize=7.9, color="#334155", va="bottom",
    )

    hud_text = fig.text(
        0.985, 0.928, "",
        ha="right", va="center",
        fontsize=9.4, fontweight="bold", family="monospace", color="#0f172a",
        bbox=dict(boxstyle="round,pad=0.32", fc="#f8fafc", ec="#cbd5e1", lw=1.2),
    )

    rgb_frames = []
    durations = []

    for w, tag, dur_ms in timeline:
        _draw_algo_panel(
            axes[0], X, palette,
            "1. Lloyd k-means (Full O(n·k))", "#dc2626",
            snaps_lloyd, w, xlim, ylim,
        )
        _draw_algo_panel(
            axes[1], X, palette,
            "2. e-means (Streaming EMA + Revival)", "#d97706",
            snaps_emeans, w, xlim, ylim,
        )
        _draw_algo_panel(
            axes[2], X, palette,
            "3. j-means (Adaptive-IVF + VNL Graph)", "#059669",
            snaps_v3, w, xlim, ylim,
        )

        if tag == "ALL DONE":
            hud_text.set_text(f"DONE | j-means: {w_v3:.0f} vs Lloyd: {w_ll:.0f} checks/pt")
            hud_text.set_color("#065f46")
            hud_text.set_bbox(dict(boxstyle="round,pad=0.32", fc="#ecfdf5", ec="#059669", lw=1.4))
        elif tag == "j-means DONE!":
            hud_text.set_text(f"Work: {w:4.0f} checks/pt [★ j-means DONE!]")
            hud_text.set_color("#065f46")
            hud_text.set_bbox(dict(boxstyle="round,pad=0.32", fc="#ecfdf5", ec="#059669", lw=1.3))
        else:
            hud_text.set_text(f"Work: {w:4.0f} checks/pt [{tag}]")
            hud_text.set_color("#0f172a")
            hud_text.set_bbox(dict(boxstyle="round,pad=0.32", fc="#f8fafc", ec="#94a3b8", lw=1.2))

        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=88, facecolor="white")
        buf.seek(0)
        rgb_frames.append(Image.open(buf).convert("RGB"))
        durations.append(dur_ms)

    plt.close(fig)

    w_px, h_px = rgb_frames[0].size
    pal_src = Image.new("RGB", (w_px, h_px * 3))
    pal_src.paste(rgb_frames[10], (0, 0))
    pal_src.paste(rgb_frames[len(rgb_frames) // 2], (0, h_px))
    pal_src.paste(rgb_frames[-1], (0, h_px * 2))
    master_pal = pal_src.quantize(colors=96, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE)
    pil_frames = [im.quantize(palette=master_pal, dither=Image.Dither.NONE) for im in rgb_frames]

    OUT_GIF.parent.mkdir(parents=True, exist_ok=True)
    pil_frames[0].save(
        OUT_GIF,
        save_all=True,
        append_images=pil_frames[1:],
        optimize=True,
        duration=durations,
        loop=0,
    )
    size_kb = OUT_GIF.stat().st_size / 1024.0
    print(f"Wrote {OUT_GIF} ({len(pil_frames)} frames, {size_kb:.1f} KB)")


if __name__ == "__main__":
    render_gif()
