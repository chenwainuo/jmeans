"""Reviewer-2-proof GPU benchmark suite: Official Meta TorchEmeans vs JMeansGPU.

Runs on CUDA (tested on NVIDIA Tesla T4) comparing:
  - Official Meta TorchEmeans@2 (FP16, native cuBLAS Tensor Cores)
  - Official Meta TorchEmeans@5 (FP16, native cuBLAS Tensor Cores)
  - Official Meta TorchEmeans@5 (FP32 input -> BF16 native)
  - Same-Engine GPU e-means-v2-ivf@5 (FP16, using identical FixedTileGPUIVF)
  - JMeansGPU [fast, balanced, quality]

All runs use equal seeds [42, 43, 44] and 100% exact FP64 full-dataset evaluation
on both train and held-out test splits.
"""

from __future__ import annotations

import gc
import importlib
import json
import math
import os
import sys
import time

import h5py
import numpy as np
import torch

sys.path.insert(0, "/content")
import jmeans_gpu
importlib.reload(jmeans_gpu)
from jmeans_gpu import FixedTileGPUIVF, JMeansGPU, exact_eval_f64_gpu
from meta_emeans.e_means_torch import Emeans as MetaEmeans

SEEDS = [42, 43, 44]
OUT_PATH = "/content/gpu_results.json"


@torch.no_grad()
def run_emeans_ivf_gpu(x: torch.Tensor, k: int, nepochs: int = 5, seed: int = 42, nprobe: int = 10):
    """Same-engine GPU FP16 e-means-v2-ivf baseline using identical FixedTileGPUIVF."""
    device = x.device
    n, d = x.shape
    torch.cuda.synchronize(device)
    t0 = time.perf_counter()

    # Global centering & scaling only to keep FP16 safe on SIFT/huge range (same as j-means IVF)
    mu = torch.zeros(d, device=device, dtype=torch.float64)
    for i0 in range(0, n, 16384):
        mu += x[i0 : i0 + 16384].double().sum(dim=0)
    mu = (mu / float(n)).float()
    max_abs = float((x[: min(n, 4096)].float() - mu).abs().max().item())
    g_sc = max(1.0, max_abs / 128.0)
    inv_g = 1.0 / g_sc

    # Pre-cast dataset to scaled FP16 once
    xh_all = torch.empty((n, d), device=device, dtype=torch.float16)
    for i0 in range(0, n, 16384):
        i1 = min(i0 + 16384, n)
        xh_all[i0:i1] = ((x[i0:i1].float() - mu) * inv_g).half()

    g_cpu = torch.Generator(device="cpu")
    g_cpu.manual_seed(seed)
    init_idx = torch.randperm(n, generator=g_cpu)[:k].to(device)
    C = (x[init_idx].float() - mu).contiguous()
    U = torch.randn((k, d), generator=g_cpu).to(device=device, dtype=torch.float32) * 1e-4
    usage = torch.full((k,), 2.0 ** -16, device=device, dtype=torch.float32)

    B = max(4096, min(16384, max(k, 8192)))
    steps_per_epoch = max(1, (n + B - 1) // B)
    total_steps = nepochs * steps_per_epoch
    alpha0 = min(0.5, max(0.05, 0.35 * (B / max(k, 1)) ** 0.25))
    alpha_min = 0.1 * alpha0
    dead_thresh = 1e-5
    min_steps_kill = max(5, int(math.ceil(2.5 * float(k) / max(float(B), 1.0))))

    ivf = FixedTileGPUIVF(k, nprobe=nprobe, C_cap=160, Q_cap=256)
    ivf.build_coarse(C * inv_g if g_sc > 1.0 else C, seed=seed + 13)

    rem_cost = torch.zeros(k, device=device, dtype=torch.float32)
    visited = torch.zeros(k, device=device, dtype=torch.bool)
    perm = torch.randperm(n, generator=g_cpu).to(device)
    ptr = 0
    n_splits = 0

    for step in range(total_steps):
        if ptr >= n:
            perm = torch.randperm(n, generator=g_cpu).to(device)
            ptr = 0
        end = min(ptr + B, n)
        idx = perm[ptr:end]
        ptr = end
        bs = idx.shape[0]
        xb = x[idx].float() - mu

        c2 = (C * C).sum(1)
        C_s = C * inv_g if g_sc > 1.0 else C
        ivf.update_buckets(C_s.half().contiguous(), c2 * (inv_g * inv_g) if g_sc > 1.0 else c2,
                           refresh_coarse=(step > 0 and step % 10 == 0), C_f32=C_s)
        l1, l2, d1, d2 = ivf.search_top2(xh_all[idx])
        if g_sc > 1.0:
            d1 = d1 * (g_sc * g_sc)
            d2 = d2 * (g_sc * g_sc)

        frac = step / max(1, total_steps - 1)
        alpha = alpha_min + 0.5 * (alpha0 - alpha_min) * (1.0 + math.cos(math.pi * frac))

        cnt = torch.bincount(l1, minlength=k)
        active = cnt > 0
        visited |= active
        cnt_f = cnt.float()
        sums = torch.zeros_like(C).index_add_(0, l1, xb)

        w_old = (1.0 - alpha) * usage
        usage = w_old + alpha * cnt_f
        C = torch.where(
            active.unsqueeze(1),
            (w_old.unsqueeze(1) * C + alpha * sums) / usage.clamp(min=1e-12).unsqueeze(1),
            C,
        )

        res = xb - C[l1]
        u_unit = U / U.norm(dim=1, keepdim=True).clamp(min=1e-12)
        sgn = torch.where((res * u_unit[l1]).sum(dim=1) >= 0.0, 1.0, -1.0)
        U = (1.0 - alpha) * U + alpha * torch.zeros_like(U).index_add_(0, l1, res * sgn.unsqueeze(1))
        rem_cost = (1.0 - alpha) * rem_cost + alpha * torch.zeros(k, device=device).index_add_(
            0, l1, (d2 - d1).clamp_(min=0.0)
        )

        if (step + 1) % 5 == 0 and (step + 1) < total_steps and (step + 1) >= min_steps_kill:
            dead = (~visited) | (usage <= dead_thresh)
            n_dead = int(dead.sum().item())
            if n_dead > 0:
                n_rev = min(n_dead, k // 4)
                vic = torch.nonzero(dead, as_tuple=False).squeeze(1)[:n_rev]
                u_norms = U.norm(dim=1)
                don_sc = torch.where(~dead & visited, u_norms, torch.full_like(u_norms, -1.0))
                dv, don = torch.topk(don_sc, n_rev, largest=True)
                ok = dv > 0.0
                if bool(ok.any()):
                    v_s, d_s = vic[ok], don[ok]
                    u_dir = U[d_s] / U[d_s].norm(dim=1, keepdim=True).clamp(min=1e-12)
                    step_s = u_norms[d_s] / usage[d_s].clamp(min=1e-6)
                    base_c = C[d_s].clone()
                    C[d_s] = base_c + step_s.unsqueeze(1) * u_dir
                    C[v_s] = base_c - step_s.unsqueeze(1) * u_dir
                    usage[d_s] *= 0.5
                    usage[v_s] = usage[d_s]
                    U[d_s] *= 0.5
                    U[v_s] = -U[d_s]
                    visited[v_s] = True
                    n_splits += int(ok.sum().item())

    del xh_all
    C_out = (C.double() + mu.double()).float().contiguous()
    torch.cuda.synchronize(device)
    return C_out, time.perf_counter() - t0, n_splits


def load_h5(path: str, max_train: int | None = None, seed: int = 0):
    with h5py.File(path, "r") as f:
        tr = f["train"][:]
        te = f["test"][:]
    if max_train is not None and len(tr) > max_train:
        rng = np.random.default_rng(seed)
        idx = rng.choice(len(tr), size=max_train, replace=False)
        tr = tr[idx]
    return np.ascontiguousarray(tr, dtype=np.float32), np.ascontiguousarray(te, dtype=np.float32)


def make_llm_outlier(n_tr: int = 200_000, n_te: int = 10_000, d: int = 1536, n_modes: int = 512, seed: int = 123):
    rng = np.random.default_rng(seed)
    n_tot = n_tr + n_te
    # Low-rank semantic subspace (rank 128) + isotropic noise + 10x mean shift + 8 rogue 35x outlier channels
    P, _ = np.linalg.qr(rng.standard_normal((d, 128)).astype(np.float32))
    centers = rng.standard_normal((n_modes, 128)).astype(np.float32) * 1.4
    labels = rng.integers(0, n_modes, size=n_tot)
    x = (centers[labels] @ P.T) + rng.standard_normal((n_tot, d)).astype(np.float32) * 0.45
    mu_shift = rng.standard_normal(d).astype(np.float32) * 4.0
    x += mu_shift
    x[:, :8] *= 35.0
    return np.ascontiguousarray(x[:n_tr], dtype=np.float32), np.ascontiguousarray(x[n_tr:], dtype=np.float32)


def make_shifted_cone(n_tr: int = 100_000, n_te: int = 10_000, d: int = 256, n_modes: int = 256, seed: int = 77):
    rng = np.random.default_rng(seed)
    n_tot = n_tr + n_te
    centers = 500.0 + 0.25 * rng.standard_normal((n_modes, d)).astype(np.float32)
    labels = rng.integers(0, n_modes, size=n_tot)
    x = centers[labels] + 0.05 * rng.standard_normal((n_tot, d)).astype(np.float32)
    return np.ascontiguousarray(x[:n_tr], dtype=np.float32), np.ascontiguousarray(x[n_tr:], dtype=np.float32)


def summarize(runs):
    med = lambda key: float(np.median([r[key] for r in runs]))
    return {
        "time": med("time"),
        "train_mse": med("train_mse"),
        "test_mse": med("test_mse"),
        "dead_zero": int(np.median([r["dead_zero"] for r in runs])),
        "dead_max": int(max(r["dead_zero"] for r in runs)),
        "imbalance": med("imbalance"),
        "runs": runs,
    }


def warmup_gpu():
    torch.manual_seed(0)
    xw = torch.randn(4096, 256, device="cuda", dtype=torch.float32)
    JMeansGPU(256, 64, effort="fast", seed=0).train(xw)
    xw2 = torch.randn(4096, 128, device="cuda", dtype=torch.float32)
    JMeansGPU(128, 64, effort="fast", seed=0).train(xw2)
    # Also warm up IVF Triton kernels
    JMeansGPU(128, 128, effort="fast", seed=0, use_ivf=True).train(xw2)
    MetaEmeans(128, 64, nepochs=1, seed=0, assignment_backend="native").train(xw2.half())
    torch.cuda.synchronize()
    print("GPU & Triton JIT warmup complete.")


def main():
    warmup_gpu()
    results = {
        "hardware": {
            "gpu": torch.cuda.get_device_name(0),
            "cc": list(torch.cuda.get_device_capability(0)),
            "vram_gb": round(torch.cuda.get_device_properties(0).total_memory / 1e9, 2),
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
        },
        "seeds": SEEDS,
        "benchmarks": {},
    }

    specs = [
        ("GIST-500K", lambda: load_h5("/content/data/gist-960-euclidean.hdf5", max_train=500_000, seed=0), 4096, False),
        ("LLM-Outlier-200K", lambda: make_llm_outlier(200_000, 10_000, 1536, 512, 123), 2048, False),
        ("Shifted-Cone-100K", lambda: make_shifted_cone(100_000, 10_000, 256, 256, 77), 1024, False),
        ("SIFT-1M (k=16384)", lambda: load_h5("/content/data/sift-128-euclidean.hdf5"), 16384, True),
        ("GloVe-1M (k=16384)", lambda: load_h5("/content/data/glove-100-angular.hdf5"), 16384, True),
        ("SIFT-1M (k=65536)", lambda: load_h5("/content/data/sift-128-euclidean.hdf5"), 65536, True),
    ]

    for name, loader, k, include_ivf in specs:
        print(f"\n==================== {name} (k={k}) ====================", flush=True)
        xtr_np, xte_np = loader()
        n, d = xtr_np.shape
        xtr = torch.from_numpy(xtr_np).cuda()
        xte = torch.from_numpy(xte_np).cuda()
        xtr_h = xtr.half()
        print(f"Loaded on GPU: train={tuple(xtr.shape)}, test={tuple(xte.shape)}, VRAM={torch.cuda.memory_allocated()/1e9:.2f}GB", flush=True)

        bench = {"n": n, "d": d, "k": k, "n_test": int(xte.shape[0]), "methods": {}}

        # 1. Official Meta TorchEmeans (FP16 native) @2 and @5
        for ep in (2, 5):
            mname = f"MetaEmeans@{ep} (FP16)"
            runs = []
            for sd in SEEDS:
                em = MetaEmeans(d, k, nepochs=ep, seed=sd, assignment_backend="native")
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                em.train(xtr_h)
                torch.cuda.synchronize()
                dt = time.perf_counter() - t0
                ev_tr = exact_eval_f64_gpu(xtr, em.centroids)
                ev_te = exact_eval_f64_gpu(xte, em.centroids)
                runs.append({"seed": sd, "time": dt, "train_mse": ev_tr["mse"], "test_mse": ev_te["mse"],
                             "dead_zero": ev_tr["dead_zero"], "imbalance": ev_tr["imbalance"]})
            s = summarize(runs)
            bench["methods"][mname] = s
            print(f"  {mname:28s} | {s['time']:6.3f}s | tr={s['train_mse']:10.4f} | te={s['test_mse']:10.4f} | dead={s['dead_zero']}", flush=True)
        del xtr_h
        torch.cuda.empty_cache()

        # 2. Official Meta TorchEmeans (FP32 input -> BF16 native) @5
        mname = "MetaEmeans@5 (FP32-in)"
        runs = []
        for sd in SEEDS:
            em = MetaEmeans(d, k, nepochs=5, seed=sd, assignment_backend="native")
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            em.train(xtr)
            torch.cuda.synchronize()
            dt = time.perf_counter() - t0
            ev_tr = exact_eval_f64_gpu(xtr, em.centroids)
            ev_te = exact_eval_f64_gpu(xte, em.centroids)
            runs.append({"seed": sd, "time": dt, "train_mse": ev_tr["mse"], "test_mse": ev_te["mse"],
                         "dead_zero": ev_tr["dead_zero"], "imbalance": ev_tr["imbalance"]})
        s = summarize(runs)
        bench["methods"][mname] = s
        print(f"  {mname:28s} | {s['time']:6.3f}s | tr={s['train_mse']:10.4f} | te={s['test_mse']:10.4f} | dead={s['dead_zero']}", flush=True)

        # 3. Same-engine GPU e-means-v2-ivf@5 (FP16) on large-k benchmarks
        if include_ivf:
            np_ivf = 10 if k <= 16384 else 14
            mname = "e-means-ivf@5 (GPU FP16)"
            runs = []
            for sd in SEEDS:
                C_ivf, dt, nsp = run_emeans_ivf_gpu(xtr, k, nepochs=5, seed=sd, nprobe=np_ivf)
                ev_tr = exact_eval_f64_gpu(xtr, C_ivf)
                ev_te = exact_eval_f64_gpu(xte, C_ivf)
                runs.append({"seed": sd, "time": dt, "train_mse": ev_tr["mse"], "test_mse": ev_te["mse"],
                             "dead_zero": ev_tr["dead_zero"], "imbalance": ev_tr["imbalance"]})
            s = summarize(runs)
            bench["methods"][mname] = s
            print(f"  {mname:28s} | {s['time']:6.3f}s | tr={s['train_mse']:10.4f} | te={s['test_mse']:10.4f} | dead={s['dead_zero']}", flush=True)

        # 4. JMeansGPU [fast, balanced, quality]
        for eff in ("fast", "balanced", "quality"):
            mname = f"j-means v2 GPU [{eff}]"
            runs = []
            for sd in SEEDS:
                jm = JMeansGPU(d, k, effort=eff, seed=sd)
                C_jm, _ = jm.train(xtr)
                ev_tr = exact_eval_f64_gpu(xtr, C_jm)
                ev_te = exact_eval_f64_gpu(xte, C_jm)
                runs.append({"seed": sd, "time": jm.stats["time"], "train_mse": ev_tr["mse"],
                             "test_mse": ev_te["mse"], "dead_zero": ev_tr["dead_zero"],
                             "imbalance": ev_tr["imbalance"], "stats": jm.stats})
            s = summarize(runs)
            bench["methods"][mname] = s
            st = runs[0]["stats"]
            print(f"  {mname:28s} | {s['time']:6.3f}s | tr={s['train_mse']:10.4f} | te={s['test_mse']:10.4f} | dead={s['dead_zero']} | d_low={st['spectral_d_low']} int8={st['used_int8']} ivf={st['used_ivf']}", flush=True)

        results["benchmarks"][name] = bench
        with open(OUT_PATH, "w") as f:
            json.dump(results, f, indent=2)

        del xtr, xte, xtr_np, xte_np
        gc.collect()
        torch.cuda.empty_cache()

    print("\nALL GPU BENCHMARKS COMPLETE! Saved to", OUT_PATH)


if __name__ == "__main__":
    main()
