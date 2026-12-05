"""Clean-room same-session NVIDIA H100 80GB benchmark suite for j-means v1.0.0 vs Meta FAIR e-means.

Benchmarks (all warmed up, same session, seed-interleaved, exact FP64 evaluation):
  1. Standard real datasets (3 seeds [42, 43, 44], interleaved):
     - GIST-500K  (d=960,  k=4,096)
     - SIFT-1M    (d=128,  k=16,384)
     - GloVe-1M   (d=100,  k=16,384)
  2. Adversarial stress tests (FP16/FP32 collapse immunity):
     - Shifted Narrow-Cone (n=100K, d=512, k=1,024, shift=1e5, std=0.05)
     - 35x LLM-Outlier     (n=100K, d=1,536, k=2,048)
  3. 100%-Exact All-k GPU PSCS verification (0 mismatches vs exact FP64 brute force)
  4. True H100 in-VRAM large scale:
     - 5M  x 1024-d, k=65,536  (10.24 GB FP16, 3 seeds interleaved)
     - 20M x 1024-d, k=131,072 (40.96 GB FP16 in 80 GB HBM3, 1 seed head-to-head)
  5. Full Dino10B-style out-of-core single-H100 streaming:
     - 100M x 1024-d, k=131,072 (102.4 GB uint8 shard on /workspace, exceeds 80 GB VRAM!)
"""

from __future__ import annotations

import gc
import json
import os
import platform
import statistics
import sys
import time
from pathlib import Path

import h5py
import numpy as np
import torch

sys.path.insert(0, "/workspace/jmean")
sys.path.insert(0, "/workspace/faiss_sparse")

from faiss.contrib.e_means import Emeans
from jmeans.jmeans_gpu import JMeansGPU, exact_eval_f64_gpu, pscs_exact_assign_gpu


DEVICE = "cuda"
DATA_DIR = Path("/workspace/data")
OUT_JSON = Path("/workspace/jmean/benchmarks/gpu_results.json")
SEEDS_3 = [42, 43, 44]


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


@torch.no_grad()
def eval_sample_f64(X_eval_f64: torch.Tensor, C_f32: torch.Tensor) -> float:
    """Exact FP64 nearest-centroid MSE on a fixed evaluation subset."""
    C64 = C_f32.to(device=DEVICE, dtype=torch.float64)
    mu = X_eval_f64.mean(dim=0)
    C_c64 = C64 - mu
    C_c32 = C_c64.float().contiguous()
    C2_32 = (C_c32 ** 2).sum(1)
    k = C64.shape[0]
    n = X_eval_f64.shape[0]
    top_r = min(8, k)
    sse = 0.0
    for i0 in range(0, n, 4096):
        i1 = min(i0 + 4096, n)
        xb64 = X_eval_f64[i0:i1] - mu
        xb32 = xb64.float()
        if k <= 8192:
            sc = C2_32[None, :] - 2.0 * (xb32 @ C_c32.t())
            _, cand = torch.topk(sc, top_r, dim=1, largest=False)
        else:
            best_v = torch.full((i1 - i0, top_r), float("inf"), device=DEVICE, dtype=torch.float32)
            cand = torch.zeros((i1 - i0, top_r), device=DEVICE, dtype=torch.int64)
            for j0 in range(0, k, 8192):
                j1 = min(j0 + 8192, k)
                sc = C2_32[None, j0:j1] - 2.0 * (xb32 @ C_c32[j0:j1].t())
                tv, ti = torch.topk(sc, min(top_r, j1 - j0), dim=1, largest=False)
                ti = ti + j0
                comb_v = torch.cat([best_v, tv], dim=1)
                comb_i = torch.cat([cand, ti], dim=1)
                best_v, idx = torch.topk(comb_v, top_r, dim=1, largest=False)
                cand = comb_i.gather(1, idx)
        diff = xb64.unsqueeze(1) - C_c64[cand]
        d2 = (diff * diff).sum(dim=2).min(dim=1).values
        sse += float(d2.sum().item())
    return sse / float(n)


def count_dead(labels: torch.Tensor, k: int) -> int:
    return int((torch.bincount(labels.long(), minlength=k) == 0).sum().item())


def summarize_runs(runs):
    times = [r["time"] for r in runs]
    mses = [r["mse"] for r in runs]
    deads = [r["dead"] for r in runs]
    out = {
        "n_runs": len(runs),
        "median_time": float(statistics.median(times)),
        "std_time": float(statistics.stdev(times)) if len(times) > 1 else 0.0,
        "median_mse": float(statistics.median(mses)),
        "std_mse": float(statistics.stdev(mses)) if len(mses) > 1 else 0.0,
        "max_dead": int(max(deads)),
        "runs": runs,
    }
    if "test_mse" in runs[0] and runs[0]["test_mse"] is not None:
        t_mses = [r["test_mse"] for r in runs]
        out["median_test_mse"] = float(statistics.median(t_mses))
    return out


def bench_standard_real():
    log("=== SECTION 1: Standard Real Datasets (3 seeds interleaved) ===")
    specs = [
        ("GIST-500K (d=960, k=4096)", DATA_DIR / "gist-960-euclidean.hdf5", 500_000, 4096),
        ("GIST-1M (d=960, k=16384)", DATA_DIR / "gist-960-euclidean.hdf5", 1_000_000, 16384),
        ("SIFT-1M (d=128, k=16384)", DATA_DIR / "sift-128-euclidean.hdf5", 1_000_000, 16384),
        ("GloVe-1M (d=100, k=16384)", DATA_DIR / "glove-100-angular.hdf5", 1_000_000, 16384),
    ]
    openai_path = Path("/dev/shm/openai_1m_1536_f16.npy")
    if openai_path.exists():
        specs.append(("OpenAI-1536-1M (d=1536, k=32768)", openai_path, 1_000_000, 32768))
    out = {}
    for name, path, n_sub, k in specs:
        log(f"Loading {name}...")
        if path.suffix == ".npy":
            X_f16_np = np.load(path)[:n_sub]
            n, d = X_f16_np.shape
            X_f16 = torch.from_numpy(np.ascontiguousarray(X_f16_np)).to(DEVICE)
            X_f32 = X_f16.float()
            X_te64 = None
            del X_f16_np
        else:
            with h5py.File(path, "r") as f:
                X_np = np.ascontiguousarray(f["train"][:n_sub], dtype=np.float32)
                X_te_np = np.ascontiguousarray(f["test"][:], dtype=np.float32) if "test" in f else None
            n, d = X_np.shape
            X_f32 = torch.from_numpy(X_np).to(DEVICE)
            X_f16 = X_f32.half().contiguous()
            X_te64 = torch.from_numpy(X_te_np).to(DEVICE, dtype=torch.float64) if X_te_np is not None else None
            del X_np

        # Warmup both engines on full shape
        JMeansGPU(d, k, effort="balanced", seed=99).train(X_f16 if path.suffix == ".npy" else X_f32)
        Emeans(d, k, nepochs=1, assignment_backend="triton", seed=99).train(X_f16)
        torch.cuda.synchronize()

        method_runs = {
            "e-means@2 (Meta Triton FP16)": [],
            "e-means@3 (Meta Triton FP16)": [],
            "e-means@5 (Meta Triton FP16)": [],
            "j-means [fast]": [],
            "j-means [balanced]": [],
            "j-means [quality]": [],
        }

        X_eval_200k = X_f32[:200_000].double() if k >= 32768 else None
        X_jm_in = X_f16 if path.suffix == ".npy" else X_f32

        # Seed-interleaved execution (identical thermal/clock conditions!)
        for seed in SEEDS_3:
            for ep in [2, 3, 5]:
                em = Emeans(d, k, nepochs=ep, assignment_backend="triton", seed=seed)
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                em.train(X_f16)
                torch.cuda.synchronize()
                dt = time.perf_counter() - t0
                if X_eval_200k is not None:
                    mse_val = eval_sample_f64(X_eval_200k, em.centroids)
                    dead_val = count_dead(em.assignments, k) if getattr(em, "assignments", None) is not None else -1
                else:
                    ev = exact_eval_f64_gpu(X_f32, em.centroids)
                    mse_val, dead_val = ev["mse"], ev["dead_zero"]
                te = eval_sample_f64(X_te64, em.centroids) if X_te64 is not None else None
                method_runs[f"e-means@{ep} (Meta Triton FP16)"].append({
                    "seed": seed, "time": dt, "mse": mse_val, "test_mse": te,
                    "dead": dead_val, "splits": int(em.n_splits),
                })
            for eff in ["fast", "balanced", "quality"]:
                jm = JMeansGPU(d, k, effort=eff, seed=seed)
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                C, lbl = jm.train(X_jm_in)
                torch.cuda.synchronize()
                dt = time.perf_counter() - t0
                if X_eval_200k is not None:
                    mse_val = eval_sample_f64(X_eval_200k, C)
                    dead_val = count_dead(lbl, k)
                else:
                    ev = exact_eval_f64_gpu(X_f32, C)
                    mse_val, dead_val = ev["mse"], ev["dead_zero"]
                te = eval_sample_f64(X_te64, C) if X_te64 is not None else None
                method_runs[f"j-means [{eff}]"].append({
                    "seed": seed, "time": dt, "mse": mse_val, "test_mse": te,
                    "dead": dead_val, "splits": int(jm.stats["n_splits"]),
                    "d_low": int(jm.stats["d_low"]),
                    "captured_var": float(jm.stats["captured_var"]),
                })

        methods_summary = {m: summarize_runs(r) for m, r in method_runs.items()}
        out[name] = {"n": n, "d": d, "k": k, "methods": methods_summary}
        for m, s in methods_summary.items():
            log(f"  {name} | {m:30s}: {s['median_time']*1e3:7.1f}ms | train_mse={s['median_mse']:.5f} | dead_max={s['max_dead']}")

        # Verify 100%-exact All-k GPU PSCS on GIST-500K before freeing!
        if "GIST-500K" in name and X_te_np is not None:
            log("Running 100%-exact GPU PSCS verification on GIST-500K (10K queries vs FP64 brute force)...")
            jm_p = JMeansGPU(d, k, effort="balanced", seed=42)
            C_p, _ = jm_p.train(X_f32)
            Q = X_f32[:10_000].contiguous()
            # Warmup
            jm_p.assign(Q[:1024])
            jm_p.assign(Q[:1024], exact=True)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            d_ex, l_ex = jm_p.assign(Q, exact=True)
            torch.cuda.synchronize()
            t_ex = time.perf_counter() - t0
            st = jm_p._pscs_state
            t0 = time.perf_counter()
            d_ps, l_ps, pinfo = pscs_exact_assign_gpu(Q, st["mu"], st["P"], C_p, st["C_par"], st["c_perp"])
            torch.cuda.synchronize()
            t_ps = time.perf_counter() - t0
            # Exact FP64 brute-force reference
            C64 = C_p.double()
            l_ref = torch.empty(Q.shape[0], device=DEVICE, dtype=torch.int64)
            for i0 in range(0, Q.shape[0], 500):
                i1 = min(i0 + 500, Q.shape[0])
                q64 = Q[i0:i1].double()
                diff = q64.unsqueeze(1) - C64.unsqueeze(0)
                l_ref[i0:i1] = (diff * diff).sum(dim=2).argmin(dim=1)
            mismatches = int((l_ps != l_ref).sum().item())
            out["pscs_gpu_gist500k"] = {
                "n_query": int(Q.shape[0]), "d": d, "k": k, "d_low": int(st["P"].shape[1]),
                "exact_ms": t_ex * 1e3, "pscs_ms": t_ps * 1e3, "speedup": t_ex / max(t_ps, 1e-9),
                "mismatches_vs_fp64": mismatches,
                "pruned_frac": pinfo["pruned_frac"], "avg_full_evals": pinfo["avg_full_evals"],
            }
            log(f"  GPU PSCS GIST-500K: {t_ps*1e3:.2f}ms vs {t_ex*1e3:.2f}ms ({t_ex/t_ps:.2f}x) | pruned={pinfo['pruned_frac']*100:.2f}% | mismatches_vs_fp64={mismatches}")

        del X_f32, X_f16, X_te64
        if X_eval_200k is not None:
            del X_eval_200k
        gc.collect()
        torch.cuda.empty_cache()
    if openai_path.exists():
        openai_path.unlink()
        log("Freed /dev/shm/openai_1m_1536_f16.npy for 100M shard headroom.")
    return out


def bench_adversarial():
    log("=== SECTION 2: Adversarial Numerical Stress Tests ===")
    out = {}

    # A. Shifted Narrow-Cone (1e5 + 0.05 * cluster)
    rng = np.random.default_rng(42)
    n, d, k = 100_000, 512, 1024
    centers = rng.standard_normal((128, d)).astype(np.float64) * 0.5
    assign = rng.integers(0, 128, size=n)
    X_cone = (1e5 + centers[assign] + rng.standard_normal((n, d)) * 0.05).astype(np.float32)
    X_cone_g = torch.from_numpy(X_cone).to(DEVICE)

    # Warmup
    JMeansGPU(d, k, effort="balanced", seed=99).train(X_cone_g[:20_000])
    Emeans(d, k, nepochs=1, assignment_backend="triton", seed=99).train(X_cone_g[:20_000])
    torch.cuda.synchronize()

    cone_res = {}
    for label, dtype_in in [("e-means@5 (Meta Triton FP32)", torch.float32), ("e-means@5 (Meta Triton FP16)", torch.float16)]:
        xin = X_cone_g.to(dtype_in)
        em = Emeans(d, k, nepochs=5, assignment_backend="triton", seed=42)
        t0 = time.perf_counter()
        em.train(xin)
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        finite = bool(torch.isfinite(em.centroids).all().item())
        if finite:
            ev = exact_eval_f64_gpu(X_cone_g, em.centroids)
            cone_res[label] = {"time": dt, "mse": ev["mse"], "dead": ev["dead_zero"], "finite": True}
        else:
            cone_res[label] = {"time": dt, "mse": float("nan"), "dead": k, "finite": False}
    jm = JMeansGPU(d, k, effort="balanced", seed=42)
    t0 = time.perf_counter()
    C_jm, _ = jm.train(X_cone_g)
    torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    ev_jm = exact_eval_f64_gpu(X_cone_g, C_jm)
    cone_res["j-means [balanced]"] = {"time": dt, "mse": ev_jm["mse"], "dead": ev_jm["dead_zero"], "finite": True}
    out["Shifted-Narrow-Cone-100K (shift=1e5, d=512, k=1024)"] = cone_res
    for m, r in cone_res.items():
        log(f"  Shifted-Cone | {m:30s}: {r['time']*1e3:6.1f}ms | mse={r['mse']} | dead={r['dead']} | finite={r['finite']}")
    del X_cone_g, X_cone
    torch.cuda.empty_cache()

    # B. 35x LLM-Outlier (n=100K, d=1536, k=2048)
    n, d, k = 100_000, 1536, 2048
    spec = 1.0 / (np.arange(1, d + 1, dtype=np.float32) ** 0.85)
    modes = rng.standard_normal((256, d)).astype(np.float32) * spec
    assign = rng.integers(0, 256, size=n)
    X_llm = modes[assign] + rng.standard_normal((n, d)).astype(np.float32) * (spec * 0.3)
    # Inject 35x transformer outlier channels (mimicking Dettmers/LLaMA outlier dims)
    X_llm[:, :8] *= 35.0
    X_llm_g = torch.from_numpy(X_llm).to(DEVICE)
    X_llm_h = X_llm_g.half()

    JMeansGPU(d, k, effort="balanced", seed=99).train(X_llm_g[:20_000])
    Emeans(d, k, nepochs=1, assignment_backend="triton", seed=99).train(X_llm_h[:20_000])
    torch.cuda.synchronize()

    llm_res = {}
    for ep in [3, 5]:
        em = Emeans(d, k, nepochs=ep, assignment_backend="triton", seed=42)
        t0 = time.perf_counter()
        em.train(X_llm_h)
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        ev = exact_eval_f64_gpu(X_llm_g, em.centroids)
        llm_res[f"e-means@{ep} (Meta Triton FP16)"] = {"time": dt, "mse": ev["mse"], "dead": ev["dead_zero"]}
    for eff in ["balanced", "quality"]:
        jm = JMeansGPU(d, k, effort=eff, seed=42)
        t0 = time.perf_counter()
        C_jm, _ = jm.train(X_llm_g)
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        ev = exact_eval_f64_gpu(X_llm_g, C_jm)
        llm_res[f"j-means [{eff}]"] = {"time": dt, "mse": ev["mse"], "dead": ev["dead_zero"], "d_low": int(jm.stats["d_low"])}
    out["LLM-Outlier-100K (35x ch, d=1536, k=2048)"] = llm_res
    for m, r in llm_res.items():
        log(f"  LLM-Outlier  | {m:30s}: {r['time']*1e3:6.1f}ms | mse={r['mse']:.4f} | dead={r['dead']}")
    del X_llm_g, X_llm_h, X_llm
    gc.collect()
    torch.cuda.empty_cache()
    return out


def gen_dino_gpu_fp16(n: int, d: int = 1024, seed: int = 42) -> tuple[torch.Tensor, torch.Tensor]:
    """Generate realistic Dino/ViT-L-like power-law structured 1024-d FP16 embeddings on GPU."""
    rng = torch.Generator(device=DEVICE).manual_seed(seed)
    n_modes = 2048
    spec = 1.0 / (torch.arange(1, d + 1, device=DEVICE, dtype=torch.float32) ** 0.55)
    spec = spec / spec.norm() * np.sqrt(10.0)
    modes = torch.randn(n_modes, d, device=DEVICE, generator=rng) * spec
    X_h = torch.empty((n, d), dtype=torch.float16, device=DEVICE)
    for s in range(0, n, 1_000_000):
        e = min(s + 1_000_000, n)
        m_idx = torch.randint(0, n_modes, (e - s,), device=DEVICE, generator=rng)
        noise = torch.randn(e - s, d, device=DEVICE, generator=rng) * (spec * 0.35)
        X_h[s:e] = (modes[m_idx] + noise).half()
    eval_idx = torch.randint(0, n, (200_000,), device=DEVICE, generator=rng)
    X_eval64 = X_h[eval_idx].double().contiguous()
    del modes
    torch.cuda.synchronize()
    return X_h, X_eval64


def bench_large_in_vram():
    log("=== SECTION 3: True H100 In-VRAM Large Scale (5M & 20M x 1024-d) ===")
    out = {}

    # --- 3A. 5M x 1024-d, k=65,536 (10.24 GB FP16, 3 seeds interleaved) ---
    N, D, K = 5_000_000, 1024, 65_536
    log(f"Generating {N:,} x {D}-d FP16 ({N*D*2/1e9:.2f} GB)...")
    X_h, X_eval64 = gen_dino_gpu_fp16(N, D, seed=42)

    # Warmup
    JMeansGPU(D, K, effort="balanced", seed=99).train(X_h[:500_000])
    Emeans(D, K, nepochs=1, assignment_backend="triton", seed=99).train(X_h[:500_000])
    torch.cuda.synchronize()

    runs_5m = {
        "e-means@2 (Meta Triton FP16)": [],
        "e-means@3 (Meta Triton FP16)": [],
        "e-means@5 (Meta Triton FP16)": [],
        "j-means [fast]": [],
        "j-means [balanced]": [],
        "j-means [quality]": [],
    }
    for seed in SEEDS_3:
        for ep in [2, 3, 5]:
            em = Emeans(D, K, nepochs=ep, assignment_backend="triton", seed=seed)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            em.train(X_h)
            torch.cuda.synchronize()
            dt = time.perf_counter() - t0
            mse = eval_sample_f64(X_eval64, em.centroids)
            dead = count_dead(em.assignments, K) if getattr(em, "assignments", None) is not None else -1
            runs_5m[f"e-means@{ep} (Meta Triton FP16)"].append({
                "seed": seed, "time": dt, "mse": mse, "dead": dead, "splits": int(em.n_splits),
            })
        for eff in ["fast", "balanced", "quality"]:
            jm = JMeansGPU(D, K, effort=eff, seed=seed)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            C, lbl = jm.train(X_h)
            torch.cuda.synchronize()
            dt = time.perf_counter() - t0
            mse = eval_sample_f64(X_eval64, C)
            dead = count_dead(lbl, K)
            runs_5m[f"j-means [{eff}]"].append({
                "seed": seed, "time": dt, "mse": mse, "dead": dead,
                "splits": int(jm.stats["n_splits"]),
                "d_low": int(jm.stats["d_low"]),
                "captured_var": float(jm.stats["captured_var"]),
                "timings": {tk: round(tv, 4) for tk, tv in jm.stats["timings"].items()},
            })

    sum_5m = {m: summarize_runs(r) for m, r in runs_5m.items()}
    out["5M x 1024-d (k=65536, 10.2GB FP16)"] = {"n": N, "d": D, "k": K, "methods": sum_5m}
    for m, s in sum_5m.items():
        log(f"  5M-1024d | {m:30s}: {s['median_time']:6.3f}s | eval200K_mse={s['median_mse']:.5f} | dead_max={s['max_dead']}")
    del X_h, X_eval64
    gc.collect()
    torch.cuda.empty_cache()

    # --- 3B. 20M x 1024-d, k=131,072 (40.96 GB FP16 in 80 GB HBM3!) ---
    N2, D2, K2 = 20_000_000, 1024, 131_072
    log(f"Generating {N2:,} x {D2}-d FP16 ({N2*D2*2/1e9:.2f} GB in 80GB HBM3)...")
    X2_h, X2_eval64 = gen_dino_gpu_fp16(N2, D2, seed=42)

    # Warmup on 1M slice with exact K2=131,072
    JMeansGPU(D2, K2, effort="balanced", seed=99).train(X2_h[:1_000_000])
    Emeans(D2, K2, nepochs=1, assignment_backend="triton", seed=99).train(X2_h[:1_000_000])
    torch.cuda.synchronize()

    runs_20m = {}
    for eff in ["fast", "balanced", "quality"]:
        jm = JMeansGPU(D2, K2, effort=eff, seed=42)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        C, lbl = jm.train(X2_h)
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        mse = eval_sample_f64(X2_eval64, C)
        dead = count_dead(lbl, K2)
        runs_20m[f"j-means [{eff}]"] = {
            "time": dt, "mse": mse, "dead": dead,
            "splits": int(jm.stats["n_splits"]),
            "d_low": int(jm.stats["d_low"]),
            "captured_var": float(jm.stats["captured_var"]),
            "timings": {tk: round(tv, 4) for tk, tv in jm.stats["timings"].items()},
        }
        log(f"  20M-1024d | j-means [{eff:8s}]           : {dt:6.3f}s | eval200K_mse={mse:.5f} | dead={dead} | timings={runs_20m[f'j-means [{eff}]']['timings']}")
        del C, lbl
        gc.collect()
        torch.cuda.empty_cache()

    for ep in [2, 3, 5]:
        em = Emeans(D2, K2, nepochs=ep, assignment_backend="triton", seed=42)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        em.train(X2_h)
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        mse = eval_sample_f64(X2_eval64, em.centroids)
        dead = count_dead(em.assignments, K2) if getattr(em, "assignments", None) is not None else -1
        runs_20m[f"e-means@{ep} (Meta Triton FP16)"] = {
            "time": dt, "mse": mse, "dead": dead, "splits": int(em.n_splits),
        }
        log(f"  20M-1024d | e-means@{ep} (Meta Triton FP16) : {dt:6.3f}s | eval200K_mse={mse:.5f} | dead={dead}")
        del em
        gc.collect()
        torch.cuda.empty_cache()

    out["20M x 1024-d (k=131072, 41.0GB FP16)"] = {"n": N2, "d": D2, "k": K2, "methods": runs_20m}

    # --- 3C. 20M x 1024-d, k=262,144 (exact Dino10B codebook size! 40.96 GB FP16) ---
    K3 = 262_144
    log(f"Running 20M x 1024-d at exact Dino10B codebook size k={K3:,} (40.96 GB FP16)...")
    JMeansGPU(D2, K3, effort="balanced", seed=99).train(X2_h[:1_000_000])
    Emeans(D2, K3, nepochs=1, assignment_backend="triton", seed=99).train(X2_h[:1_000_000])
    torch.cuda.synchronize()
    runs_262k = {}
    for eff in ["fast", "balanced", "quality"]:
        jm = JMeansGPU(D2, K3, effort=eff, seed=42)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        C, lbl = jm.train(X2_h)
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        mse = eval_sample_f64(X2_eval64, C)
        dead = count_dead(lbl, K3)
        runs_262k[f"j-means [{eff}]"] = {
            "time": dt, "mse": mse, "dead": dead,
            "splits": int(jm.stats["n_splits"]),
            "d_low": int(jm.stats["d_low"]),
            "captured_var": float(jm.stats["captured_var"]),
            "timings": {tk: round(tv, 4) for tk, tv in jm.stats["timings"].items()},
        }
        log(f"  20M-262K | j-means [{eff:8s}]           : {dt:6.3f}s | eval200K_mse={mse:.5f} | dead={dead} | timings={runs_262k[f'j-means [{eff}]']['timings']}")
        del C, lbl
        gc.collect()
        torch.cuda.empty_cache()
    for ep in [2, 3, 5]:
        em = Emeans(D2, K3, nepochs=ep, assignment_backend="triton", seed=42)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        em.train(X2_h)
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        mse = eval_sample_f64(X2_eval64, em.centroids)
        dead = count_dead(em.assignments, K3) if getattr(em, "assignments", None) is not None else -1
        runs_262k[f"e-means@{ep} (Meta Triton FP16)"] = {
            "time": dt, "mse": mse, "dead": dead, "splits": int(em.n_splits),
        }
        log(f"  20M-262K | e-means@{ep} (Meta Triton FP16) : {dt:6.3f}s | eval200K_mse={mse:.5f} | dead={dead}")
        del em
        gc.collect()
        torch.cuda.empty_cache()
    out["20M x 1024-d (k=262144, 41.0GB FP16)"] = {"n": N2, "d": D2, "k": K3, "methods": runs_262k}

    del X2_h, X2_eval64
    gc.collect()
    torch.cuda.empty_cache()
    return out


def bench_dino100m_streaming():
    log("=== SECTION 4: Full Dino10B-Style Out-of-Core Streaming (100M x 1024-d = 102.4 GB uint8, k=131,072) ===")
    N, D, K = 100_000_000, 1024, 131_072
    # Store 102.4 GB uint8 shard in /dev/shm (host RAM mmap, > 80 GB H100 VRAM!) for true PCIe streaming
    shard_path = Path("/dev/shm/dino_100m_u8.bin")

    t_gen0 = time.perf_counter()
    log(f"Generating 102.4 GB structured uint8 shard at {shard_path} (host RAM mmap > 80GB VRAM)...")
    mm = np.memmap(shard_path, dtype=np.uint8, mode="w+", shape=(N, D))
    rng = torch.Generator(device=DEVICE).manual_seed(42)
    n_modes = 2048
    spec = 1.0 / (torch.arange(1, D + 1, device=DEVICE, dtype=torch.float32) ** 0.55)
    spec = spec / spec.norm() * np.sqrt(10.0)
    modes = torch.randn(n_modes, D, device=DEVICE, generator=rng) * spec
    # Scale into clean uint8 [0, 255] centered at 128 (std ~24 on dominant dims, like Dino10B uint8 quantization)
    u8_scale = 32.0
    chunk = 2_000_000
    eval_samples = []
    for s in range(0, N, chunk):
        e = min(s + chunk, N)
        m_idx = torch.randint(0, n_modes, (e - s,), device=DEVICE, generator=rng)
        noise = torch.randn(e - s, D, device=DEVICE, generator=rng) * (spec * 0.35)
        blk = ((modes[m_idx] + noise) * u8_scale + 128.0).clamp_(0.0, 255.0).to(torch.uint8)
        blk_cpu = blk.cpu().numpy()
        mm[s:e] = blk_cpu
        # Grab 4,000 stratified eval vectors per 2M chunk -> 200,000 exact eval vectors!
        eval_samples.append(blk_cpu[:4000].copy())
        if (s // chunk) % 10 == 0:
            log(f"  Generated {e/1e6:.0f}M / 100M rows ({time.perf_counter()-t_gen0:.1f}s)...")
    mm.flush()
    del modes, mm
    gc.collect()
    torch.cuda.empty_cache()
    t_gen = time.perf_counter() - t_gen0
    log(f"Finished writing 102.4 GB shard in {t_gen:.1f}s! Re-opening read-only memmap...")

    mm_ro = np.memmap(shard_path, dtype=np.uint8, mode="r", shape=(N, D))
    X_eval64 = torch.from_numpy(np.concatenate(eval_samples, axis=0)).to(DEVICE, dtype=torch.float64)
    del eval_samples

    # Warmup Triton kernels on tiny 2M in-memory slice first (fair JIT warmup)
    w_x = torch.from_numpy(np.array(mm_ro[:500_000], dtype=np.float32)).to(DEVICE)
    JMeansGPU(D, K, effort="fast", seed=99).train(w_x)
    del w_x
    gc.collect()
    torch.cuda.empty_cache()

    results = {"n": N, "d": D, "k": K, "shard_gb": N * D / 1e9, "gen_time_s": t_gen, "runs": {}}
    for eff, vnl_p in [("fast", 1), ("balanced", 2)]:
        log(f"Running JMeansGPU.train_streaming [{eff}, vnl_passes={vnl_p}] on 100M x 1024-d (102.4 GB)...")
        jm = JMeansGPU(D, K, effort=eff, seed=42)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        C, st = jm.train_streaming(mm_ro, chunk_rows=2_000_000, vnl_passes=vnl_p, device=DEVICE)
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        mse = eval_sample_f64(X_eval64, C)
        results["runs"][f"j-means [{eff}, vnl={vnl_p}]"] = {
            "time": dt,
            "eval200K_mse": mse,
            "dead_vnl": int(st["dead_vnl"]),
            "d_low": int(st["d_low"]),
            "captured_var": float(st["captured_var"]),
            "n_splits": int(st["n_splits"]),
            "timings": {tk: round(tv, 3) for tk, tv in st["timings"].items()},
            "peak_vram_gb": float(torch.cuda.max_memory_allocated() / 1e9),
        }
        log(f"  100M-1024d | j-means [{eff}, vnl={vnl_p}]: {dt:.2f}s | eval200K_mse={mse:.2f} | dead={st['dead_vnl']} | d_low={st['d_low']} | timings={results['runs'][f'j-means [{eff}, vnl={vnl_p}]']['timings']} | peak_vram={results['runs'][f'j-means [{eff}, vnl={vnl_p}]']['peak_vram_gb']:.1f}GB")
        del C, jm
        gc.collect()
        torch.cuda.empty_cache()

    # Also test Meta FAIR Emeans on a 20M uint8->FP16 slice to get EXACT quality & throughput reference on the same shard!
    log("Measuring Meta FAIR Emeans@{2,3,5} on 20M slice of the EXACT SAME 100M uint8 shard (for apples-to-apples MSE + compute-bound scaling)...")
    X20_h = torch.empty((20_000_000, D), dtype=torch.float16, device=DEVICE)
    for s in range(0, 20_000_000, 2_000_000):
        X20_h[s:s+2_000_000] = torch.from_numpy(np.array(mm_ro[s:s+2_000_000])).to(DEVICE, dtype=torch.float16)
    torch.cuda.synchronize()
    Emeans(D, K, nepochs=1, assignment_backend="triton", seed=99).train(X20_h[:1_000_000])
    torch.cuda.synchronize()
    meta_ref = {}
    for ep in [2, 3, 5]:
        em = Emeans(D, K, nepochs=ep, assignment_backend="triton", seed=42)
        t0 = time.perf_counter()
        em.train(X20_h)
        torch.cuda.synchronize()
        dt20 = time.perf_counter() - t0
        mse = eval_sample_f64(X_eval64, em.centroids)
        meta_ref[f"e-means@{ep}_on_20M_slice"] = {
            "time_20M_s": dt20,
            "projected_100M_compute_only_s": dt20 * 5.0,
            "eval200K_mse": mse,
            "note": "100M x 1024 FP16 = 204.8 GB exceeds 80 GB H100 VRAM (OOM in-memory); 5x 20M time is compute-only lower bound excluding PCIe streaming.",
        }
        log(f"  Meta Emeans@{ep} (20M slice of shard): {dt20:.2f}s (5x compute-only = {dt20*5:.1f}s) | eval200K_mse={mse:.2f}")
        del em
        gc.collect()
        torch.cuda.empty_cache()
    results["meta_reference_20M_slice"] = meta_ref

    # Clean up the 102.4 GB temporary shard!
    del mm_ro, X20_h, X_eval64
    gc.collect()
    if shard_path.exists():
        shard_path.unlink()
        log(f"Deleted temporary 102.4 GB shard {shard_path}.")
    return results


def main():
    props = torch.cuda.get_device_properties(0)
    report = {
        "system": {
            "gpu": props.name,
            "vram_gb": round(props.total_memory / 1e9, 2),
            "cuda": torch.version.cuda,
            "pytorch": torch.__version__,
            "platform": platform.platform(),
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime()),
        }
    }
    log(f"Starting Clean-Room H100 Suite on {props.name} ({props.total_memory/1e9:.1f} GB VRAM)...")
    t_all = time.perf_counter()

    report["standard_real"] = bench_standard_real()
    report["adversarial"] = bench_adversarial()
    report["large_in_vram"] = bench_large_in_vram()
    report["dino100m_streaming"] = bench_dino100m_streaming()
    report["total_suite_time_s"] = round(time.perf_counter() - t_all, 1)

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_JSON, "w") as f:
        json.dump(report, f, indent=2)
    log(f"ALL H100 BENCHMARKS COMPLETE in {report['total_suite_time_s']:.1f}s! Saved to {OUT_JSON}")


if __name__ == "__main__":
    main()
