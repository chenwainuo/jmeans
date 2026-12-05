"""Clean-Room Same-Session Benchmark Suite & Ablation Ladder for j-means (v1.0.0).

Fairness guarantees:
  - ZERO stale or carried-over baselines: every method (e-means Flat, e-means IVF, and j-means)
    is measured back-to-back in ONE single session with seeds interleaved across methods so
    background host load cannot bias any method relative to another.
  - Identical thread count (T=24 physical cores) enforced via set_all_threads(T) for EVERY method,
    plus a dedicated T=1 single-threaded same-session verification benchmark.
  - 100% full-dataset exact FP64 evaluation (zero subsampling bias in train_mse, dead_zero, imbalance).
  - Equal 3-seed coverage [42, 43, 44] across every method and ablation (ddof=1 std).
  - Honest raw MACs accounting (fp32_macs and int8_macs reported separately; no int8//4 inflation).
"""

import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import jmeans
from jmeans import JMeans, _native
from jmeans.datasets import load_real_dataset, generate_synthetic
from jmeans.baselines import (
    set_all_threads,
    run_emeans_native,
    run_emeans_ivf_native,
)
from jmeans.eval_utils import exact_mse_and_stats


OUT_DIR = Path(__file__).resolve().parent
OUT_JSON = OUT_DIR / "results.json"
SEEDS = [42, 43, 44]
T_PAR = 24


def _pack_runs(runs):
    ddof = 1 if len(runs) > 1 else 0
    return {
        "n_runs": len(runs),
        "median_time": float(np.median([r["time"] for r in runs])),
        "std_time": float(np.std([r["time"] for r in runs], ddof=ddof)),
        "median_train_mse": float(np.median([r["train_mse"] for r in runs])),
        "std_train_mse": float(np.std([r["train_mse"] for r in runs], ddof=ddof)),
        "median_test_mse": float(np.median([r["test_mse"] for r in runs])),
        "std_test_mse": float(np.std([r["test_mse"] for r in runs], ddof=ddof)),
        "median_dead_zero": float(np.median([r["dead_zero"] for r in runs])),
        "median_imbalance": float(np.median([r["imbalance"] for r in runs])),
        "median_fp32_macs": float(np.median([r["fp32_macs"] for r in runs])),
        "median_int8_macs": float(np.median([r["int8_macs"] for r in runs])),
        "median_raw_macs": float(np.median([r["raw_macs"] for r in runs])),
        "runs": runs,
    }


def _eval_interleaved(xtr, xte, methods, seeds):
    """Run all methods back-to-back per seed (interleaved) for strict same-session fairness."""
    per_method_runs = {mname: [] for mname, _, _ in methods}
    for s in seeds:
        print(f"  -- seed {s} --", flush=True)
        for mname, nth, fn in methods:
            set_all_threads(nth)
            c, info = fn(s)
            set_all_threads(T_PAR)  # Exact FP64 eval always untimed at full threads
            tr_st = exact_mse_and_stats(xtr, c)
            te_st = exact_mse_and_stats(xte, c)
            per_method_runs[mname].append({
                "seed": s,
                "time": float(info["time"]),
                "train_mse": float(tr_st["mse"]),
                "test_mse": float(te_st["mse"]),
                "dead_zero": int(tr_st["dead_zero"]),
                "imbalance": float(tr_st["imbalance"]),
                "fp32_macs": int(info["fp32_macs"]),
                "int8_macs": int(info["int8_macs"]),
                "raw_macs": int(info["raw_macs"]),
                "n_splits": int(info.get("n_splits", 0)),
                "timings": info.get("timings"),
                "meta": {
                    kk: info.get(kk)
                    for kk in (
                        "use_subspace", "d_low", "captured_var", "use_vnl", "vnl_M",
                        "vnl_passes", "stay_rate", "use_pscs_assign", "use_ivf",
                        "balanced_ivf", "adaptive_rho", "K_c", "L_ivf", "L_probe",
                    )
                    if kk in info
                },
            })
            print(
                f"    {mname:30s}: t={info['time']:6.2f}s  tr={tr_st['mse']:10.4f}  "
                f"te={te_st['mse']:10.4f}  dead={tr_st['dead_zero']}",
                flush=True,
            )
    return {mname: _pack_runs(per_method_runs[mname]) for mname, _, _ in methods}


def _print_summary(methods_dict):
    print("  [3-seed medians]:", flush=True)
    for mname, agg in methods_dict.items():
        print(
            f"  {mname:30s}: t={agg['median_time']:6.2f}s  "
            f"tr={agg['median_train_mse']:10.4f}  te={agg['median_test_mse']:10.4f}  "
            f"dead={int(agg['median_dead_zero']):2d}  "
            f"fp32G={agg['median_fp32_macs']/1e9:7.1f}  i8G={agg['median_int8_macs']/1e9:6.1f}",
            flush=True,
        )


def _measure_exact_pscs(name, xtr, xte, k, n_threads=T_PAR):
    d = xtr.shape[1]
    jm = JMeans(d, k, effort="balanced", seed=42, n_threads=n_threads)
    jm.train(xtr)
    if jm._pscs_state is None:
        return None
    set_all_threads(n_threads)
    st_p = jm._pscs_state
    l_f64, sse_f64 = _native.exact_assign_centered(
        xte.astype(np.float64), jm.centroids.astype(np.float64), compute_sse=True
    )
    # Warmup both paths, then take 5-run median
    _native.exact_assign_centered(xte, jm.centroids, compute_sse=False)
    _native.pscs_exact_assign(
        xte, st_p["mu"], st_p["P"], jm.centroids, st_p["C_par"], st_p["c_perp"],
        compute_dists=False, compute_sse=False,
    )
    t_ex_runs, t_ps_runs = [], []
    for _ in range(5):
        t0 = time.perf_counter()
        _native.exact_assign_centered(xte, jm.centroids, compute_sse=False)
        t_ex_runs.append(time.perf_counter() - t0)
        t1 = time.perf_counter()
        l_ps, _, pinfo = _native.pscs_exact_assign(
            xte, st_p["mu"], st_p["P"], jm.centroids, st_p["C_par"], st_p["c_perp"],
            compute_dists=False, compute_sse=True,
        )
        t_ps_runs.append(time.perf_counter() - t1)
    dt_ex = float(np.median(t_ex_runs))
    dt_ps = float(np.median(t_ps_runs))
    total_pairs = int(len(xte)) * int(k)
    mm = int(np.sum(l_ps != l_f64))
    assert mm == 0, f"Exact PSCS mismatch on {name}: {mm}/{len(xte)}"
    pa = {
        "n_query": int(len(xte)),
        "d": int(d),
        "k": int(k),
        "d1": int(st_p["d1"]),
        "exact_ms": float(dt_ex * 1000.0),
        "pscs_ms": float(dt_ps * 1000.0),
        "speedup": float(dt_ex / max(dt_ps, 1e-9)),
        "recall_at_1": 1.0,
        "mismatches_vs_fp64": 0,
        "mse_rel_err": float(abs(pinfo["sse"] - sse_f64) / max(sse_f64, 1e-30)),
        "cs_skip_rate": float(pinfo["cs_skipped"] / max(1, total_pairs)),
        "avg_full_evals": float(pinfo["cs_checked"] / max(1, len(xte))),
        "exact_fp32_macs": int(len(xte) * k * d),
        "pscs_fp32_macs": int(pinfo["fp32_macs"]),
        "pscs_int8_macs": 0,
        "flop_reduction": float((len(xte) * k * d) / max(1, pinfo["fp32_macs"])),
    }
    print(
        f"  [Exact PSCS xte={pa['n_query']}]: {pa['pscs_ms']:.1f}ms vs {pa['exact_ms']:.1f}ms "
        f"({pa['speedup']:.2f}x) | 0/{pa['n_query']} miss vs FP64 | "
        f"Pruned={100*pa['cs_skip_rate']:.2f}% ({pa['avg_full_evals']:.2f}/{k}, {pa['flop_reduction']:.1f}x FLOPs)",
        flush=True,
    )
    return pa


def run_benchmark_suite():
    results = {
        "config": {
            "version": jmeans.__version__,
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "same_session_interleaved": True,
            "threads": T_PAR,
            "seeds": SEEDS,
            "isa_level": _native.isa_level(),
        },
        "large_scale": {},
        "medium_and_synthetic": {},
        "ablations": {},
        "pscs_assign": {},
        "single_thread": {},
    }

    # =========================================================================
    # 1. LARGE-SCALE & HIGH-D BENCHMARKS (3 interleaved seeds, T=24, same session)
    # =========================================================================
    large_configs = [
        ("SIFT-1M (k=16384)", lambda: (*load_real_dataset("sift", 990_000, 10_000, seed=0), 16_384)),
        ("GloVe-1M (k=16384)", lambda: (*load_real_dataset("glove", 1_000_000, 10_000, seed=0), 16_384)),
        ("GIST-500K (k=4096)", lambda: (*load_real_dataset("gist", 500_000, 10_000, seed=0), 4_096)),
        ("LLM-Outlier-100K (d=1536, k=2048)", lambda: (*generate_synthetic("llm_outlier", 100_000, 1536, k=2048, n_test=10_000, seed=0), 2_048)),
    ]

    for name, loader in large_configs:
        print(f"\n==================== LARGE (SAME-SESSION, T={T_PAR}): {name} ====================", flush=True)
        xtr, xte, k = loader()
        d = xtr.shape[1]
        # Warm up OpenMP thread pool identically
        set_all_threads(T_PAR)
        run_emeans_native(xtr[:4096], min(k, 64), nepochs=1, seed=0, n_threads=T_PAR)
        JMeans(d, min(k, 64), effort="fast", seed=0, n_threads=T_PAR).train(xtr[:4096])

        methods = [
            ("e-means@1 (C++ Flat)", T_PAR, lambda s: run_emeans_native(xtr, k, nepochs=1, seed=s, n_threads=T_PAR)),
            ("e-means@2 (C++ Flat)", T_PAR, lambda s: run_emeans_native(xtr, k, nepochs=2, seed=s, n_threads=T_PAR)),
            ("e-means@3 (C++ Flat)", T_PAR, lambda s: run_emeans_native(xtr, k, nepochs=3, seed=s, n_threads=T_PAR)),
            ("e-means@5 (C++ Flat)", T_PAR, lambda s: run_emeans_native(xtr, k, nepochs=5, seed=s, n_threads=T_PAR)),
            ("e-means-ivf@2 (C++ FP32)", T_PAR, lambda s: run_emeans_ivf_native(xtr, k, nepochs=2, seed=s, n_threads=T_PAR)),
            ("e-means-ivf@5 (C++ FP32)", T_PAR, lambda s: run_emeans_ivf_native(xtr, k, nepochs=5, seed=s, n_threads=T_PAR)),
            ("j-means [fast]", T_PAR, lambda s: (lambda m: (m.train(xtr)[0], m.stats))(JMeans(d, k, effort="fast", seed=s, n_threads=T_PAR))),
            ("j-means [balanced]", T_PAR, lambda s: (lambda m: (m.train(xtr)[0], m.stats))(JMeans(d, k, effort="balanced", seed=s, n_threads=T_PAR))),
            ("j-means [quality]", T_PAR, lambda s: (lambda m: (m.train(xtr)[0], m.stats))(JMeans(d, k, effort="quality", seed=s, n_threads=T_PAR))),
        ]
        packed = _eval_interleaved(xtr, xte, methods, SEEDS)
        _print_summary(packed)
        results["large_scale"][name] = {
            "n": len(xtr), "d": d, "k": k, "threads": T_PAR, "seeds": SEEDS, "methods": packed,
        }

        pa = _measure_exact_pscs(name, xtr, xte, k, n_threads=T_PAR)
        if pa is not None:
            results["pscs_assign"][name] = pa
        OUT_JSON.write_text(json.dumps(results, indent=2))

    # =========================================================================
    # 2. MEDIUM & ADVERSARIAL SYNTHETIC BENCHMARKS (3 interleaved seeds, T=24)
    # =========================================================================
    med_configs = [
        ("SIFT-200K (k=2048)", lambda: (*load_real_dataset("sift", 200_000, 10_000, seed=0), 2048)),
        ("FMNIST-50K (d=784, k=512)", lambda: (*load_real_dataset("fashion_mnist", 50_000, 10_000, seed=0), 512)),
        ("Isotropic-200K (k=2048)", lambda: (*generate_synthetic("isotropic", 200_000, 128, n_test=10_000, seed=0), 2048)),
        ("Zipf-GMM-200K (k=2048)", lambda: (*generate_synthetic("zipf_gmm", 200_000, 128, k=2048, n_test=10_000, seed=0), 2048)),
    ]

    for name, loader in med_configs:
        print(f"\n==================== MEDIUM (SAME-SESSION, T={T_PAR}): {name} ====================", flush=True)
        xtr, xte, k = loader()
        d = xtr.shape[1]
        set_all_threads(T_PAR)
        run_emeans_native(xtr[:4096], min(k, 64), nepochs=1, seed=0, n_threads=T_PAR)

        methods = [
            ("e-means@2 (C++ Flat)", T_PAR, lambda s: run_emeans_native(xtr, k, nepochs=2, seed=s, n_threads=T_PAR)),
            ("e-means@3 (C++ Flat)", T_PAR, lambda s: run_emeans_native(xtr, k, nepochs=3, seed=s, n_threads=T_PAR)),
            ("e-means@5 (C++ Flat)", T_PAR, lambda s: run_emeans_native(xtr, k, nepochs=5, seed=s, n_threads=T_PAR)),
            ("j-means [fast]", T_PAR, lambda s: (lambda m: (m.train(xtr)[0], m.stats))(JMeans(d, k, effort="fast", seed=s, n_threads=T_PAR))),
            ("j-means [balanced]", T_PAR, lambda s: (lambda m: (m.train(xtr)[0], m.stats))(JMeans(d, k, effort="balanced", seed=s, n_threads=T_PAR))),
            ("j-means [quality]", T_PAR, lambda s: (lambda m: (m.train(xtr)[0], m.stats))(JMeans(d, k, effort="quality", seed=s, n_threads=T_PAR))),
        ]
        packed = _eval_interleaved(xtr, xte, methods, SEEDS)
        _print_summary(packed)
        results["medium_and_synthetic"][name] = {
            "n": len(xtr), "d": d, "k": k, "threads": T_PAR, "seeds": SEEDS, "methods": packed,
        }

        pa = _measure_exact_pscs(name, xtr, xte, k, n_threads=T_PAR)
        if pa is not None:
            results["pscs_assign"][name] = pa
        OUT_JSON.write_text(json.dumps(results, indent=2))

    # =========================================================================
    # 3. STEPWISE ALGORITHMIC ABLATION LADDER (3 interleaved seeds, T=24)
    # =========================================================================
    print(f"\n==================== ALGORITHMIC ABLATION LADDER (3 seeds, T={T_PAR}) ====================", flush=True)
    for name, loader in large_configs:
        xtr, xte, k = loader()
        d = xtr.shape[1]
        print(f"\n--- Ablation: {name} ---", flush=True)
        variants = [
            ("1. IHCQ + Basic IVF", T_PAR, lambda s: (lambda m: (m.train(xtr)[0], m.stats))(JMeans(d, k, effort="balanced", seed=s, n_threads=T_PAR, use_vnl=False, balanced_ivf=False, adaptive_ivf=False))),
            ("2. + Balanced Adaptive-IVF", T_PAR, lambda s: (lambda m: (m.train(xtr)[0], m.stats))(JMeans(d, k, effort="balanced", seed=s, n_threads=T_PAR, use_vnl=False, balanced_ivf=True, adaptive_ivf=True))),
            ("3. + VNL & Compact Spectral (Full j-means)", T_PAR, lambda s: (lambda m: (m.train(xtr)[0], m.stats))(JMeans(d, k, effort="balanced", seed=s, n_threads=T_PAR, use_vnl=True, balanced_ivf=True, adaptive_ivf=True))),
        ]
        abl = _eval_interleaved(xtr, xte, variants, SEEDS)
        _print_summary(abl)
        results["ablations"][name] = abl
        OUT_JSON.write_text(json.dumps(results, indent=2))

    # =========================================================================
    # 4. SINGLE-THREADED (T=1) SAME-SESSION CHECK (3 interleaved seeds)
    # =========================================================================
    print("\n==================== SINGLE-THREADED (T=1) SAME-SESSION CHECK ====================", flush=True)
    st_configs = [
        ("SIFT-100K (k=1024)", lambda: (*load_real_dataset("sift", 100_000, 10_000, seed=0), 1024)),
        ("LLM-Outlier-50K (d=1536, k=512)", lambda: (*generate_synthetic("llm_outlier", 50_000, 1536, k=512, n_test=5_000, seed=0), 512)),
    ]
    for name, loader in st_configs:
        print(f"\n--- Single-Thread (T=1): {name} ---", flush=True)
        xtr, xte, k = loader()
        d = xtr.shape[1]
        st_methods = [
            ("e-means@2 (C++ Flat, T=1)", 1, lambda s: run_emeans_native(xtr, k, nepochs=2, seed=s, n_threads=1)),
            ("e-means@5 (C++ Flat, T=1)", 1, lambda s: run_emeans_native(xtr, k, nepochs=5, seed=s, n_threads=1)),
            ("j-means [balanced] (T=1)", 1, lambda s: (lambda m: (m.train(xtr)[0], m.stats))(JMeans(d, k, effort="balanced", seed=s, n_threads=1))),
            ("j-means [quality] (T=1)", 1, lambda s: (lambda m: (m.train(xtr)[0], m.stats))(JMeans(d, k, effort="quality", seed=s, n_threads=1))),
        ]
        packed_st = _eval_interleaved(xtr, xte, st_methods, SEEDS)
        _print_summary(packed_st)
        results["single_thread"][name] = {
            "n": len(xtr), "d": d, "k": k, "threads": 1, "seeds": SEEDS, "methods": packed_st,
        }
        OUT_JSON.write_text(json.dumps(results, indent=2))

    print(f"\nSaved complete clean-room same-session benchmark results to {OUT_JSON}", flush=True)


if __name__ == "__main__":
    run_benchmark_suite()
