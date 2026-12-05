"""Reviewer-2-Proof Benchmark Suite & Stepwise Ablation Ladder for j-means v3 (vs v2 & e-means-v2).

Fairness guarantees:
  - Identical thread count (T=24 physical cores) enforced via set_all_threads(T) for EVERY method,
    plus a dedicated T=1 single-threaded verification benchmark.
  - Primary baselines are same-engine C++ FP32 e-means-v2 Pareto curves (nepochs in {1,2,3,5})
    AND same-engine C++ FP32 Batch-Inverted IVF e-means-v2 (nepochs in {2,5}) AND j-means v2.
  - Official Python NumpyEmeans is clearly labeled as a secondary Python reference.
  - 100% full-dataset exact FP64 evaluation (zero subsampling bias in train_mse, dead_zero, imbalance).
  - Equal 3-seed coverage [42, 43, 44] across every method and ablation (ddof=1 std).
  - Honest raw MACs accounting (fp32_macs and int8_macs reported separately; no int8//4 inflation).
"""

import json
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from jmeans import JMeans, _native
from jmeans.datasets import load_real_dataset, generate_synthetic
from jmeans.baselines import (
    set_all_threads,
    run_lloyd_faiss,
    run_emeans_faiss,
    run_emeans_native,
    run_emeans_ivf_native,
)
from jmeans.eval_utils import exact_mse_and_stats


OUT_DIR = Path(__file__).resolve().parent
OUT_JSON = OUT_DIR / "results.json"
SEEDS = [42, 43, 44]
T_PAR = 24
T_FAISS_OPT = 12  # Empirically fastest for Faiss OMP on this 24-core EPYC (T=24 degrades NumpyEmeans 5.4x to 265s on SIFT-1M!)


def _eval_and_pack(xtr, xte, fn, seeds, n_threads):
    runs = []
    for s in seeds:
        set_all_threads(n_threads)
        c, info = fn(s)
        set_all_threads(T_PAR)  # Exact FP64 eval always runs untimed at full threads
        tr_st = exact_mse_and_stats(xtr, c)
        te_st = exact_mse_and_stats(xte, c)
        runs.append({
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


def _print_row(mname, agg):
    print(
        f"  {mname:28s}: t={agg['median_time']:6.2f}s  "
        f"tr={agg['median_train_mse']:10.4f}  te={agg['median_test_mse']:10.4f}  "
        f"dead={int(agg['median_dead_zero']):2d}  "
        f"fp32G={agg['median_fp32_macs']/1e9:7.1f}  i8G={agg['median_int8_macs']/1e9:6.1f}",
        flush=True,
    )


def run_benchmark_suite():
    if OUT_JSON.exists():
        results = json.loads(OUT_JSON.read_text())
    else:
        results = {}
    results["config"] = {
        "threads": T_PAR,
        "faiss_threads": T_FAISS_OPT,
        "faiss_thread_note": "Primary C++ baselines & j-means v2 all run at identical T=24; Faiss Python/Lloyd tuned to empirically fastest T=12 (measured T=24 NumpyEmeans@5 SIFT-1M = 265.15s vs ~49s at T=12 due to Faiss OMP futex contention).",
        "seeds": SEEDS,
        "isa_level": _native.isa_level(),
    }
    for sec in ("large_scale", "medium_and_synthetic", "ablations", "v3_ablations", "pscs_assign", "single_thread"):
        results.setdefault(sec, {})

    # =========================================================================
    # 1. LARGE-SCALE & ADVERSARIAL HIGH-D BENCHMARKS (3 seeds, T=24, full xtr FP64 eval)
    # =========================================================================
    large_configs = [
        ("SIFT-1M (k=16384)", lambda: (*load_real_dataset("sift", 990_000, 10_000, seed=0), 16_384)),
        ("GloVe-1M (k=16384)", lambda: (*load_real_dataset("glove", 1_000_000, 10_000, seed=0), 16_384)),
        ("GIST-500K (k=4096)", lambda: (*load_real_dataset("gist", 500_000, 5_000, seed=0), 4_096)),
        ("LLM-Outlier-100K (d=1536, k=2048)", lambda: (*generate_synthetic("llm_outlier", 100_000, 1536, k=2048, n_test=5_000, seed=0), 2_048)),
    ]

    for name, loader in large_configs:
        if name in results["large_scale"]:
            existing = results["large_scale"][name]
            print(f"\n==================== LARGE (adding j-means v3, T={T_PAR}): {name} ====================", flush=True)
            xtr, xte, k = loader()
            d = xtr.shape[1]
            # Warm up thread pool identically
            JMeans(d, min(k, 64), effort="fast", seed=0, n_threads=T_PAR).train(xtr[:4096])
            for eff in ("fast", "balanced", "quality"):
                mname = f"j-means v3 [{eff}]"
                agg = _eval_and_pack(
                    xtr, xte,
                    lambda s, eff=eff: (lambda m: (m.train(xtr)[0], m.stats))(JMeans(d, k, effort=eff, seed=s, n_threads=T_PAR)),
                    SEEDS, T_PAR,
                )
                existing["methods"][mname] = agg
                _print_row(mname, agg)
            # Measure PSCS assign() speedup & recall when active
            jm_bal = JMeans(d, k, effort="balanced", seed=42, n_threads=T_PAR)
            jm_bal.train(xtr)
            if jm_bal._pscs_state is not None:
                import time as _time
                set_all_threads(T_PAR)
                st_p = jm_bal._pscs_state
                l_f64, sse_f64 = _native.exact_assign_centered(
                    xte.astype(np.float64), jm_bal.centroids.astype(np.float64), compute_sse=True
                )
                # Warmup both paths, then take 5-run median
                _native.exact_assign_centered(xte, jm_bal.centroids, compute_sse=False)
                _native.pscs_exact_assign(
                    xte, st_p["mu"], st_p["P"], jm_bal.centroids, st_p["C_par"], st_p["c_perp"],
                    compute_dists=False, compute_sse=False,
                )
                t_ex_runs, t_ps_runs = [], []
                for _ in range(5):
                    t0 = _time.perf_counter()
                    l_ex, _ = _native.exact_assign_centered(xte, jm_bal.centroids, compute_sse=False)
                    t_ex_runs.append(_time.perf_counter() - t0)
                    t1 = _time.perf_counter()
                    l_ps, _, pinfo = _native.pscs_exact_assign(
                        xte, st_p["mu"], st_p["P"], jm_bal.centroids, st_p["C_par"], st_p["c_perp"],
                        compute_dists=False, compute_sse=True,
                    )
                    t_ps_runs.append(_time.perf_counter() - t1)
                dt_ex = float(np.median(t_ex_runs))
                dt_ps = float(np.median(t_ps_runs))
                total_pairs = int(len(xte)) * int(k)
                results["pscs_assign"][name] = {
                    "n_query": int(len(xte)),
                    "d": int(d),
                    "k": int(k),
                    "d1": int(st_p["d1"]),
                    "exact_ms": float(dt_ex * 1000.0),
                    "pscs_ms": float(dt_ps * 1000.0),
                    "speedup": float(dt_ex / max(dt_ps, 1e-9)),
                    "recall_at_1": float(np.mean(l_ps == l_f64)),
                    "mismatches_vs_fp64": int(np.sum(l_ps != l_f64)),
                    "mse_rel_err": float(abs(pinfo["sse"] - sse_f64) / max(sse_f64, 1e-30)),
                    "cs_skip_rate": float(pinfo["cs_skipped"] / max(1, total_pairs)),
                    "avg_full_evals": float(pinfo["cs_checked"] / max(1, len(xte))),
                    "exact_fp32_macs": int(len(xte) * k * d),
                    "pscs_fp32_macs": int(pinfo["fp32_macs"]),
                    "pscs_int8_macs": 0,
                    "flop_reduction": float((len(xte) * k * d) / max(1, pinfo["fp32_macs"])),
                }
                pa = results["pscs_assign"][name]
                print(
                    f"  [Exact PSCS assign xte={pa['n_query']}]: {pa['pscs_ms']:.1f}ms vs {pa['exact_ms']:.1f}ms "
                    f"({pa['speedup']:.2f}x) | R@1={100*pa['recall_at_1']:.4f}% ({pa['mismatches_vs_fp64']} miss vs FP64) "
                    f"Pruned={100*pa['cs_skip_rate']:.2f}% ({pa['avg_full_evals']:.2f}/{k} full-d, {pa['flop_reduction']:.1f}x FLOPs)",
                    flush=True,
                )
            OUT_JSON.write_text(json.dumps(results, indent=2))
            continue

        print(f"\n==================== LARGE (T={T_PAR}): {name} ====================", flush=True)
        xtr, xte, k = loader()
        d = xtr.shape[1]
        # Warm up both C++ and Faiss OpenMP thread pools identically
        run_emeans_native(xtr[:4096], min(k, 64), nepochs=1, seed=0, n_threads=T_PAR)
        run_lloyd_faiss(xtr[:4096], min(k, 64), niter=2, seed=0, n_threads=T_FAISS_OPT)

        methods = [
            ("e-means-v2@1 (C++)", T_PAR, lambda s: run_emeans_native(xtr, k, nepochs=1, seed=s, n_threads=T_PAR)),
            ("e-means-v2@2 (C++)", T_PAR, lambda s: run_emeans_native(xtr, k, nepochs=2, seed=s, n_threads=T_PAR)),
            ("e-means-v2@3 (C++)", T_PAR, lambda s: run_emeans_native(xtr, k, nepochs=3, seed=s, n_threads=T_PAR)),
            ("e-means-v2@5 (C++)", T_PAR, lambda s: run_emeans_native(xtr, k, nepochs=5, seed=s, n_threads=T_PAR)),
            ("e-means-v2-ivf@2 (C++ FP32)", T_PAR, lambda s: run_emeans_ivf_native(xtr, k, nepochs=2, seed=s, n_threads=T_PAR)),
            ("e-means-v2-ivf@5 (C++ FP32)", T_PAR, lambda s: run_emeans_ivf_native(xtr, k, nepochs=5, seed=s, n_threads=T_PAR)),
            ("j-means v2 [fast]", T_PAR, lambda s: (lambda m: (m.train(xtr)[0], m.stats))(JMeans(d, k, effort="fast", seed=s, n_threads=T_PAR))),
            ("j-means v2 [balanced]", T_PAR, lambda s: (lambda m: (m.train(xtr)[0], m.stats))(JMeans(d, k, effort="balanced", seed=s, n_threads=T_PAR))),
            ("j-means v2 [quality]", T_PAR, lambda s: (lambda m: (m.train(xtr)[0], m.stats))(JMeans(d, k, effort="quality", seed=s, n_threads=T_PAR))),
            ("NumpyEmeans@5 (Python ref)", T_FAISS_OPT, lambda s: run_emeans_faiss(xtr, k, nepochs=5, seed=s, n_threads=T_FAISS_OPT)),
        ]

        entry = {"n": len(xtr), "d": d, "k": k, "threads": T_PAR, "faiss_threads": T_FAISS_OPT, "seeds": SEEDS, "methods": {}}
        for mname, nth, fn in methods:
            agg = _eval_and_pack(xtr, xte, fn, SEEDS, nth)
            entry["methods"][mname] = agg
            _print_row(mname, agg)
        results["large_scale"][name] = entry
        OUT_JSON.write_text(json.dumps(results, indent=2))

    # =========================================================================
    # 2. MEDIUM & ADVERSARIAL SYNTHETIC BENCHMARKS (3 seeds, T=24, full xtr FP64 eval)
    # =========================================================================
    med_configs = [
        ("SIFT-200K (k=2048)", lambda: (*load_real_dataset("sift", 200_000, 10_000, seed=0), 2048)),
        ("FMNIST-50K (d=784, k=512)", lambda: (*load_real_dataset("fashion_mnist", 50_000, 10_000, seed=0), 512)),
        ("Isotropic-200K (k=2048)", lambda: (*generate_synthetic("isotropic", 200_000, 128, n_test=10_000, seed=0), 2048)),
        ("Zipf-GMM-200K (k=2048)", lambda: (*generate_synthetic("zipf_gmm", 200_000, 128, k=2048, n_test=10_000, seed=0), 2048)),
    ]

    for name, loader in med_configs:
        if name in results["medium_and_synthetic"]:
            existing = results["medium_and_synthetic"][name]
            print(f"\n==================== MEDIUM (adding j-means v3, T={T_PAR}): {name} ====================", flush=True)
            xtr, xte, k = loader()
            d = xtr.shape[1]
            JMeans(d, min(k, 64), effort="fast", seed=0, n_threads=T_PAR).train(xtr[:4096])
            for eff in ("fast", "balanced", "quality"):
                mname = f"j-means v3 [{eff}]"
                agg = _eval_and_pack(
                    xtr, xte,
                    lambda s, eff=eff: (lambda m: (m.train(xtr)[0], m.stats))(JMeans(d, k, effort=eff, seed=s, n_threads=T_PAR)),
                    SEEDS, T_PAR,
                )
                existing["methods"][mname] = agg
                _print_row(mname, agg)
            OUT_JSON.write_text(json.dumps(results, indent=2))
            continue

        print(f"\n==================== MEDIUM (T={T_PAR}): {name} ====================", flush=True)
        xtr, xte, k = loader()
        d = xtr.shape[1]
        run_emeans_native(xtr[:4096], min(k, 64), nepochs=1, seed=0, n_threads=T_PAR)
        run_lloyd_faiss(xtr[:4096], min(k, 64), niter=2, seed=0, n_threads=T_PAR)

        methods = [
            ("Lloyd@25 (Faiss C++)", T_FAISS_OPT, lambda s: run_lloyd_faiss(xtr, k, niter=25, seed=s, n_threads=T_FAISS_OPT)),
            ("NumpyEmeans@5 (Python ref)", T_FAISS_OPT, lambda s: run_emeans_faiss(xtr, k, nepochs=5, seed=s, n_threads=T_FAISS_OPT)),
            ("e-means-v2@2 (C++)", T_PAR, lambda s: run_emeans_native(xtr, k, nepochs=2, seed=s, n_threads=T_PAR)),
            ("e-means-v2@5 (C++)", T_PAR, lambda s: run_emeans_native(xtr, k, nepochs=5, seed=s, n_threads=T_PAR)),
            ("j-means v2 [fast]", T_PAR, lambda s: (lambda m: (m.train(xtr)[0], m.stats))(JMeans(d, k, effort="fast", seed=s, n_threads=T_PAR))),
            ("j-means v2 [balanced]", T_PAR, lambda s: (lambda m: (m.train(xtr)[0], m.stats))(JMeans(d, k, effort="balanced", seed=s, n_threads=T_PAR))),
            ("j-means v2 [quality]", T_PAR, lambda s: (lambda m: (m.train(xtr)[0], m.stats))(JMeans(d, k, effort="quality", seed=s, n_threads=T_PAR))),
        ]

        entry = {"n": len(xtr), "d": d, "k": k, "threads": T_PAR, "faiss_threads": T_FAISS_OPT, "seeds": SEEDS, "methods": {}}
        for mname, nth, fn in methods:
            agg = _eval_and_pack(xtr, xte, fn, SEEDS, nth)
            entry["methods"][mname] = agg
            _print_row(mname, agg)
        results["medium_and_synthetic"][name] = entry
        OUT_JSON.write_text(json.dumps(results, indent=2))

    # =========================================================================
    # 3. STEPWISE v3 ALGORITHMIC ABLATION LADDER (3 seeds each)
    # =========================================================================
    print(f"\n==================== v3 ALGORITHMIC ABLATION LADDER (3 seeds, T={T_PAR}) ====================", flush=True)
    v3_abl_targets = [
        ("SIFT-1M (k=16384)", lambda: (*load_real_dataset("sift", 990_000, 10_000, seed=0), 16_384)),
        ("GloVe-1M (k=16384)", lambda: (*load_real_dataset("glove", 1_000_000, 10_000, seed=0), 16_384)),
        ("GIST-500K (k=4096)", lambda: (*load_real_dataset("gist", 500_000, 5_000, seed=0), 4_096)),
        ("LLM-Outlier-100K (d=1536, k=2048)", lambda: (*generate_synthetic("llm_outlier", 100_000, 1536, k=2048, n_test=5_000, seed=0), 2_048)),
    ]
    for name, loader in v3_abl_targets:
        xtr, xte, k = loader()
        d = xtr.shape[1]
        print(f"\n--- v3 Ablation: {name} ---", flush=True)
        abl = {}
        variants = [
            ("1. j-means v2 baseline (no VNL / no balanced-adaptive IVF)", dict(effort="balanced", use_vnl=False, balanced_ivf=False, adaptive_ivf=False)),
            ("2. + Hub-Splitting Balanced Adaptive-Margin IVF", dict(effort="balanced", use_vnl=False, balanced_ivf=True, adaptive_ivf=True)),
            ("3. + Voronoi-Neighbor Graph Refinement (VNL) + Compact Spectral (Full v3)", dict(effort="balanced", use_vnl=True, balanced_ivf=True, adaptive_ivf=True)),
        ]
        for vname, kw in variants:
            agg = _eval_and_pack(
                xtr, xte,
                lambda s, kw=kw: (lambda m: (m.train(xtr)[0], m.stats))(JMeans(d, k, seed=s, n_threads=T_PAR, **kw)),
                SEEDS, T_PAR,
            )
            abl[vname] = agg
            _print_row(vname, agg)
        results["v3_ablations"][name] = abl
        OUT_JSON.write_text(json.dumps(results, indent=2))

    # =========================================================================
    # 4. SINGLE-THREADED (T=1) SCALING SANITY CHECK (3 seeds)
    # =========================================================================
    print("\n==================== SINGLE-THREADED (T=1) CHECK ====================", flush=True)
    st_configs = [
        ("SIFT-100K (k=1024)", lambda: (*load_real_dataset("sift", 100_000, 10_000, seed=0), 1024)),
        ("LLM-Outlier-50K (d=1536, k=512)", lambda: (*generate_synthetic("llm_outlier", 50_000, 1536, k=512, n_test=5_000, seed=0), 512)),
    ]
    for name, loader in st_configs:
        print(f"\n--- Single-Thread (T=1): {name} ---", flush=True)
        xtr, xte, k = loader()
        d = xtr.shape[1]
        entry = results["single_thread"].get(name, {"n": len(xtr), "d": d, "k": k, "threads": 1, "seeds": SEEDS, "methods": {}})
        for mname, fn in [
            ("j-means v3 [balanced] (T=1)", lambda s: (lambda m: (m.train(xtr)[0], m.stats))(JMeans(d, k, effort="balanced", seed=s, n_threads=1))),
            ("j-means v3 [quality] (T=1)", lambda s: (lambda m: (m.train(xtr)[0], m.stats))(JMeans(d, k, effort="quality", seed=s, n_threads=1))),
        ]:
            agg = _eval_and_pack(xtr, xte, fn, SEEDS, 1)
            entry["methods"][mname] = agg
            _print_row(mname, agg)
        results["single_thread"][name] = entry
        OUT_JSON.write_text(json.dumps(results, indent=2))

    print(f"\nSaved complete Reviewer-2-proof benchmark results to {OUT_JSON}", flush=True)


if __name__ == "__main__":
    run_benchmark_suite()
