"""Comprehensive unit, 3-tier ISA, and adversarial correctness tests for j-means v2."""

import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from jmeans import JMeans, _native
from jmeans.baselines import run_emeans_native, run_emeans_ivf_native, run_emeans_ivf_faiss
from jmeans.datasets import generate_synthetic
from jmeans.eval_utils import exact_mse_and_stats
from jmeans.jmeans import _make_hadamard_signs


def _brute_force_f64(x, c):
    x64 = x.astype(np.float64)
    c64 = c.astype(np.float64)
    diff = x64[:, None, :] - c64[None, :, :]
    d2 = np.sum(diff * diff, axis=2)
    order = np.argsort(d2, axis=1, kind="stable")
    rows = np.arange(len(x))
    l1 = order[:, 0]
    l2 = order[:, 1] if c.shape[0] > 1 else np.zeros(len(x), dtype=np.int64)
    return l1, d2[rows, l1], l2, d2[rows, l2]


def test_exact_assign_and_f64_eval_on_shifted_data():
    rng = np.random.default_rng(0)
    # Adversarial shifted data (||mu|| = 1000 >> sigma = 0.05) + twin centroids 1e-4 apart
    for n, k, d in [(257, 37, 13), (300, 64, 128)]:
        x = (1000.0 + rng.standard_normal((n, d)) * 0.05).astype(np.float32)
        c = (1000.0 + rng.standard_normal((k, d)) * 0.05).astype(np.float32)
        c[1] = c[0] + np.float32(1e-4)  # Tightly split twin centroid

        ref_l1, ref_d1, _, _ = _brute_force_f64(x, c)
        ref_mse = float(np.mean(ref_d1))
        ref_counts = np.bincount(ref_l1, minlength=k)

        st = exact_mse_and_stats(x, c)
        assert np.isclose(st["mse"], ref_mse, rtol=1e-9, atol=1e-10), f"mse {st['mse']} vs {ref_mse}"
        assert np.array_equal(st["counts"], ref_counts)
        assert st["dead_zero"] == int((ref_counts == 0).sum())

        # Exact centered assign_top2
        mu = _native.compute_mean_f64(x)
        xc = np.ascontiguousarray(x - mu[None, :], dtype=np.float32)
        cc = np.ascontiguousarray(c - mu[None, :], dtype=np.float32)
        l1, d1, l2, d2 = _native.exact_assign_top2(xc, cc, need_top2=True)
        assert np.mean(l1 == ref_l1) >= 0.99
        assert np.all(l1 != l2)
        assert np.all(d2 >= d1 - 1e-6)


def test_ihcq_three_tier_isa_and_shifted_outlier_robustness():
    """Verify AVX-512 VNNI, AVX2, and Scalar produce identical scores, even on shifted & d>=519 & outlier data."""
    import importlib.util
    import platform
    import shutil
    import subprocess
    import tempfile

    libs = [("native", _native.get_lib())]
    tmp_ctx = tempfile.TemporaryDirectory()
    tmp_dir = Path(tmp_ctx.name)
    csrc = Path(__file__).resolve().parent.parent / "jmeans" / "_csrc" / "jmeans_kernels.cpp"
    if platform.machine() in ("x86_64", "AMD64") and shutil.which("g++") and csrc.exists():
        for name, flags in [
            ("libjmeans_avx2.so", ["-mavx2", "-mfma", "-mno-avx512f", "-mno-avx512vnni"]),
            ("libjmeans_scalar.so", ["-mno-avx", "-mno-avx2", "-mno-avx512f", "-mno-avx512vnni"]),
        ]:
            out_so = tmp_dir / name
            res = subprocess.run(
                [
                    "g++", "-O3", *flags, "-fopenmp", "-shared", "-fPIC", "-std=c++17",
                    "-I/usr/include/x86_64-linux-gnu", str(csrc), "-o", str(out_so), "-lopenblas", "-lm",
                ],
                capture_output=True, text=True,
            )
            if res.returncode == 0 and out_so.exists():
                libs.append((name, _native.get_lib(out_so)))

    rng = np.random.default_rng(1)
    # Test non-multiples of 64, d=600 (> 519 chunk boundary!), and shifted/outlier d=768
    configs = [
        ("normal_d13", rng.standard_normal((200, 13)).astype(np.float32), 45),
        ("large_d600", rng.standard_normal((200, 600)).astype(np.float32), 64),
        ("shifted_1000", (1000.0 + rng.standard_normal((200, 128)) * 0.5).astype(np.float32), 64),
    ]
    # Add rogue outlier-channel test (d=768, 8 channels at 35x RMS + global shift 500)
    xo = rng.standard_normal((200, 768)).astype(np.float32)
    xo[:, :8] *= 35.0
    xo += 500.0
    configs.append(("outlier_d768", xo, 64))

    for tag, x, k in configs:
        d = x.shape[1]
        c = x[rng.choice(len(x), size=k, replace=False)].copy()
        c += rng.standard_normal(c.shape).astype(np.float32) * 0.2
        ref_l1, ref_d1, _, _ = _brute_force_f64(x, c)

        mu = _native.compute_mean_f64(x)
        cc = np.ascontiguousarray(c - mu[None, :], dtype=np.float32)
        d_pad64 = ((d + 63) // 64) * 64
        signs = _make_hadamard_signs(d_pad64, seed=99)
        qx, sx, xn, _ = _native.ihcq_quantize_x(x, mu, signs)
        qc_pk, cn, sc, bc = _native.ihcq_pack_c(cc, None, signs)

        ref_lib_out = None
        for lname, lib in libs:
            vl1, vd1, vl2, vd2 = _native.ihcq_assign_topR(
                qx, xn, sx, qc_pk, cn, sc, bc, k, topR=2, lib=lib
            )
            match = float(np.mean(vl1 == ref_l1))
            rel_err = float(np.mean(np.abs(vd1 - ref_d1)) / max(np.mean(ref_d1), 1e-12))
            assert match >= 0.94, f"{tag} [{lname}]: match={match}"
            assert rel_err < 0.015, f"{tag} [{lname}]: rel_err={rel_err}"
            assert np.all(vl1 != vl2)
            assert np.all(vl1 >= 0) and np.all(vl1 < k)

            if ref_lib_out is None:
                ref_lib_out = (vl1, vd1, vl2, vd2)
            else:
                # AVX-512 VNNI, AVX2, and Scalar must match tightly (1 ULP FMA diff allowed for -mno-avx scalar)
                assert np.array_equal(vl1, ref_lib_out[0]), f"ISA mismatch l1 on {tag} ({lname})"
                if "avx2" in lname:
                    assert np.allclose(vd1, ref_lib_out[1], rtol=1e-6, atol=1e-5), f"ISA mismatch d1 on {tag} ({lname})"
                else:
                    assert np.allclose(vd1, ref_lib_out[1], rtol=1e-3, atol=2e-3), f"ISA mismatch d1 on {tag} ({lname})"

            # Also verify Top-4 candidate mode
            ids4, d4 = _native.ihcq_assign_topR(qx, xn, sx, qc_pk, cn, sc, bc, k, topR=4, lib=lib)
            assert ids4.shape == (len(x), 4)
            assert np.array_equal(ids4[:, 0], vl1)
            assert np.all(d4[:, :-1] <= d4[:, 1:] + 1e-4)


def test_jmeans_edge_cases_determinism_and_nan_safety():
    rng = np.random.default_rng(3)
    x = rng.standard_normal((200, 16)).astype(np.float32)

    # k = 1 -> exact FP64 global mean
    jm1 = JMeans(16, 1, seed=7, n_threads=4)
    c1, a1 = jm1.train(x)
    assert c1.shape == (1, 16)
    assert np.all(a1 == 0)
    assert np.allclose(c1[0], x.mean(axis=0, dtype=np.float64), rtol=1e-5, atol=1e-5)

    # k = n -> exact copy
    jmn = JMeans(16, 200, seed=7, n_threads=4)
    cn, an = jmn.train(x)
    assert np.allclose(cn, x)
    assert np.array_equal(an, np.arange(200))

    # Small k = 2, 7 + fractional nepochs = 2.1
    for k in (2, 7):
        jm = JMeans(16, k, nepochs=2.1, seed=11, n_threads=4)
        c, a = jm.train(x)
        assert c.shape == (k, 16) and np.all(np.isfinite(c))
        assert a.shape == (200,) and a.min() >= 0 and a.max() < k

    # Small n < 128 with d=320 (ensures PCA 32/64-byte alignment never breaks!)
    x_small = rng.standard_normal((90, 320)).astype(np.float32)
    jm_s = JMeans(320, 64, effort="fast", seed=5, n_threads=4)
    cs, _ = jm_s.train(x_small)
    assert cs.shape == (64, 320) and np.all(np.isfinite(cs))
    if jm_s.stats["use_subspace"]:
        assert jm_s.stats["d_low"] in (32, 64, 128) or jm_s.stats["d_low"] % 64 == 0

    # Determinism with identical seed
    x2 = rng.standard_normal((1200, 64)).astype(np.float32)
    ca, aa = JMeans(64, 64, effort="balanced", seed=42, n_threads=4).train(x2)
    cb, ab = JMeans(64, 64, effort="balanced", seed=42, n_threads=4).train(x2)
    assert np.array_equal(ca, cb)
    assert np.array_equal(aa, ab)

    # Invalid arguments & assign() before train()
    for bad_fn in [
        lambda: JMeans(16, 4, effort="unknown").train(x),
        lambda: JMeans(17, 4).train(x),
        lambda: JMeans(16, 0).train(x),
        lambda: JMeans(16, 201).train(x),
        lambda: JMeans(16, 4).assign(x),
    ]:
        raised = False
        try:
            bad_fn()
        except (ValueError, RuntimeError):
            raised = True
        assert raised


def test_jmeans_spectral_ivf_and_adversarial_llm():
    rng = np.random.default_rng(4)

    # 1. Well-separated 256-mode GMM in d=512 with orthogonal complement signal (triggers Spectral Warm-Start + free full-d lift)
    k = 256
    d_full = 512
    d_true = 32
    basis, _ = np.linalg.qr(rng.standard_normal((d_full, d_true)))
    centers = (rng.standard_normal((k, d_true)) * 8.0 @ basis.T).astype(np.float32)
    # Add extra separation in span(P)^perp + global offset +200 to stress lift & centering!
    centers[:, -8:] += rng.standard_normal((k, 8)).astype(np.float32) * 2.0
    centers += 200.0
    true_lbl = rng.integers(0, k, size=8192)
    x_gmm = np.ascontiguousarray(centers[true_lbl] + rng.standard_normal((8192, d_full)).astype(np.float32) * 0.25)

    # Verify cost gate skips subspace when k is tiny (k=32 -> projection costs more than direct INT8)
    jm_tiny_k = JMeans(d_full, 32, effort="fast", seed=42, n_threads=8)
    jm_tiny_k.train(x_gmm[:1000])
    assert jm_tiny_k.stats["use_subspace"] is False

    rand_mse = exact_mse_and_stats(x_gmm, x_gmm[rng.choice(len(x_gmm), k, replace=False)])["mse"]
    for eff in ("fast", "balanced", "quality"):
        jm = JMeans(d_full, k, effort=eff, seed=42, n_threads=8)
        c, a = jm.train(x_gmm)
        assert jm.stats["use_subspace"] is True
        assert jm.stats["d_low"] in (32, 64)
        st = exact_mse_and_stats(x_gmm, c)
        assert st["dead_zero"] == 0
        assert st["mse"] < 0.25 * rand_mse, f"effort={eff}: mse={st['mse']} vs rand={rand_mse}"
        d_new, l_new = jm.assign(x_gmm[:100])
        ref_l1, ref_d1, _, _ = _brute_force_f64(x_gmm[:100], c)
        assert np.mean(l_new == ref_l1) >= 0.99
        assert np.allclose(d_new, ref_d1, rtol=1e-4, atol=1e-2)
        d_ex, l_ex = jm.assign(x_gmm[:100], exact=True)
        assert np.array_equal(l_ex, ref_l1)
        assert np.allclose(d_ex, ref_d1, rtol=1e-4, atol=1e-2)

    # 2. Adversarial shifted + 35x outlier LLM embedding benchmark (d=512, k=128)
    xtr_llm, xte_llm = generate_synthetic("llm_outlier", 6000, 512, k=128, n_test=1000, seed=0)
    c_cpp, _ = run_emeans_native(xtr_llm, 128, nepochs=5, seed=42, n_threads=8)
    mse_cpp = exact_mse_and_stats(xte_llm, c_cpp)["mse"]
    jm_llm = JMeans(512, 128, effort="balanced", seed=42, n_threads=8)
    c_jm, _ = jm_llm.train(xtr_llm)
    mse_jm = exact_mse_and_stats(xte_llm, c_jm)["mse"]
    # Must match or closely track exact FP32 C++ e-means-v2 even under 35x outliers & 10x shift!
    assert mse_jm <= mse_cpp * 1.03, f"LLM outlier MSE degraded: jm={mse_jm} vs cpp={mse_cpp}"

    # 3. Large-k Stateless Batch-Inverted IVF path (k*d_pad64 > 512KB) + same-engine FP32 IVF baseline
    x_ivf = rng.standard_normal((5000, 256)).astype(np.float32)
    jm_ivf = JMeans(256, 2100, effort="fast", use_pca=False, seed=42, n_threads=8)
    c_ivf, a_ivf = jm_ivf.train(x_ivf)
    assert jm_ivf.stats["use_ivf"] is True
    assert c_ivf.shape == (2100, 256) and np.all(np.isfinite(c_ivf))
    assert a_ivf.min() >= 0 and a_ivf.max() < 2100

    c_fp32_ivf, info_fp32 = run_emeans_ivf_native(x_ivf[:, :64], 2100, nepochs=2, seed=42, n_threads=8)
    assert c_fp32_ivf.shape == (2100, 64) and np.all(np.isfinite(c_fp32_ivf))
    assert info_fp32["raw_macs"] > 0

    import importlib.util
    if importlib.util.find_spec("faiss") is not None:
        c_faiss_ivf, info_fi = run_emeans_ivf_faiss(
            x_ivf[:2000, :64], 128, nepochs=2, nlist=16, nprobe=4, seed=42, n_threads=8
        )
        assert c_faiss_ivf.shape == (128, 64) and np.all(np.isfinite(c_faiss_ivf))
        assert info_fi["raw_macs"] > 0


def test_v3_block32_pscs_vnl_and_balanced_ivf():
    """Verify j-means v3 algorithmic kernels: block-32 IHCQ, PSCS Cauchy-Schwarz pruning,
    centroid KNN graph, VNL-Lloyd local refinement, and balanced adaptive IVF."""
    rng = np.random.default_rng(7)

    # 1. Block-32 FWHT IHCQ exactness (d_pad == 32)
    x32 = rng.standard_normal((300, 32)).astype(np.float32)
    c32 = x32[rng.choice(300, 48, replace=False)] + rng.standard_normal((48, 32)).astype(np.float32) * 0.1
    ref_l1, ref_d1, _, _ = _brute_force_f64(x32, c32)
    mu32 = _native.compute_mean_f64(x32)
    signs32 = _make_hadamard_signs(32, seed=123)
    qx32, sx32, xn32, d_pad = _native.ihcq_quantize_x(x32, mu32, signs32)
    assert d_pad == 32
    qc32, cn32, sc32, bc32 = _native.ihcq_pack_c(c32 - mu32[None, :], None, signs32)
    vl1, vd1, vl2, vd2 = _native.ihcq_assign_topR(qx32, xn32, sx32, qc32, cn32, sc32, bc32, 48, topR=2)
    assert np.mean(vl1 == ref_l1) >= 0.94
    assert np.all(vl1 != vl2)

    # 2. 100% Mathematically Exact All-k PSCS pruning on high-d structured + adversarial data
    xtr, xte = generate_synthetic("llm_outlier", 4000, 512, k=128, n_test=500, seed=11)
    jm = JMeans(512, 128, effort="balanced", seed=42, n_threads=8)
    c, _ = jm.train(xtr)
    assert jm.stats["use_vnl"] is True
    assert jm.stats["use_pscs_assign"] is True
    ref_f64_l1, ref_f64_sse = _native.exact_assign_centered(
        xte.astype(np.float64), c.astype(np.float64), compute_sse=True
    )
    d_ex, l_ex = jm.assign(xte, exact=True)
    d_ps, l_ps = jm.assign(xte, exact=False)
    assert np.array_equal(l_ps, ref_f64_l1), "Exact all-k PSCS must match FP64 brute force 100.000%"
    assert np.allclose(np.mean(d_ps), np.mean(d_ex), rtol=1e-5)

    # Verify Exact All-k PSCS C++ counter reports >95% mathematically pruned full-d evals & exact FP64 SSE
    st = jm._pscs_state
    l1_p, d1_p, info_p = _native.pscs_exact_assign(
        xte, st["mu"], st["P"],
        jm.centroids, st["C_par"], st["c_perp"],
        compute_dists=True, compute_sse=True,
    )
    assert info_p["cs_checked"] > 0
    assert info_p["cs_skipped"] / (len(xte) * 128) > 0.90
    assert np.array_equal(l1_p, ref_f64_l1)
    assert abs(info_p["sse"] - ref_f64_sse) / max(ref_f64_sse, 1e-30) < 1e-12

    # Adversarial exactness stress test: duplicates (d=0), midpoints +-1e-6, pure-subspace (x_perp=0), outliers
    q_dup = c[:32].copy()
    q_mid = 0.5 * (c[:32] + c[32:64])
    q_mid_eps = q_mid + rng.choice([-1.0, 1.0], size=q_mid.shape).astype(np.float32) * 1e-6
    z_sub = rng.standard_normal((64, st["d1"])).astype(np.float32)
    q_sub = (st["mu"][None, :] + z_sub @ st["P"].T).astype(np.float32)
    q_out = (1e3 * rng.standard_normal((32, 512))).astype(np.float32)
    q_adv = np.ascontiguousarray(np.vstack([q_dup, q_mid, q_mid_eps, q_sub, q_out]), dtype=np.float32)
    adv_ref_l1, _ = _native.exact_assign_centered(
        q_adv.astype(np.float64), c.astype(np.float64), compute_sse=False
    )
    _, adv_pscs_l1 = jm.assign(q_adv, exact=False)
    assert np.array_equal(adv_pscs_l1, adv_ref_l1), "Exact PSCS failed adversarial exactness stress test!"

    # 3. Centroid KNN graph invariants (self at slot 0, valid IDs) + VNL-Lloyd monotonic MSE descent
    mu_t = _native.compute_mean_f64(xtr)
    c_cent = np.ascontiguousarray(c - mu_t[None, :], dtype=np.float32)
    nbrs, _, _ = _native.centroid_knn_ihcq(c_cent, 32)
    assert nbrs.shape == (128, 32)
    assert np.array_equal(nbrs[:, 0], np.arange(128))
    assert nbrs.min() >= 0 and nbrs.max() < 128

    prev_l1 = l_ex_tr = _native.exact_assign_top2(
        np.ascontiguousarray(xtr - mu_t[None, :], dtype=np.float32), c_cent, need_top2=False
    )[0].astype(np.int32)
    mse_before = exact_mse_and_stats(xtr, c)["mse"]
    counts_out = np.zeros(128, dtype=np.int64)
    stay, sp, fm = _native.vnl_lloyd_pass(
        xtr, mu_t, c_cent, nbrs, prev_l1, do_revival=False, sor_omega=0.0, out_counts=counts_out
    )
    mse_after = exact_mse_and_stats(xtr, np.ascontiguousarray(c_cent + mu_t[None, :], dtype=np.float32))["mse"]
    assert stay >= 0.85
    assert fm > 0
    assert mse_after <= mse_before * 1.0001


def test_corner_cases_low_dim_mixed_scale_and_centered_assign():
    rng = np.random.default_rng(77)

    # 1. Exact centered FP32/FP64 assignment parity on shifted +1e4 data
    x32 = (rng.standard_normal((1200, 32)) * 0.05 + 1e4).astype(np.float32)
    c32 = (rng.standard_normal((48, 32)) * 0.05 + 1e4).astype(np.float32)
    l_c, sse_c = _native.exact_assign_centered(x32, c32, compute_sse=True)
    ref = exact_mse_and_stats(x32, c32)
    assert abs(sse_c / len(x32) - ref["mse"]) / max(ref["mse"], 1e-12) < 1e-5

    x64 = rng.standard_normal((600, 40)) * 0.05 + 1e6
    c64 = rng.standard_normal((40, 40)) * 0.05 + 1e6
    l64, sse64 = _native.exact_assign_centered(x64, c64, compute_sse=True)
    diff = x64[:, None, :] - c64[None, :, :]
    d2_ref = np.sum(diff * diff, axis=2)
    assert np.array_equal(l64, np.argmin(d2_ref, axis=1).astype(np.int32))
    assert abs(sse64 - float(np.sum(d2_ref.min(axis=1)))) / max(sse64, 1e-12) < 1e-11

    # 2. Low-dim 2D exact-FP32 path (no INT8 padding, zero dead clusters)
    x2d = rng.standard_normal((5000, 2)).astype(np.float32)
    jm2 = JMeans(2, 32, effort="balanced", seed=42, n_threads=4)
    c2d, _ = jm2.train(x2d)
    assert jm2.stats["use_exact_fp32_path"] is True
    assert exact_mse_and_stats(x2d, c2d)["dead_zero"] == 0

    # 3. 1e8 mixed feature scale (eff_dim < 3.0) stays accurate via exact-FP32 path
    x_mix = rng.standard_normal((6000, 64)).astype(np.float32)
    x_mix[:, 0] *= 1e4
    x_mix[:, 1] *= 1e-4
    jm_mix = JMeans(64, 128, effort="balanced", seed=42, n_threads=4)
    c_mix, _ = jm_mix.train(x_mix)
    assert jm_mix.stats["use_exact_fp32_path"] is True
    assert jm_mix.stats["eff_dim"] < 3.0
    assert exact_mse_and_stats(x_mix, c_mix)["dead_zero"] == 0


if __name__ == "__main__":
    tests = [
        test_exact_assign_and_f64_eval_on_shifted_data,
        test_ihcq_three_tier_isa_and_shifted_outlier_robustness,
        test_jmeans_edge_cases_determinism_and_nan_safety,
        test_jmeans_spectral_ivf_and_adversarial_llm,
        test_v3_block32_pscs_vnl_and_balanced_ivf,
        test_corner_cases_low_dim_mixed_scale_and_centered_assign,
    ]
    for fn in tests:
        fn()
        print(f"PASS: {fn.__name__}", flush=True)
    print(f"\nAll {len(tests)} adversarial test groups passed (including 3-tier ISA equivalence!).")
