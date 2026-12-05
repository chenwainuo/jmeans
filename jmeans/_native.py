"""ctypes loader and auto-compiler for the jmeans v2 C++/OpenMP/CBLAS/3-tier SIMD backend."""

import ctypes
import os
from pathlib import Path
import platform
import subprocess
import sys
import numpy as np

_PKG_DIR = Path(__file__).resolve().parent
_CSRC = _PKG_DIR / "_csrc" / "jmeans_kernels.cpp"
_EXT = ".dylib" if sys.platform == "darwin" else ".so"
_LIB_PATH = _PKG_DIR / "_csrc" / f"libjmeans{_EXT}"

_LIB = None


def _find_prebuilt_lib() -> Path | None:
    if _LIB_PATH.exists():
        if not _CSRC.exists() or _LIB_PATH.stat().st_mtime >= _CSRC.stat().st_mtime:
            return _LIB_PATH
    csrc_dir = _PKG_DIR / "_csrc"
    if csrc_dir.exists():
        for cand in sorted(csrc_dir.glob(f"libjmeans*{_EXT}")):
            if not _CSRC.exists() or cand.stat().st_mtime >= _CSRC.stat().st_mtime:
                return cand
    cache_lib = Path.home() / ".cache" / "jmeans" / f"libjmeans{_EXT}"
    if cache_lib.exists() and (not _CSRC.exists() or cache_lib.stat().st_mtime >= _CSRC.stat().st_mtime):
        return cache_lib
    return None


def _ensure_compiled(force=False) -> Path:
    if not force:
        found = _find_prebuilt_lib()
        if found is not None:
            return found
    if not _CSRC.exists():
        raise RuntimeError(f"Prebuilt library not found and C++ source missing at {_CSRC}")

    out_path = _LIB_PATH
    if not os.access(out_path.parent, os.W_OK):
        out_path = Path.home() / ".cache" / "jmeans" / f"libjmeans{_EXT}"
        out_path.parent.mkdir(parents=True, exist_ok=True)

    cxx = os.environ.get("CXX", "g++")
    arch_flags = []
    if os.environ.get("JMEANS_PORTABLE", "0") != "1":
        if platform.machine() in ("x86_64", "AMD64", "aarch64", "arm64"):
            arch_flags = ["-march=native"]
    elif platform.machine() in ("x86_64", "AMD64"):
        arch_flags = ["-mavx2", "-mfma"]

    inc_dirs = [
        "/usr/include/x86_64-linux-gnu",
        "/usr/include/openblas",
        "/usr/local/include",
        "/opt/homebrew/include",
    ]
    inc_flags = [f"-I{d}" for d in inc_dirs if os.path.isdir(d)]

    if sys.platform == "darwin":
        link_flags = ["-framework", "Accelerate", "-lm"]
        omp_flags = ["-Xpreprocessor", "-fopenmp", "-lomp"]
    else:
        link_flags = ["-lopenblas", "-lm"]
        omp_flags = ["-fopenmp"]

    cmd = [
        cxx,
        "-O3",
        *arch_flags,
        *omp_flags,
        "-shared",
        "-fPIC",
        "-std=c++17",
        *inc_flags,
        str(_CSRC),
        "-o",
        str(out_path),
        *link_flags,
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(
            f"Failed to compile jmeans_kernels.cpp:\nCMD: {' '.join(cmd)}\nSTDERR:\n{res.stderr}"
        )
    return out_path


def _check_rc(rc, name):
    if rc != 0:
        raise RuntimeError(f"Native kernel {name} returned error code {rc}")


def get_lib(lib_path=None):
    global _LIB
    if lib_path is None and _LIB is not None:
        return _LIB
    if lib_path is None:
        path = str(_ensure_compiled())
    else:
        path = str(lib_path)

    lib = ctypes.CDLL(path)

    c_f32_p = ctypes.POINTER(ctypes.c_float)
    c_f64_p = ctypes.POINTER(ctypes.c_double)
    c_i32_p = ctypes.POINTER(ctypes.c_int32)
    c_i64_p = ctypes.POINTER(ctypes.c_int64)
    c_u8_p = ctypes.POINTER(ctypes.c_uint8)
    c_i8_p = ctypes.POINTER(ctypes.c_int8)

    lib.jm_set_num_threads.argtypes = [ctypes.c_int]
    lib.jm_set_num_threads.restype = None

    lib.jm_isa_level.argtypes = []
    lib.jm_isa_level.restype = ctypes.c_int

    lib.jm_compute_mean_f64.argtypes = [c_f32_p, ctypes.c_int64, ctypes.c_int, c_f32_p]
    lib.jm_compute_mean_f64.restype = ctypes.c_int

    lib.jm_row_norms_sq.argtypes = [c_f32_p, ctypes.c_int64, ctypes.c_int, c_f32_p]
    lib.jm_row_norms_sq.restype = ctypes.c_int

    lib.jm_project_subspace.argtypes = [
        c_f32_p, ctypes.c_int64, ctypes.c_int,
        c_f32_p, c_f32_p, ctypes.c_int,
        c_f32_p,
    ]
    lib.jm_project_subspace.restype = ctypes.c_int

    lib.jm_exact_assign_top2.argtypes = [
        c_f32_p, c_f32_p, c_i64_p, ctypes.c_int64, ctypes.c_int,
        c_f32_p, c_f32_p, ctypes.c_int32,
        ctypes.c_int,
        c_i32_p, c_f32_p,
        c_i32_p, c_f32_p,
    ]
    lib.jm_exact_assign_top2.restype = ctypes.c_int

    lib.jm_exact_assign_topk.argtypes = [
        c_f32_p, c_f32_p, ctypes.c_int64, ctypes.c_int,
        c_f32_p, c_f32_p, ctypes.c_int32,
        ctypes.c_int32,
        c_i32_p, c_f32_p,
    ]
    lib.jm_exact_assign_topk.restype = ctypes.c_int

    lib.jm_exact_eval_f64.argtypes = [
        c_f32_p, ctypes.c_int64, ctypes.c_int,
        c_f32_p, ctypes.c_int32,
        c_f64_p, c_i64_p,
    ]
    lib.jm_exact_eval_f64.restype = ctypes.c_int

    lib.jm_ihcq_quantize_x.argtypes = [
        c_f32_p, c_f32_p, ctypes.c_int64, ctypes.c_int, ctypes.c_int,
        c_f32_p, c_u8_p, c_f32_p, c_f32_p,
    ]
    lib.jm_ihcq_quantize_x.restype = ctypes.c_int

    lib.jm_ihcq_pack_c.argtypes = [
        c_f32_p, c_f32_p, ctypes.c_int32, ctypes.c_int, ctypes.c_int,
        c_f32_p, c_i8_p, c_f32_p, c_f32_p, c_f32_p,
    ]
    lib.jm_ihcq_pack_c.restype = ctypes.c_int

    lib.jm_ihcq_assign_topR.argtypes = [
        c_u8_p, c_f32_p, c_f32_p, c_i64_p, ctypes.c_int64, ctypes.c_int,
        c_i8_p, c_f32_p, c_f32_p, c_f32_p,
        ctypes.c_int32, ctypes.c_int32,
        c_i32_p, c_f32_p, c_i32_p, c_f32_p,
    ]
    lib.jm_ihcq_assign_topR.restype = ctypes.c_int

    lib.jm_batch_sums_counts.argtypes = [
        c_f32_p, ctypes.c_int64, ctypes.c_int,
        c_i32_p, ctypes.c_int32,
        c_f32_p, c_f32_p,
    ]
    lib.jm_batch_sums_counts.restype = ctypes.c_int

    lib.jm_batch_accumulate_v2.argtypes = [
        c_f32_p, c_i64_p, ctypes.c_int64, ctypes.c_int,
        c_i32_p, c_f32_p, c_f32_p,
        c_f32_p, c_f32_p, ctypes.c_int32,
        ctypes.c_int,
        c_f32_p, c_f32_p, c_f64_p, c_f32_p,
    ]
    lib.jm_batch_accumulate_v2.restype = ctypes.c_int

    lib.jm_fp32_ivf_assign_top2.argtypes = [
        c_f32_p, c_f32_p, c_i64_p, ctypes.c_int64, ctypes.c_int,
        c_f32_p, c_f32_p, ctypes.c_int32,
        c_f32_p, c_f32_p, ctypes.c_int32,
        c_i32_p, c_i32_p, ctypes.c_int32,
        c_i32_p, c_f32_p, c_i32_p, c_f32_p,
        c_i64_p,
    ]
    lib.jm_fp32_ivf_assign_top2.restype = ctypes.c_int

    lib.jm_jmeans_v2_epoch.argtypes = [
        c_f32_p, c_f32_p, c_u8_p, c_f32_p, c_f32_p, c_f32_p,
        ctypes.c_int64, ctypes.c_int, ctypes.c_int,
        c_i64_p, ctypes.c_int64, ctypes.c_int64,
        c_f32_p, c_f32_p, c_f64_p, c_f32_p, c_f32_p, c_f64_p, c_u8_p,
        ctypes.c_int32,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_double, ctypes.c_int64, c_i64_p,
        c_f32_p, c_f32_p, ctypes.c_int32, ctypes.c_int32,
        ctypes.c_double, ctypes.c_int32, ctypes.c_int32,
        c_f32_p, c_f32_p, ctypes.c_int, c_f64_p, c_i64_p,
        c_f64_p, c_i64_p, c_i64_p,
        c_i32_p, c_i32_p, c_i64_p, c_i64_p,
    ]
    lib.jm_jmeans_v2_epoch.restype = ctypes.c_int

    if lib_path is None:
        _LIB = lib
    return lib


def _f32_p(arr):
    return ctypes.POINTER(ctypes.c_float)() if arr is None else arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float))


def _f64_p(arr):
    return ctypes.POINTER(ctypes.c_double)() if arr is None else arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double))


def _i32_p(arr):
    return ctypes.POINTER(ctypes.c_int32)() if arr is None else arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))


def _i64_p(arr):
    return ctypes.POINTER(ctypes.c_int64)() if arr is None else arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int64))


def _u8_p(arr):
    return ctypes.POINTER(ctypes.c_uint8)() if arr is None else arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))


def _i8_p(arr):
    return ctypes.POINTER(ctypes.c_int8)() if arr is None else arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int8))


def set_num_threads(n_threads):
    get_lib().jm_set_num_threads(int(n_threads))


def isa_level():
    return int(get_lib().jm_isa_level())


def compute_mean_f64(x):
    x = np.ascontiguousarray(x, dtype=np.float32)
    out = np.empty(x.shape[1], dtype=np.float32)
    _check_rc(get_lib().jm_compute_mean_f64(_f32_p(x), x.shape[0], x.shape[1], _f32_p(out)), "jm_compute_mean_f64")
    return out


def row_norms_sq(x):
    x = np.ascontiguousarray(x, dtype=np.float32)
    out = np.empty(x.shape[0], dtype=np.float32)
    _check_rc(get_lib().jm_row_norms_sq(_f32_p(x), x.shape[0], x.shape[1], _f32_p(out)), "jm_row_norms_sq")
    return out


def project_subspace(x, mu, P):
    x = np.ascontiguousarray(x, dtype=np.float32)
    mu_c = None if mu is None else np.ascontiguousarray(mu, dtype=np.float32)
    P = np.ascontiguousarray(P, dtype=np.float32)
    n, d = x.shape
    d_proj = P.shape[1]
    out = np.empty((n, d_proj), dtype=np.float32)
    _check_rc(
        get_lib().jm_project_subspace(_f32_p(x), n, d, _f32_p(mu_c), _f32_p(P), d_proj, _f32_p(out)),
        "jm_project_subspace",
    )
    return out


def exact_assign_top2(x, c, x_norms=None, c_norms=None, need_top2=True, row_ids=None):
    x = np.ascontiguousarray(x, dtype=np.float32)
    c = np.ascontiguousarray(c, dtype=np.float32)
    d = x.shape[1]
    n = x.shape[0] if row_ids is None else len(row_ids)
    k = c.shape[0]
    c_norms = row_norms_sq(c) if c_norms is None else np.ascontiguousarray(c_norms, dtype=np.float32)
    if x_norms is not None:
        x_norms = np.ascontiguousarray(x_norms, dtype=np.float32)
    if row_ids is not None:
        row_ids = np.ascontiguousarray(row_ids, dtype=np.int64)
    l1 = np.empty(n, dtype=np.int32)
    d1 = np.empty(n, dtype=np.float32)
    l2 = np.empty(n, dtype=np.int32) if need_top2 else None
    d2 = np.empty(n, dtype=np.float32) if need_top2 else None
    _check_rc(
        get_lib().jm_exact_assign_top2(
            _f32_p(x), _f32_p(x_norms), _i64_p(row_ids), n, d,
            _f32_p(c), _f32_p(c_norms), k, 1 if need_top2 else 0,
            _i32_p(l1), _f32_p(d1), _i32_p(l2), _f32_p(d2),
        ),
        "jm_exact_assign_top2",
    )
    return (l1, d1, l2, d2) if need_top2 else (l1, d1)


def exact_assign_topk(x, c, topk, x_norms=None, c_norms=None):
    x = np.ascontiguousarray(x, dtype=np.float32)
    c = np.ascontiguousarray(c, dtype=np.float32)
    n, d = x.shape
    k = c.shape[0]
    topk = min(int(topk), k)
    c_norms = row_norms_sq(c) if c_norms is None else np.ascontiguousarray(c_norms, dtype=np.float32)
    if x_norms is not None:
        x_norms = np.ascontiguousarray(x_norms, dtype=np.float32)
    idx = np.empty((n, topk), dtype=np.int32)
    dist = np.empty((n, topk), dtype=np.float32)
    _check_rc(
        get_lib().jm_exact_assign_topk(
            _f32_p(x), _f32_p(x_norms), n, d,
            _f32_p(c), _f32_p(c_norms), k, topk, _i32_p(idx), _f32_p(dist),
        ),
        "jm_exact_assign_topk",
    )
    return idx, dist


def exact_eval_f64(x, c):
    x = np.ascontiguousarray(x, dtype=np.float32)
    c = np.ascontiguousarray(c, dtype=np.float32)
    n, d = x.shape
    k = c.shape[0]
    sse = ctypes.c_double(0.0)
    counts = np.empty(k, dtype=np.int64)
    _check_rc(
        get_lib().jm_exact_eval_f64(_f32_p(x), n, d, _f32_p(c), k, ctypes.byref(sse), _i64_p(counts)),
        "jm_exact_eval_f64",
    )
    return float(sse.value), counts


def ihcq_quantize_x(x, mu, signs):
    x = np.ascontiguousarray(x, dtype=np.float32)
    mu_c = None if mu is None else np.ascontiguousarray(mu, dtype=np.float32)
    signs = np.ascontiguousarray(signs, dtype=np.float32)
    n, d = x.shape
    d_pad64 = ((d + 63) // 64) * 64
    qx = np.empty((n, d_pad64), dtype=np.uint8)
    sx = np.empty(n, dtype=np.float32)
    xn = np.empty(n, dtype=np.float32)
    _check_rc(
        get_lib().jm_ihcq_quantize_x(
            _f32_p(x), _f32_p(mu_c), n, d, d_pad64, _f32_p(signs),
            _u8_p(qx), _f32_p(sx), _f32_p(xn),
        ),
        "jm_ihcq_quantize_x",
    )
    return qx, sx, xn, d_pad64


def ihcq_pack_c(c, mu, signs):
    c = np.ascontiguousarray(c, dtype=np.float32)
    mu_c = None if mu is None else np.ascontiguousarray(mu, dtype=np.float32)
    signs = np.ascontiguousarray(signs, dtype=np.float32)
    k, d = c.shape
    d_pad64 = ((d + 63) // 64) * 64
    k16 = ((k + 15) // 16) * 16
    qc_packed = np.empty(k16 * d_pad64, dtype=np.int8)
    cn = np.empty(k16, dtype=np.float32)
    sc = np.empty(k16, dtype=np.float32)
    bc = np.empty(k16, dtype=np.float32)
    _check_rc(
        get_lib().jm_ihcq_pack_c(
            _f32_p(c), _f32_p(mu_c), k, d, d_pad64, _f32_p(signs),
            _i8_p(qc_packed), _f32_p(cn), _f32_p(sc), _f32_p(bc),
        ),
        "jm_ihcq_pack_c",
    )
    return qc_packed, cn, sc, bc


def ihcq_assign_topR(qx, x_norms, x_scale, qc_packed, c_norms, c_scale, c_bias, k, topR=2, row_ids=None, lib=None):
    d_pad64 = qx.shape[1]
    n_batch = qx.shape[0] if row_ids is None else len(row_ids)
    if row_ids is not None:
        row_ids = np.ascontiguousarray(row_ids, dtype=np.int64)
    fn = (lib or get_lib()).jm_ihcq_assign_topR
    if topR == 2:
        l1 = np.empty(n_batch, dtype=np.int32)
        d1 = np.empty(n_batch, dtype=np.float32)
        l2 = np.empty(n_batch, dtype=np.int32)
        d2 = np.empty(n_batch, dtype=np.float32)
        _check_rc(
            fn(
                _u8_p(qx), _f32_p(x_norms), _f32_p(x_scale), _i64_p(row_ids), n_batch, d_pad64,
                _i8_p(qc_packed), _f32_p(c_norms), _f32_p(c_scale), _f32_p(c_bias),
                int(k), 2, _i32_p(l1), _f32_p(d1), _i32_p(l2), _f32_p(d2),
            ),
            "jm_ihcq_assign_topR",
        )
        return l1, d1, l2, d2
    ids = np.empty((n_batch, topR), dtype=np.int32)
    dists = np.empty((n_batch, topR), dtype=np.float32)
    _check_rc(
        fn(
            _u8_p(qx), _f32_p(x_norms), _f32_p(x_scale), _i64_p(row_ids), n_batch, d_pad64,
            _i8_p(qc_packed), _f32_p(c_norms), _f32_p(c_scale), _f32_p(c_bias),
            int(k), int(topR), _i32_p(ids), _f32_p(dists), None, None,
        ),
        "jm_ihcq_assign_topR",
    )
    return ids, dists


def batch_sums_counts(x, l1, k):
    x = np.ascontiguousarray(x, dtype=np.float32)
    l1 = np.ascontiguousarray(l1, dtype=np.int32)
    n, d = x.shape
    sums = np.empty((k, d), dtype=np.float32)
    counts = np.empty(k, dtype=np.float32)
    _check_rc(
        get_lib().jm_batch_sums_counts(_f32_p(x), n, d, _i32_p(l1), k, _f32_p(sums), _f32_p(counts)),
        "jm_batch_sums_counts",
    )
    return sums, counts


def batch_accumulate_v2(x, l1, k, row_ids=None, d1=None, d2=None, centroids=None, axes=None, compute_oja=False):
    d = x.shape[1]
    n_batch = len(l1)
    if row_ids is not None:
        row_ids = np.ascontiguousarray(row_ids, dtype=np.int64)
    sums = np.empty((k, d), dtype=np.float32)
    counts = np.empty(k, dtype=np.float32)
    rem = np.empty(k, dtype=np.float64) if compute_oja else None
    U = np.empty((k, d), dtype=np.float32) if compute_oja else None
    _check_rc(
        get_lib().jm_batch_accumulate_v2(
            _f32_p(x), _i64_p(row_ids), n_batch, d,
            _i32_p(l1), _f32_p(d1), _f32_p(d2),
            _f32_p(centroids), _f32_p(axes), k, 1 if compute_oja else 0,
            _f32_p(sums), _f32_p(counts), _f64_p(rem), _f32_p(U),
        ),
        "jm_batch_accumulate_v2",
    )
    return (sums, counts, rem, U) if compute_oja else (sums, counts)


def fp32_ivf_assign_top2(x, x_norms, c, c_norms, G, G_norms, bucket_ids, bucket_off, L_probe, row_ids=None):
    d = x.shape[1]
    n_batch = x.shape[0] if row_ids is None else len(row_ids)
    k = c.shape[0]
    K_c = G.shape[0]
    if row_ids is not None:
        row_ids = np.ascontiguousarray(row_ids, dtype=np.int64)
    l1 = np.empty(n_batch, dtype=np.int32)
    d1 = np.empty(n_batch, dtype=np.float32)
    l2 = np.empty(n_batch, dtype=np.int32)
    d2 = np.empty(n_batch, dtype=np.float32)
    macs = ctypes.c_int64(0)
    _check_rc(
        get_lib().jm_fp32_ivf_assign_top2(
            _f32_p(x), _f32_p(x_norms), _i64_p(row_ids), n_batch, d,
            _f32_p(c), _f32_p(c_norms), k,
            _f32_p(G), _f32_p(G_norms), K_c,
            _i32_p(np.ascontiguousarray(bucket_ids, dtype=np.int32)),
            _i32_p(np.ascontiguousarray(bucket_off, dtype=np.int32)),
            int(L_probe),
            _i32_p(l1), _f32_p(d1), _i32_p(l2), _f32_p(d2),
            ctypes.byref(macs),
        ),
        "jm_fp32_ivf_assign_top2",
    )
    return l1, d1, l2, d2, int(macs.value)


def jmeans_v2_epoch(
    x, mu, qx, x_norms, x_scale, signs,
    order, rows, B,
    centroids, usage, rem_cost, U, axes, split_stats, visited,
    mode, rerank_R, do_revival, check_every, gain_margin, min_revival_points, points_seen,
    coarse_G, coarse_G_norms, L_ivf,
    alpha0, start_step, total_steps,
    lift_x=None, lift_mu=None, lift_sums=None, lift_counts=None,
    polish_sums=None, polish_counts=None, out_labels=None,
):
    n, d = x.shape
    d_pad64 = qx.shape[1]
    k = centroids.shape[0]
    K_c = 0 if coarse_G is None else coarse_G.shape[0]
    d_full = 0 if lift_x is None else lift_x.shape[1]
    io_pts = ctypes.c_int64(int(points_seen))
    end_step = ctypes.c_int32(int(start_step))
    n_splits = ctypes.c_int32(0)
    int8_macs = ctypes.c_int64(0)
    fp32_macs = ctypes.c_int64(0)
    _check_rc(
        get_lib().jm_jmeans_v2_epoch(
            _f32_p(x), _f32_p(mu), _u8_p(qx), _f32_p(x_norms), _f32_p(x_scale), _f32_p(signs),
            n, d, d_pad64,
            _i64_p(np.ascontiguousarray(order, dtype=np.int64)), int(rows), int(B),
            _f32_p(centroids), _f32_p(usage), _f64_p(rem_cost), _f32_p(U), _f32_p(axes),
            _f64_p(split_stats), _u8_p(visited),
            k,
            int(mode), int(rerank_R), 1 if do_revival else 0, int(check_every),
            float(gain_margin), int(min_revival_points), ctypes.byref(io_pts),
            _f32_p(coarse_G), _f32_p(coarse_G_norms), K_c, int(L_ivf),
            float(alpha0), int(start_step), int(total_steps),
            _f32_p(lift_x), _f32_p(lift_mu), d_full, _f64_p(lift_sums), _i64_p(lift_counts),
            _f64_p(polish_sums), _i64_p(polish_counts), _i64_p(out_labels),
            ctypes.byref(end_step), ctypes.byref(n_splits), ctypes.byref(int8_macs), ctypes.byref(fp32_macs),
        ),
        "jm_jmeans_v2_epoch",
    )
    return int(io_pts.value), int(end_step.value), int(n_splits.value), int(int8_macs.value), int(fp32_macs.value)
