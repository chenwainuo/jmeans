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
        c_f32_p, c_f32_p, ctypes.c_int32, ctypes.c_int32, ctypes.c_float,
        ctypes.c_double, ctypes.c_int32, ctypes.c_int32,
        c_f32_p, c_f32_p, ctypes.c_int, c_f64_p, c_i64_p,
        c_f64_p, c_i64_p, c_i64_p,
        c_i32_p, c_f64_p,
        c_i32_p, c_i32_p, c_i64_p, c_i64_p,
    ]
    lib.jm_jmeans_v2_epoch.restype = ctypes.c_int

    lib.jm_project_and_perp.argtypes = [
        c_f32_p, ctypes.c_int64, ctypes.c_int,
        c_f32_p, c_f32_p, ctypes.c_int,
        c_f32_p, c_f32_p,
    ]
    lib.jm_project_and_perp.restype = ctypes.c_int

    lib.jm_matmul_tn.argtypes = [
        c_f32_p, c_f32_p, ctypes.c_int64, ctypes.c_int, ctypes.c_int, c_f32_p,
    ]
    lib.jm_matmul_tn.restype = ctypes.c_int

    lib.jm_pscs_assign.argtypes = [
        c_f32_p, c_f32_p, c_f32_p, c_f32_p,
        ctypes.c_int64, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        c_f32_p, c_f32_p, c_f32_p,
        c_i8_p, c_f32_p, c_f32_p, c_f32_p,
        ctypes.c_int32, ctypes.c_int32,
        c_f32_p, c_f32_p, ctypes.c_int32, ctypes.c_int32, ctypes.c_float,
        ctypes.c_int,
        c_i32_p, c_f32_p, c_i32_p, c_f32_p,
        c_i64_p, c_i64_p, c_i64_p, c_i64_p,
    ]
    lib.jm_pscs_assign.restype = ctypes.c_int

    lib.jm_pscs_exact_assign.argtypes = [
        c_f32_p, c_f32_p, c_f32_p,
        ctypes.c_int64, ctypes.c_int, ctypes.c_int,
        c_f32_p, c_f32_p, c_f32_p,
        ctypes.c_int32,
        c_i32_p, c_f32_p, c_f64_p,
        c_i64_p, c_i64_p, c_i64_p,
    ]
    lib.jm_pscs_exact_assign.restype = ctypes.c_int

    lib.jm_jmeans_v3_pscs_epoch.argtypes = [
        c_f32_p, c_f32_p, c_f32_p, c_f32_p, c_u8_p, c_f32_p, c_f32_p, c_f32_p, c_f32_p,
        ctypes.c_int64, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        c_i64_p, ctypes.c_int64, ctypes.c_int64,
        c_f32_p, c_f32_p, c_f64_p, c_f32_p, c_f32_p, c_f64_p, c_u8_p,
        ctypes.c_int32,
        ctypes.c_int, ctypes.c_int32, ctypes.c_int, ctypes.c_int,
        ctypes.c_double, ctypes.c_int64, c_i64_p,
        c_f32_p, c_f32_p, ctypes.c_int32, ctypes.c_int32, ctypes.c_float,
        ctypes.c_double, ctypes.c_int32, ctypes.c_int32,
        c_f64_p, c_i64_p, c_i64_p,
        c_i32_p, c_i32_p, c_i64_p, c_i64_p, c_i64_p, c_i64_p,
    ]
    lib.jm_jmeans_v3_pscs_epoch.restype = ctypes.c_int

    lib.jm_centroid_knn_ihcq.argtypes = [
        c_f32_p, ctypes.c_int32, ctypes.c_int, ctypes.c_int32,
        c_f32_p, ctypes.c_int,
        c_f32_p, c_f32_p, ctypes.c_int32, ctypes.c_int32,
        c_i32_p, c_i64_p, c_i64_p,
    ]
    lib.jm_centroid_knn_ihcq.restype = ctypes.c_int

    lib.jm_vnl_lloyd_pass.argtypes = [
        c_f32_p, c_f32_p, ctypes.c_int64, ctypes.c_int,
        c_f32_p, c_f32_p, ctypes.c_int32,
        c_i32_p, ctypes.c_int32,
        c_i32_p,
        ctypes.c_int, ctypes.c_double, ctypes.c_float,
        c_i64_p, c_i64_p,
        c_f64_p, c_i32_p, c_i64_p,
    ]
    lib.jm_vnl_lloyd_pass.restype = ctypes.c_int

    lib.jm_vnl_ema_epoch.argtypes = [
        c_f32_p, c_f32_p, ctypes.c_int64, ctypes.c_int,
        c_i64_p, ctypes.c_int64, ctypes.c_int64,
        c_f32_p, c_f32_p, c_f64_p, c_f32_p, c_f32_p, c_f64_p, c_u8_p,
        ctypes.c_int32,
        c_i32_p, ctypes.c_int32,
        c_i32_p,
        ctypes.c_int, ctypes.c_int, ctypes.c_double, ctypes.c_int64, c_i64_p,
        ctypes.c_double, ctypes.c_int32, ctypes.c_int32,
        c_f64_p, c_i32_p, c_i32_p, c_i64_p,
    ]
    lib.jm_vnl_ema_epoch.restype = ctypes.c_int

    lib.jm_exact_assign_centered_f32.argtypes = [
        c_f32_p, ctypes.c_int64, ctypes.c_int, c_f32_p, ctypes.c_int32, c_i32_p, c_f64_p,
    ]
    lib.jm_exact_assign_centered_f32.restype = ctypes.c_int

    lib.jm_exact_assign_centered_f64.argtypes = [
        c_f64_p, ctypes.c_int64, ctypes.c_int, c_f64_p, ctypes.c_int32, c_i32_p, c_f64_p,
    ]
    lib.jm_exact_assign_centered_f64.restype = ctypes.c_int

    lib.jm_exact_fp32_ema_epoch.argtypes = [
        c_f32_p, c_f32_p, ctypes.c_int64, ctypes.c_int,
        c_i64_p, ctypes.c_int64, ctypes.c_int64,
        c_f32_p, c_f32_p, c_f64_p, c_f32_p, c_f32_p, c_f64_p, c_u8_p,
        ctypes.c_int32,
        ctypes.c_int, ctypes.c_int, ctypes.c_double, ctypes.c_int64, c_i64_p,
        ctypes.c_double, ctypes.c_int32, ctypes.c_int32,
        c_i32_p, c_i32_p, c_i64_p,
    ]
    lib.jm_exact_fp32_ema_epoch.restype = ctypes.c_int

    lib.jm_exact_fp32_lloyd_pass.argtypes = [
        c_f32_p, c_f32_p, ctypes.c_int64, ctypes.c_int,
        c_f32_p, ctypes.c_int32,
        c_i64_p, c_i64_p, c_i64_p,
    ]
    lib.jm_exact_fp32_lloyd_pass.restype = ctypes.c_int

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
    d_pad = 32 if (d <= 32 and len(signs) == 32) else (((d + 63) // 64) * 64)
    qx = np.empty((n, d_pad), dtype=np.uint8)
    sx = np.empty(n, dtype=np.float32)
    xn = np.empty(n, dtype=np.float32)
    _check_rc(
        get_lib().jm_ihcq_quantize_x(
            _f32_p(x), _f32_p(mu_c), n, d, d_pad, _f32_p(signs),
            _u8_p(qx), _f32_p(sx), _f32_p(xn),
        ),
        "jm_ihcq_quantize_x",
    )
    return qx, sx, xn, d_pad


def ihcq_pack_c(c, mu, signs):
    c = np.ascontiguousarray(c, dtype=np.float32)
    mu_c = None if mu is None else np.ascontiguousarray(mu, dtype=np.float32)
    signs = np.ascontiguousarray(signs, dtype=np.float32)
    k, d = c.shape
    d_pad = 32 if (d <= 32 and len(signs) == 32) else (((d + 63) // 64) * 64)
    k16 = ((k + 15) // 16) * 16
    qc_packed = np.empty(k16 * d_pad, dtype=np.int8)
    cn = np.empty(k16, dtype=np.float32)
    sc = np.empty(k16, dtype=np.float32)
    bc = np.empty(k16, dtype=np.float32)
    _check_rc(
        get_lib().jm_ihcq_pack_c(
            _f32_p(c), _f32_p(mu_c), k, d, d_pad, _f32_p(signs),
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
    adaptive_rho=0.0, io_prev_l1=None, return_stay=False,
):
    n, d = x.shape
    d_pad64 = qx.shape[1]
    k = centroids.shape[0]
    K_c = 0 if coarse_G is None else coarse_G.shape[0]
    d_full = 0 if lift_x is None else lift_x.shape[1]
    io_pts = ctypes.c_int64(int(points_seen))
    stay_rate = ctypes.c_double(0.0)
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
            _f32_p(coarse_G), _f32_p(coarse_G_norms), K_c, int(L_ivf), float(adaptive_rho),
            float(alpha0), int(start_step), int(total_steps),
            _f32_p(lift_x), _f32_p(lift_mu), d_full, _f64_p(lift_sums), _i64_p(lift_counts),
            _f64_p(polish_sums), _i64_p(polish_counts), _i64_p(out_labels),
            _i32_p(io_prev_l1), ctypes.byref(stay_rate),
            ctypes.byref(end_step), ctypes.byref(n_splits), ctypes.byref(int8_macs), ctypes.byref(fp32_macs),
        ),
        "jm_jmeans_v2_epoch",
    )
    if return_stay:
        return (
            int(io_pts.value), int(end_step.value), int(n_splits.value),
            int(int8_macs.value), int(fp32_macs.value), float(stay_rate.value),
        )
    return int(io_pts.value), int(end_step.value), int(n_splits.value), int(int8_macs.value), int(fp32_macs.value)


def project_and_perp(x, mu, P):
    x = np.ascontiguousarray(x, dtype=np.float32)
    mu_c = None if mu is None else np.ascontiguousarray(mu, dtype=np.float32)
    P = np.ascontiguousarray(P, dtype=np.float32)
    n, d = x.shape
    d1 = P.shape[1]
    x_par = np.empty((n, d1), dtype=np.float32)
    x_perp = np.empty(n, dtype=np.float32)
    _check_rc(
        get_lib().jm_project_and_perp(
            _f32_p(x), n, d, _f32_p(mu_c), _f32_p(P), d1, _f32_p(x_par), _f32_p(x_perp)
        ),
        "jm_project_and_perp",
    )
    return x_par, x_perp


def matmul_tn(A, B):
    A = np.ascontiguousarray(A, dtype=np.float32)
    B = np.ascontiguousarray(B, dtype=np.float32)
    m, k = A.shape
    m2, n = B.shape
    if m != m2:
        raise ValueError(f"matmul_tn shape mismatch: {A.shape}^T @ {B.shape}")
    out = np.empty((k, n), dtype=np.float32)
    _check_rc(
        get_lib().jm_matmul_tn(_f32_p(A), _f32_p(B), m, k, n, _f32_p(out)),
        "jm_matmul_tn",
    )
    return out


def pscs_assign(
    x, mu, P, signs_par,
    C, C_par, c_perp_norm,
    qc_par, cn_par, sc_par, bc_par,
    M_shortlist=24,
    coarse_G_par=None, coarse_G_par_norms=None, L_ivf=0, adaptive_rho=0.0,
    need_top2=False,
):
    x = np.ascontiguousarray(x, dtype=np.float32)
    mu_c = None if mu is None else np.ascontiguousarray(mu, dtype=np.float32)
    P = np.ascontiguousarray(P, dtype=np.float32)
    signs_par = np.ascontiguousarray(signs_par, dtype=np.float32)
    C = np.ascontiguousarray(C, dtype=np.float32)
    C_par = np.ascontiguousarray(C_par, dtype=np.float32)
    c_perp_norm = np.ascontiguousarray(c_perp_norm, dtype=np.float32)
    n, d = x.shape
    d1 = P.shape[1]
    d1_pad = len(signs_par)
    k = C.shape[0]
    K_c = 0 if coarse_G_par is None else coarse_G_par.shape[0]
    l1 = np.empty(n, dtype=np.int32)
    d1_out = np.empty(n, dtype=np.float32)
    l2 = np.empty(n, dtype=np.int32) if need_top2 else None
    d2_out = np.empty(n, dtype=np.float32) if need_top2 else None
    int8_macs = ctypes.c_int64(0)
    fp32_macs = ctypes.c_int64(0)
    cs_skipped = ctypes.c_int64(0)
    cs_checked = ctypes.c_int64(0)
    _check_rc(
        get_lib().jm_pscs_assign(
            _f32_p(x), _f32_p(mu_c), _f32_p(P), _f32_p(signs_par),
            n, d, d1, d1_pad,
            _f32_p(C), _f32_p(C_par), _f32_p(c_perp_norm),
            _i8_p(qc_par), _f32_p(cn_par), _f32_p(sc_par), _f32_p(bc_par),
            k, int(M_shortlist),
            _f32_p(coarse_G_par), _f32_p(coarse_G_par_norms), K_c, int(L_ivf), float(adaptive_rho),
            1 if need_top2 else 0,
            _i32_p(l1), _f32_p(d1_out), _i32_p(l2), _f32_p(d2_out),
            ctypes.byref(int8_macs), ctypes.byref(fp32_macs),
            ctypes.byref(cs_skipped), ctypes.byref(cs_checked),
        ),
        "jm_pscs_assign",
    )
    info = {
        "int8_macs": int(int8_macs.value),
        "fp32_macs": int(fp32_macs.value),
        "cs_skipped": int(cs_skipped.value),
        "cs_checked": int(cs_checked.value),
    }
    return (l1, d1_out, l2, d2_out, info) if need_top2 else (l1, d1_out, info)


def pscs_exact_assign(
    x, mu, P, C_orig, C_par, c_perp_norm,
    compute_dists=True, compute_sse=False,
):
    """100.000% mathematically exact all-k PSCS assignment (zero shortlist approximation)."""
    x = np.ascontiguousarray(x, dtype=np.float32)
    mu_c = None if mu is None else np.ascontiguousarray(mu, dtype=np.float32)
    P = np.ascontiguousarray(P, dtype=np.float32)
    C_orig = np.ascontiguousarray(C_orig, dtype=np.float32)
    C_par = np.ascontiguousarray(C_par, dtype=np.float32)
    c_perp_norm = np.ascontiguousarray(c_perp_norm, dtype=np.float32)
    n, d = x.shape
    d1 = P.shape[1]
    k = C_orig.shape[0]
    l1 = np.empty(n, dtype=np.int32)
    d1_out = np.empty(n, dtype=np.float32) if compute_dists else None
    sse = ctypes.c_double(0.0)
    fp32_macs = ctypes.c_int64(0)
    cs_skipped = ctypes.c_int64(0)
    cs_checked = ctypes.c_int64(0)
    _check_rc(
        get_lib().jm_pscs_exact_assign(
            _f32_p(x), _f32_p(mu_c), _f32_p(P),
            n, d, d1,
            _f32_p(C_orig), _f32_p(C_par), _f32_p(c_perp_norm),
            k,
            _i32_p(l1),
            _f32_p(d1_out),
            ctypes.byref(sse) if compute_sse else None,
            ctypes.byref(fp32_macs),
            ctypes.byref(cs_skipped),
            ctypes.byref(cs_checked),
        ),
        "jm_pscs_exact_assign",
    )
    info = {
        "fp32_macs": int(fp32_macs.value),
        "cs_skipped": int(cs_skipped.value),
        "cs_checked": int(cs_checked.value),
        "sse": float(sse.value) if compute_sse else 0.0,
    }
    return l1, d1_out, info


def jmeans_v3_pscs_epoch(
    x, mu, x_par, x_perp_norm, qx_par, xn_par, sx_par, signs_par, P,
    order, rows, B,
    centroids, usage, rem_cost, U, axes, split_stats, visited,
    mode, M_shortlist, do_revival, check_every, gain_margin, min_revival_points, points_seen,
    coarse_G_par, coarse_G_par_norms, L_ivf, adaptive_rho,
    alpha0, start_step, total_steps,
    polish_sums=None, polish_counts=None, out_labels=None,
):
    n, d = x.shape
    d1 = x_par.shape[1]
    d1_pad = qx_par.shape[1]
    k = centroids.shape[0]
    K_c = 0 if coarse_G_par is None else coarse_G_par.shape[0]
    io_pts = ctypes.c_int64(int(points_seen))
    end_step = ctypes.c_int32(int(start_step))
    n_splits = ctypes.c_int32(0)
    int8_macs = ctypes.c_int64(0)
    fp32_macs = ctypes.c_int64(0)
    cs_skipped = ctypes.c_int64(0)
    cs_checked = ctypes.c_int64(0)
    _check_rc(
        get_lib().jm_jmeans_v3_pscs_epoch(
            _f32_p(x), _f32_p(mu), _f32_p(x_par), _f32_p(x_perp_norm),
            _u8_p(qx_par), _f32_p(xn_par), _f32_p(sx_par), _f32_p(signs_par), _f32_p(P),
            n, d, d1, d1_pad,
            _i64_p(np.ascontiguousarray(order, dtype=np.int64)), int(rows), int(B),
            _f32_p(centroids), _f32_p(usage), _f64_p(rem_cost), _f32_p(U), _f32_p(axes),
            _f64_p(split_stats), _u8_p(visited),
            k,
            int(mode), int(M_shortlist), 1 if do_revival else 0, int(check_every),
            float(gain_margin), int(min_revival_points), ctypes.byref(io_pts),
            _f32_p(coarse_G_par), _f32_p(coarse_G_par_norms), K_c, int(L_ivf), float(adaptive_rho),
            float(alpha0), int(start_step), int(total_steps),
            _f64_p(polish_sums), _i64_p(polish_counts), _i64_p(out_labels),
            ctypes.byref(end_step), ctypes.byref(n_splits),
            ctypes.byref(int8_macs), ctypes.byref(fp32_macs),
            ctypes.byref(cs_skipped), ctypes.byref(cs_checked),
        ),
        "jm_jmeans_v3_pscs_epoch",
    )
    return (
        int(io_pts.value),
        int(end_step.value),
        int(n_splits.value),
        int(int8_macs.value),
        int(fp32_macs.value),
        int(cs_skipped.value),
        int(cs_checked.value),
    )


def centroid_knn_ihcq(C, M, signs=None, coarse_G=None, coarse_G_norms=None, L_ivf=0):
    C = np.ascontiguousarray(C, dtype=np.float32)
    k, d = C.shape
    M = min(int(M), k, 64)
    d_pad = 0 if signs is None else len(signs)
    K_c = 0 if coarse_G is None else coarse_G.shape[0]
    nbrs = np.empty((k, M), dtype=np.int32)
    int8_macs = ctypes.c_int64(0)
    fp32_macs = ctypes.c_int64(0)
    _check_rc(
        get_lib().jm_centroid_knn_ihcq(
            _f32_p(C), k, d, M,
            _f32_p(signs), d_pad,
            _f32_p(coarse_G), _f32_p(coarse_G_norms), K_c, int(L_ivf),
            _i32_p(nbrs), ctypes.byref(int8_macs), ctypes.byref(fp32_macs),
        ),
        "jm_centroid_knn_ihcq",
    )
    return nbrs, int(int8_macs.value), int(fp32_macs.value)


def vnl_lloyd_pass(
    x, mu, centroids, nbrs, io_prev_l1,
    axes=None, do_revival=False, gain_margin=1.05, sor_omega=0.0,
    out_labels=None, out_counts=None,
):
    n, d = x.shape
    k = centroids.shape[0]
    M = nbrs.shape[1]
    stay_rate = ctypes.c_double(0.0)
    n_splits = ctypes.c_int32(0)
    fp32_macs = ctypes.c_int64(0)
    _check_rc(
        get_lib().jm_vnl_lloyd_pass(
            _f32_p(x), _f32_p(mu), n, d,
            _f32_p(centroids), _f32_p(axes), k,
            _i32_p(nbrs), M,
            _i32_p(io_prev_l1),
            1 if do_revival else 0, float(gain_margin), float(sor_omega),
            _i64_p(out_labels), _i64_p(out_counts),
            ctypes.byref(stay_rate), ctypes.byref(n_splits), ctypes.byref(fp32_macs),
        ),
        "jm_vnl_lloyd_pass",
    )
    return float(stay_rate.value), int(n_splits.value), int(fp32_macs.value)


def vnl_ema_epoch(
    x, mu, order, rows, B,
    centroids, usage, rem_cost, U, axes, split_stats, visited,
    io_nbrs, io_prev_l1,
    do_revival, check_every, gain_margin, min_revival_points, points_seen,
    alpha0, start_step, total_steps,
):
    n, d = x.shape
    k = centroids.shape[0]
    M = io_nbrs.shape[1]
    io_pts = ctypes.c_int64(int(points_seen))
    stay_rate = ctypes.c_double(0.0)
    end_step = ctypes.c_int32(int(start_step))
    n_splits = ctypes.c_int32(0)
    fp32_macs = ctypes.c_int64(0)
    _check_rc(
        get_lib().jm_vnl_ema_epoch(
            _f32_p(x), _f32_p(mu), n, d,
            _i64_p(np.ascontiguousarray(order, dtype=np.int64)), int(rows), int(B),
            _f32_p(centroids), _f32_p(usage), _f64_p(rem_cost), _f32_p(U), _f32_p(axes),
            _f64_p(split_stats), _u8_p(visited),
            k,
            _i32_p(io_nbrs), M,
            _i32_p(io_prev_l1),
            1 if do_revival else 0, int(check_every), float(gain_margin), int(min_revival_points),
            ctypes.byref(io_pts),
            float(alpha0), int(start_step), int(total_steps),
            ctypes.byref(stay_rate), ctypes.byref(end_step), ctypes.byref(n_splits), ctypes.byref(fp32_macs),
        ),
        "jm_vnl_ema_epoch",
    )
    return (
        int(io_pts.value),
        int(end_step.value),
        int(n_splits.value),
        int(fp32_macs.value),
        float(stay_rate.value),
    )


def exact_assign_centered(x, centers, compute_sse=True):
    """Fast OpenMP-parallel exact centered assignment for float32 or float64."""
    if x.dtype == np.float64 or centers.dtype == np.float64:
        x64 = np.ascontiguousarray(x, dtype=np.float64)
        c64 = np.ascontiguousarray(centers, dtype=np.float64)
        n, d = x64.shape
        k = c64.shape[0]
        labels = np.empty(n, dtype=np.int32)
        sse = ctypes.c_double(0.0)
        _check_rc(
            get_lib().jm_exact_assign_centered_f64(
                _f64_p(x64), n, d, _f64_p(c64), k, _i32_p(labels),
                ctypes.byref(sse) if compute_sse else None,
            ),
            "jm_exact_assign_centered_f64",
        )
        return labels, max(0.0, float(sse.value))
    x32 = np.ascontiguousarray(x, dtype=np.float32)
    c32 = np.ascontiguousarray(centers, dtype=np.float32)
    n, d = x32.shape
    k = c32.shape[0]
    labels = np.empty(n, dtype=np.int32)
    sse = ctypes.c_double(0.0)
    _check_rc(
        get_lib().jm_exact_assign_centered_f32(
            _f32_p(x32), n, d, _f32_p(c32), k, _i32_p(labels),
            ctypes.byref(sse) if compute_sse else None,
        ),
        "jm_exact_assign_centered_f32",
    )
    return labels, max(0.0, float(sse.value))


def exact_fp32_ema_epoch(
    x, mu, order, rows, B,
    centroids, usage, rem_cost, U, axes, split_stats, visited,
    do_revival, check_every, gain_margin, min_revival_points, points_seen,
    alpha0, start_step, total_steps,
):
    n, d = x.shape
    k = centroids.shape[0]
    io_pts = ctypes.c_int64(int(points_seen))
    end_step = ctypes.c_int32(int(start_step))
    n_splits = ctypes.c_int32(0)
    fp32_macs = ctypes.c_int64(0)
    _check_rc(
        get_lib().jm_exact_fp32_ema_epoch(
            _f32_p(x), _f32_p(mu), n, d,
            _i64_p(np.ascontiguousarray(order, dtype=np.int64)), int(rows), int(B),
            _f32_p(centroids), _f32_p(usage), _f64_p(rem_cost), _f32_p(U), _f32_p(axes),
            _f64_p(split_stats), _u8_p(visited),
            k,
            1 if do_revival else 0, int(check_every), float(gain_margin), int(min_revival_points),
            ctypes.byref(io_pts),
            float(alpha0), int(start_step), int(total_steps),
            ctypes.byref(end_step), ctypes.byref(n_splits), ctypes.byref(fp32_macs),
        ),
        "jm_exact_fp32_ema_epoch",
    )
    return int(io_pts.value), int(end_step.value), int(n_splits.value), int(fp32_macs.value)


def exact_fp32_lloyd_pass(x, mu, centroids, out_labels=None, out_counts=None):
    n, d = x.shape
    k = centroids.shape[0]
    fp32_macs = ctypes.c_int64(0)
    _check_rc(
        get_lib().jm_exact_fp32_lloyd_pass(
            _f32_p(x), _f32_p(mu), n, d,
            _f32_p(centroids), k,
            _i64_p(out_labels), _i64_p(out_counts), ctypes.byref(fp32_macs),
        ),
        "jm_exact_fp32_lloyd_pass",
    )
    return int(fp32_macs.value)
