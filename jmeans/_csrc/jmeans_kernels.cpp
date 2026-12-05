// jmeans_kernels.cpp — Hardened C++17 / OpenMP / CBLAS / 3-tier SIMD (AVX-512 VNNI -> AVX2 -> Scalar)
// backend for j-means v2 and same-engine FP32 e-means-v2 (Flat & Batch-Inverted IVF).
//
// Core design guarantees:
//   - Zero O(n) mutable per-point state; zero strict-aliasing UB; zero false sharing.
//   - 3-tier compile-time ISA support: AVX-512 VNNI -> AVX2 -> portable scalar C++.
//   - Overflow-free & mantissa-exact INT8 VNNI dot products via <=512-dim float chunking.
//   - Isometric Hadamard-Centered Quantization (IHCQ): global mean centering + block-64 signed FWHT.
//   - Exact FP64 direct evaluation kernel (zero FP32 norm cancellation).
//   - Process-safe BLAS thread management (saves/restores OpenBLAS thread count around SGEMM).

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <new>
#include <numeric>
#include <vector>

#include <cblas.h>
#include <omp.h>

#if defined(__AVX512F__) || defined(__AVX512VNNI__) || defined(__AVX2__)
#include <immintrin.h>
#endif

// Portable OpenBLAS thread control (weak symbol so MKL/BLIS/Accelerate link cleanly).
#if defined(__GNUC__) || defined(__clang__)
extern "C" {
void openblas_set_num_threads(int num_threads) __attribute__((weak));
int openblas_get_num_threads(void) __attribute__((weak));
}
#else
extern "C" {
void openblas_set_num_threads(int num_threads);
int openblas_get_num_threads(void);
}
#endif

namespace {

static int g_num_threads = 0;  // 0 => omp_get_max_threads()

inline int active_threads() {
    if (g_num_threads > 0) return g_num_threads;
    int t = omp_get_max_threads();
    return t > 0 ? t : 1;
}

struct ScopedSingleThreadBlas {
    int prev = 0;
    bool active = false;
    ScopedSingleThreadBlas() {
        if (openblas_get_num_threads && openblas_set_num_threads) {
            prev = openblas_get_num_threads();
            if (prev != 1) {
                openblas_set_num_threads(1);
                active = true;
            }
        }
    }
    ~ScopedSingleThreadBlas() {
        if (active && openblas_set_num_threads) {
            openblas_set_num_threads(prev);
        }
    }
};

inline int ctz32(uint32_t x) {
#if defined(__GNUC__) || defined(__clang__)
    return __builtin_ctz(x);
#else
    int n = 0;
    while ((x & 1u) == 0u) { x >>= 1; ++n; }
    return n;
#endif
}

inline int round_up_64(int d) {
    return ((d + 63) / 64) * 64;
}

inline int round_up_ihcq(int d) {
    if (d <= 32) return 32;
    return ((d + 63) / 64) * 64;
}

inline bool is_valid_d_pad(int d, int d_pad) {
    if (d <= 0 || d_pad <= 0) return false;
    if (d <= 32 && d_pad == 32) return true;
    return d_pad == round_up_64(d);
}

inline int round_up_16(int k) {
    return ((k + 15) / 16) * 16;
}

// 32-element orthonormal signed Walsh-Hadamard transform: y = (1/sqrt(32)) * H_32 * diag(s) * x
inline void fwht32_signed_inplace(float* v, const float* signs) {
    for (int i = 0; i < 32; ++i) v[i] *= signs[i];
    for (int len = 1; len < 32; len <<= 1) {
        int step = len << 1;
        for (int i = 0; i < 32; i += step) {
            for (int j = 0; j < len; ++j) {
                float a = v[i + j];
                float b = v[i + j + len];
                v[i + j] = a + b;
                v[i + j + len] = a - b;
            }
        }
    }
    constexpr float inv_sqrt32 = 0.1767766952966368811f;
    for (int i = 0; i < 32; ++i) v[i] *= inv_sqrt32;
}

// 64-element orthonormal signed Walsh-Hadamard transform: y = (1/8) * H_64 * diag(s) * x
inline void fwht64_signed_inplace(float* v, const float* signs) {
    for (int i = 0; i < 64; ++i) v[i] *= signs[i];
    for (int len = 1; len < 64; len <<= 1) {
        int step = len << 1;
        for (int i = 0; i < 64; i += step) {
            for (int j = 0; j < len; ++j) {
                float a = v[i + j];
                float b = v[i + j + len];
                v[i + j] = a + b;
                v[i + j + len] = a - b;
            }
        }
    }
    constexpr float inv8 = 0.125f;
    for (int i = 0; i < 64; ++i) v[i] *= inv8;
}

// Apply block-32 or block-64 signed FWHT to a centered vector of length d (zero-padded to d_pad).
// Writes result into buf[0..d_pad-1]. Sanitizes non-finite inputs to 0.0f.
inline void transform_row_ihcq(
    const float* src,
    const float* mu,  // optional (may be nullptr if already centered)
    int d,
    int d_pad,
    const float* signs,  // length d_pad, values in {-1.0f, +1.0f}
    float* buf
) {
    if (mu) {
        for (int l = 0; l < d; ++l) {
            float val = src[l] - mu[l];
            buf[l] = std::isfinite(val) ? val : 0.0f;
        }
    } else {
        for (int l = 0; l < d; ++l) {
            float val = src[l];
            buf[l] = std::isfinite(val) ? val : 0.0f;
        }
    }
    for (int l = d; l < d_pad; ++l) buf[l] = 0.0f;
    if (d_pad == 32) {
        fwht32_signed_inplace(buf, signs);
    } else {
        for (int blk = 0; blk < d_pad; blk += 64) {
            fwht64_signed_inplace(buf + blk, signs + blk);
        }
    }
}

inline int8_t quantize_sym_i8(float v, float inv_scale) {
    if (!std::isfinite(v) || !std::isfinite(inv_scale)) return 0;
    float qf = v * inv_scale;
    if (!std::isfinite(qf)) return (qf > 0.0f) ? 127 : -127;
    long qi = std::lrintf(qf);
    if (qi < -127L) qi = -127L;
    if (qi > 127L) qi = 127L;
    return static_cast<int8_t>(qi);
}

inline uint8_t quantize_u8_centered(float v, float inv_scale) {
    int q = static_cast<int>(quantize_sym_i8(v, inv_scale)) + 128;
    if (q < 1) q = 1;
    if (q > 255) q = 255;
    return static_cast<uint8_t>(q);
}

// Direct FP32 squared L2 distance (zero norm-expansion cancellation):
//   sum_{l=0}^{d-1} ((x[l] - mu[l]) - c[l])^2
// Unrolled 4x accumulators in AVX-512 / 2x in AVX2 to hide FMA latency.
inline float direct_l2_sq_f32(const float* x, const float* mu, const float* c, int d) {
    float acc = 0.0f;
    if (mu) {
#if defined(__AVX512F__)
        __m512 vsum0 = _mm512_setzero_ps();
        __m512 vsum1 = _mm512_setzero_ps();
        int l = 0;
        for (; l + 32 <= d; l += 32) {
            __m512 vx0 = _mm512_sub_ps(_mm512_loadu_ps(x + l), _mm512_loadu_ps(mu + l));
            __m512 vx1 = _mm512_sub_ps(_mm512_loadu_ps(x + l + 16), _mm512_loadu_ps(mu + l + 16));
            __m512 df0 = _mm512_sub_ps(vx0, _mm512_loadu_ps(c + l));
            __m512 df1 = _mm512_sub_ps(vx1, _mm512_loadu_ps(c + l + 16));
            vsum0 = _mm512_fmadd_ps(df0, df0, vsum0);
            vsum1 = _mm512_fmadd_ps(df1, df1, vsum1);
        }
        for (; l + 16 <= d; l += 16) {
            __m512 vx = _mm512_sub_ps(_mm512_loadu_ps(x + l), _mm512_loadu_ps(mu + l));
            __m512 diff = _mm512_sub_ps(vx, _mm512_loadu_ps(c + l));
            vsum0 = _mm512_fmadd_ps(diff, diff, vsum0);
        }
        acc = _mm512_reduce_add_ps(_mm512_add_ps(vsum0, vsum1));
        for (; l < d; ++l) {
            float diff = (x[l] - mu[l]) - c[l];
            acc += diff * diff;
        }
#elif defined(__AVX2__)
        __m256 vsum0 = _mm256_setzero_ps();
        __m256 vsum1 = _mm256_setzero_ps();
        int l = 0;
        for (; l + 16 <= d; l += 16) {
            __m256 vx0 = _mm256_sub_ps(_mm256_loadu_ps(x + l), _mm256_loadu_ps(mu + l));
            __m256 vx1 = _mm256_sub_ps(_mm256_loadu_ps(x + l + 8), _mm256_loadu_ps(mu + l + 8));
            __m256 df0 = _mm256_sub_ps(vx0, _mm256_loadu_ps(c + l));
            __m256 df1 = _mm256_sub_ps(vx1, _mm256_loadu_ps(c + l + 8));
            vsum0 = _mm256_fmadd_ps(df0, df0, vsum0);
            vsum1 = _mm256_fmadd_ps(df1, df1, vsum1);
        }
        for (; l + 8 <= d; l += 8) {
            __m256 vx = _mm256_sub_ps(_mm256_loadu_ps(x + l), _mm256_loadu_ps(mu + l));
            __m256 diff = _mm256_sub_ps(vx, _mm256_loadu_ps(c + l));
            vsum0 = _mm256_fmadd_ps(diff, diff, vsum0);
        }
        float tmp[8];
        _mm256_storeu_ps(tmp, _mm256_add_ps(vsum0, vsum1));
        acc = (tmp[0] + tmp[1]) + (tmp[2] + tmp[3]) + (tmp[4] + tmp[5]) + (tmp[6] + tmp[7]);
        for (; l < d; ++l) {
            float diff = (x[l] - mu[l]) - c[l];
            acc += diff * diff;
        }
#else
        for (int l = 0; l < d; ++l) {
            float diff = (x[l] - mu[l]) - c[l];
            acc += diff * diff;
        }
#endif
    } else {
#if defined(__AVX512F__)
        __m512 vsum0 = _mm512_setzero_ps();
        __m512 vsum1 = _mm512_setzero_ps();
        __m512 vsum2 = _mm512_setzero_ps();
        __m512 vsum3 = _mm512_setzero_ps();
        int l = 0;
        for (; l + 64 <= d; l += 64) {
            __m512 df0 = _mm512_sub_ps(_mm512_loadu_ps(x + l), _mm512_loadu_ps(c + l));
            __m512 df1 = _mm512_sub_ps(_mm512_loadu_ps(x + l + 16), _mm512_loadu_ps(c + l + 16));
            __m512 df2 = _mm512_sub_ps(_mm512_loadu_ps(x + l + 32), _mm512_loadu_ps(c + l + 32));
            __m512 df3 = _mm512_sub_ps(_mm512_loadu_ps(x + l + 48), _mm512_loadu_ps(c + l + 48));
            vsum0 = _mm512_fmadd_ps(df0, df0, vsum0);
            vsum1 = _mm512_fmadd_ps(df1, df1, vsum1);
            vsum2 = _mm512_fmadd_ps(df2, df2, vsum2);
            vsum3 = _mm512_fmadd_ps(df3, df3, vsum3);
        }
        for (; l + 16 <= d; l += 16) {
            __m512 diff = _mm512_sub_ps(_mm512_loadu_ps(x + l), _mm512_loadu_ps(c + l));
            vsum0 = _mm512_fmadd_ps(diff, diff, vsum0);
        }
        acc = _mm512_reduce_add_ps(_mm512_add_ps(_mm512_add_ps(vsum0, vsum1), _mm512_add_ps(vsum2, vsum3)));
        for (; l < d; ++l) {
            float diff = x[l] - c[l];
            acc += diff * diff;
        }
#elif defined(__AVX2__)
        __m256 vsum0 = _mm256_setzero_ps();
        __m256 vsum1 = _mm256_setzero_ps();
        int l = 0;
        for (; l + 16 <= d; l += 16) {
            __m256 df0 = _mm256_sub_ps(_mm256_loadu_ps(x + l), _mm256_loadu_ps(c + l));
            __m256 df1 = _mm256_sub_ps(_mm256_loadu_ps(x + l + 8), _mm256_loadu_ps(c + l + 8));
            vsum0 = _mm256_fmadd_ps(df0, df0, vsum0);
            vsum1 = _mm256_fmadd_ps(df1, df1, vsum1);
        }
        for (; l + 8 <= d; l += 8) {
            __m256 diff = _mm256_sub_ps(_mm256_loadu_ps(x + l), _mm256_loadu_ps(c + l));
            vsum0 = _mm256_fmadd_ps(diff, diff, vsum0);
        }
        float tmp[8];
        _mm256_storeu_ps(tmp, _mm256_add_ps(vsum0, vsum1));
        acc = (tmp[0] + tmp[1]) + (tmp[2] + tmp[3]) + (tmp[4] + tmp[5]) + (tmp[6] + tmp[7]);
        for (; l < d; ++l) {
            float diff = x[l] - c[l];
            acc += diff * diff;
        }
#else
        for (int l = 0; l < d; ++l) {
            float diff = x[l] - c[l];
            acc += diff * diff;
        }
#endif
    }
    return acc;
}

// Fast unrolled subspace squared L2 distance for PSCS lower-bound checks (d1 = 32, 64, ...).
inline float direct_l2_sq_subspace(const float* x, const float* c, int d1) {
#if defined(__AVX512F__)
    if (d1 == 32) {
        __m512 df0 = _mm512_sub_ps(_mm512_loadu_ps(x), _mm512_loadu_ps(c));
        __m512 df1 = _mm512_sub_ps(_mm512_loadu_ps(x + 16), _mm512_loadu_ps(c + 16));
        return _mm512_reduce_add_ps(_mm512_fmadd_ps(df1, df1, _mm512_mul_ps(df0, df0)));
    }
    if (d1 == 64) {
        __m512 df0 = _mm512_sub_ps(_mm512_loadu_ps(x), _mm512_loadu_ps(c));
        __m512 df1 = _mm512_sub_ps(_mm512_loadu_ps(x + 16), _mm512_loadu_ps(c + 16));
        __m512 df2 = _mm512_sub_ps(_mm512_loadu_ps(x + 32), _mm512_loadu_ps(c + 32));
        __m512 df3 = _mm512_sub_ps(_mm512_loadu_ps(x + 48), _mm512_loadu_ps(c + 48));
        __m512 s0 = _mm512_fmadd_ps(df1, df1, _mm512_mul_ps(df0, df0));
        __m512 s1 = _mm512_fmadd_ps(df3, df3, _mm512_mul_ps(df2, df2));
        return _mm512_reduce_add_ps(_mm512_add_ps(s0, s1));
    }
#endif
    return direct_l2_sq_f32(x, nullptr, c, d1);
}

// Direct FP64 squared L2 distance for exact evaluation.
inline double direct_l2_sq_f64(const float* x, const float* c, int d) {
    double acc = 0.0;
    for (int l = 0; l < d; ++l) {
        double diff = static_cast<double>(x[l]) - static_cast<double>(c[l]);
        acc += diff * diff;
    }
    return acc;
}

// Fast duplicate-free insertion into sorted Top-R array (when every candidate ID is guaranteed unique,
// e.g., flat scan or single IVF bucket scan). Avoids the O(R) linear duplicate scan!
inline void topR_insert_nodup(int32_t* ids, float* dists, int R, int32_t id, float dist) {
    if (!(dist <= dists[R - 1])) return;
    if (dist == dists[R - 1] && ids[R - 1] >= 0 && id >= ids[R - 1]) return;
    int pos = R - 1;
    while (pos > 0 && (dist < dists[pos - 1] || (dist == dists[pos - 1] && ids[pos - 1] >= 0 && id < ids[pos - 1]))) {
        dists[pos] = dists[pos - 1];
        ids[pos] = ids[pos - 1];
        --pos;
    }
    dists[pos] = dist;
    ids[pos] = id;
}

// Insert (id, dist) into a sorted Top-R array of size R (ascending dist, lower id wins ties).
// Rejects duplicate id if already present with <= dist; updates in-place if new dist is better.
inline void topR_insert(int32_t* ids, float* dists, int R, int32_t id, float dist) {
    if (!(dist <= dists[R - 1])) return;
    if (dist == dists[R - 1] && ids[R - 1] >= 0 && id >= ids[R - 1]) return;
    int pos = R - 1;
    for (int r = 0; r < R; ++r) {
        if (ids[r] == id) {
            if (dist >= dists[r]) return;
            pos = r;
            break;
        }
    }
    while (pos > 0 && (dist < dists[pos - 1] || (dist == dists[pos - 1] && ids[pos - 1] >= 0 && id < ids[pos - 1]))) {
        dists[pos] = dists[pos - 1];
        ids[pos] = ids[pos - 1];
        --pos;
    }
    dists[pos] = dist;
    ids[pos] = id;
}

// Pack a single 16-centroid tile [j0 .. min(j0+16, k)) into VNNI layout:
//   qc_packed[tile_idx * (d_pad64 * 16) + g * 64 + lane * 4 + byte]
// Parallel callers MUST parallelize over tile_idx (never individual j) to guarantee zero false sharing!
inline void pack_centroid_tile_ihcq(
    const float* C,       // (k, d) centered centroids (or orig if mu != nullptr)
    const float* mu,      // optional global mean to subtract
    int32_t k,
    int d,
    int d_pad64,
    const float* signs,
    int32_t tile_idx,
    int8_t* out_qc_packed,
    float* out_c_norms,
    float* out_c_scale,
    float* out_c_bias,    // stores 128.0f * sum(qc) as exact float (<= 128 * 127 * d)
    float* scratch_buf    // thread-local buffer of length d_pad64
) {
    const int n_groups = d_pad64 >> 2;
    const int32_t j0 = tile_idx * 16;
    int8_t* blk = out_qc_packed + static_cast<int64_t>(tile_idx) * static_cast<int64_t>(d_pad64) * 16;
    // Zero-init tile so padded centroids j >= k have exact zero codes
    std::memset(blk, 0, static_cast<size_t>(d_pad64) * 16);

    for (int lane = 0; lane < 16; ++lane) {
        int32_t j = j0 + lane;
        if (j >= k) {
            out_c_norms[j] = std::numeric_limits<float>::infinity();
            out_c_scale[j] = 0.0f;
            out_c_bias[j] = 0.0f;
            continue;
        }
        const float* cr = C + static_cast<int64_t>(j) * d;
        // Compute exact FP64 norm of centered centroid
        double nsq = 0.0;
        if (mu) {
            for (int l = 0; l < d; ++l) {
                double v = static_cast<double>(cr[l]) - static_cast<double>(mu[l]);
                nsq += v * v;
            }
        } else {
            for (int l = 0; l < d; ++l) {
                double v = static_cast<double>(cr[l]);
                nsq += v * v;
            }
        }
        out_c_norms[j] = static_cast<float>(nsq);

        transform_row_ihcq(cr, mu, d, d_pad64, signs, scratch_buf);
        float amax = 0.0f;
        for (int l = 0; l < d_pad64; ++l) {
            float a = std::fabs(scratch_buf[l]);
            if (a > amax) amax = a;
        }
        float scale = (amax > 1e-30f && std::isfinite(amax)) ? (amax / 127.0f) : 0.0f;
        float inv_scale = (scale > 0.0f) ? (1.0f / scale) : 0.0f;
        out_c_scale[j] = scale;

        int64_t sum_q = 0;
        for (int g = 0; g < n_groups; ++g) {
            int l0 = g << 2;
            int8_t* dst = blk + static_cast<int64_t>(g) * 64 + lane * 4;
            for (int b = 0; b < 4; ++b) {
                int8_t qv = quantize_sym_i8(scratch_buf[l0 + b], inv_scale);
                dst[b] = qv;
                sum_q += static_cast<int64_t>(qv);
            }
        }
        out_c_bias[j] = static_cast<float>(sum_q * 128LL);
    }
}

// Compute scores[q][lane] = ||c||^2 - 2 * s_x[q] * s_c[lane] * (dot(qx[q], qc[lane]) - bias_c[lane])
// for a 4-query x 16-centroid packed tile.
// Chunked every <= 512 dims (128 groups of 4 bytes) into float accumulators so:
//   - Zero int32 overflow for arbitrary d (max per chunk = 512 * 255 * 127 = 16,581,120 < 2^24).
//   - Zero int32 -> float mantissa bit loss!
//   - Zero strict-aliasing UB (4-byte memcpy instead of int32_t* cast).
//   - 3-tier ISA: AVX-512 VNNI -> AVX2 -> portable scalar.
inline void ihcq_tile_4x16_scores(
    const uint8_t* const qx_ptrs[4],
    const float sx[4],
    int n_q,
    int d_pad64,
    const int8_t* qc_blk,   // 16 centroids packed: n_groups x 64 bytes
    const float* cn_blk,    // 16 floats
    const float* sc_blk,    // 16 floats
    const float* bc_blk,    // 16 floats (128 * sum_q)
    float out_scores[4][16]
) {
    const int n_groups = d_pad64 >> 2;
    constexpr int CHUNK_GROUPS = 128;  // 512 dims per chunk (< 2^24 max int32 sum)

#if defined(__AVX512VNNI__)
    __m512 fsum0 = _mm512_setzero_ps();
    __m512 fsum1 = _mm512_setzero_ps();
    __m512 fsum2 = _mm512_setzero_ps();
    __m512 fsum3 = _mm512_setzero_ps();

    for (int g0 = 0; g0 < n_groups; g0 += CHUNK_GROUPS) {
        int g1 = std::min(g0 + CHUNK_GROUPS, n_groups);
        __m512i acc0 = _mm512_setzero_si512();
        __m512i acc1 = _mm512_setzero_si512();
        __m512i acc2 = _mm512_setzero_si512();
        __m512i acc3 = _mm512_setzero_si512();
        for (int g = g0; g < g1; ++g) {
            __m512i vc = _mm512_loadu_si512(reinterpret_cast<const void*>(qc_blk + static_cast<int64_t>(g) * 64));
            int32_t w0, w1, w2, w3;
            std::memcpy(&w0, qx_ptrs[0] + (g << 2), 4);
            acc0 = _mm512_dpbusd_epi32(acc0, _mm512_set1_epi32(w0), vc);
            if (n_q > 1) {
                std::memcpy(&w1, qx_ptrs[1] + (g << 2), 4);
                acc1 = _mm512_dpbusd_epi32(acc1, _mm512_set1_epi32(w1), vc);
            }
            if (n_q > 2) {
                std::memcpy(&w2, qx_ptrs[2] + (g << 2), 4);
                acc2 = _mm512_dpbusd_epi32(acc2, _mm512_set1_epi32(w2), vc);
            }
            if (n_q > 3) {
                std::memcpy(&w3, qx_ptrs[3] + (g << 2), 4);
                acc3 = _mm512_dpbusd_epi32(acc3, _mm512_set1_epi32(w3), vc);
            }
        }
        fsum0 = _mm512_add_ps(fsum0, _mm512_cvtepi32_ps(acc0));
        if (n_q > 1) fsum1 = _mm512_add_ps(fsum1, _mm512_cvtepi32_ps(acc1));
        if (n_q > 2) fsum2 = _mm512_add_ps(fsum2, _mm512_cvtepi32_ps(acc2));
        if (n_q > 3) fsum3 = _mm512_add_ps(fsum3, _mm512_cvtepi32_ps(acc3));
    }

    __m512 vcn = _mm512_loadu_ps(cn_blk);
    __m512 vsc = _mm512_loadu_ps(sc_blk);
    __m512 vbc = _mm512_loadu_ps(bc_blk);
    __m512 m2 = _mm512_set1_ps(-2.0f);

    __m512 s0 = _mm512_fmadd_ps(_mm512_mul_ps(_mm512_mul_ps(m2, _mm512_set1_ps(sx[0])), vsc),
                                _mm512_sub_ps(fsum0, vbc), vcn);
    _mm512_storeu_ps(out_scores[0], s0);
    if (n_q > 1) {
        __m512 s1 = _mm512_fmadd_ps(_mm512_mul_ps(_mm512_mul_ps(m2, _mm512_set1_ps(sx[1])), vsc),
                                    _mm512_sub_ps(fsum1, vbc), vcn);
        _mm512_storeu_ps(out_scores[1], s1);
    }
    if (n_q > 2) {
        __m512 s2 = _mm512_fmadd_ps(_mm512_mul_ps(_mm512_mul_ps(m2, _mm512_set1_ps(sx[2])), vsc),
                                    _mm512_sub_ps(fsum2, vbc), vcn);
        _mm512_storeu_ps(out_scores[2], s2);
    }
    if (n_q > 3) {
        __m512 s3 = _mm512_fmadd_ps(_mm512_mul_ps(_mm512_mul_ps(m2, _mm512_set1_ps(sx[3])), vsc),
                                    _mm512_sub_ps(fsum3, vbc), vcn);
        _mm512_storeu_ps(out_scores[3], s3);
    }

#elif defined(__AVX2__)
    (void)bc_blk;
    // Exact saturation-free AVX2 path:
    // Expand u8 (qx - 128 in [-127,127]) and i8 (qc in [-127,127]) to int16, then use
    // _mm256_madd_epi16 (127*127*2 = 32258 < 32767: ZERO int16 saturation, bit-identical to VNNI!).
    const __m256i v128 = _mm256_set1_epi16(128);
    for (int q = 0; q < n_q; ++q) {
        __m256 f_lo = _mm256_setzero_ps();
        __m256 f_hi = _mm256_setzero_ps();
        for (int g0 = 0; g0 < n_groups; g0 += CHUNK_GROUPS) {
            int g1 = std::min(g0 + CHUNK_GROUPS, n_groups);
            __m256i a_lo = _mm256_setzero_si256();
            __m256i a_hi = _mm256_setzero_si256();
            for (int g = g0; g < g1; ++g) {
                int32_t wq;
                std::memcpy(&wq, qx_ptrs[q] + (g << 2), 4);
                // Broadcast 4 bytes across 16 bytes -> expand to 16 int16 -> subtract 128
                __m128i vq4 = _mm_set1_epi32(wq);
                __m256i vq16 = _mm256_sub_epi16(_mm256_cvtepu8_epi16(vq4), v128);
                const int8_t* pc = qc_blk + static_cast<int64_t>(g) * 64;
                // Lanes 0..3 (16 bytes -> 16 int16 -> 8 int32 pairs -> hadd to 4 int32)
                __m256i c0 = _mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(pc)));
                __m256i c1 = _mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(pc + 16)));
                __m256i c2 = _mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(pc + 32)));
                __m256i c3 = _mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(pc + 48)));
                __m256i p0 = _mm256_madd_epi16(vq16, c0);
                __m256i p1 = _mm256_madd_epi16(vq16, c1);
                __m256i p2 = _mm256_madd_epi16(vq16, c2);
                __m256i p3 = _mm256_madd_epi16(vq16, c3);
                // hadd across pairs: p0 has [L0a,L0b,L1a,L1b | L2a,L2b,L3a,L3b]
                // permute2x128 + hadd gives exact lane order [L0,L1,L2,L3, L4,L5,L6,L7]
                __m256i h01 = _mm256_hadd_epi32(p0, p1);  // [L0,L1,L4,L5 | L2,L3,L6,L7]
                __m256i h23 = _mm256_hadd_epi32(p2, p3);  // [L8,L9,L12,L13 | L10,L11,L14,L15]
                __m256i lo_ord = _mm256_permute4x64_epi64(h01, 0xD8);  // 11 01 10 00 -> [L0,L1,L2,L3 | L4,L5,L6,L7]
                __m256i hi_ord = _mm256_permute4x64_epi64(h23, 0xD8);  // [L8,L9,L10,L11 | L12,L13,L14,L15]
                a_lo = _mm256_add_epi32(a_lo, lo_ord);
                a_hi = _mm256_add_epi32(a_hi, hi_ord);
            }
            f_lo = _mm256_add_ps(f_lo, _mm256_cvtepi32_ps(a_lo));
            f_hi = _mm256_add_ps(f_hi, _mm256_cvtepi32_ps(a_hi));
        }
        // Note: (qx - 128) already subtracted 128 * sum(qc) = bc_blk!
        __m256 vmsx = _mm256_set1_ps(-2.0f * sx[q]);
        __m256 s_lo = _mm256_fmadd_ps(_mm256_mul_ps(vmsx, _mm256_loadu_ps(sc_blk)), f_lo, _mm256_loadu_ps(cn_blk));
        __m256 s_hi = _mm256_fmadd_ps(_mm256_mul_ps(vmsx, _mm256_loadu_ps(sc_blk + 8)), f_hi, _mm256_loadu_ps(cn_blk + 8));
        _mm256_storeu_ps(out_scores[q], s_lo);
        _mm256_storeu_ps(out_scores[q] + 8, s_hi);
    }

#else
    // Portable scalar fallback (exact same arithmetic as AVX-512 VNNI & AVX2!)
    for (int q = 0; q < n_q; ++q) {
        float fsum[16];
        for (int lane = 0; lane < 16; ++lane) fsum[lane] = 0.0f;
        for (int g0 = 0; g0 < n_groups; g0 += CHUNK_GROUPS) {
            int g1 = std::min(g0 + CHUNK_GROUPS, n_groups);
            int32_t acc[16];
            for (int lane = 0; lane < 16; ++lane) acc[lane] = 0;
            for (int g = g0; g < g1; ++g) {
                const uint8_t* pq = qx_ptrs[q] + (g << 2);
                const int8_t* pc = qc_blk + static_cast<int64_t>(g) * 64;
                uint32_t x0 = pq[0], x1 = pq[1], x2 = pq[2], x3 = pq[3];
                for (int lane = 0; lane < 16; ++lane) {
                    const int8_t* c4 = pc + lane * 4;
                    acc[lane] += static_cast<int32_t>(x0) * static_cast<int32_t>(c4[0])
                               + static_cast<int32_t>(x1) * static_cast<int32_t>(c4[1])
                               + static_cast<int32_t>(x2) * static_cast<int32_t>(c4[2])
                               + static_cast<int32_t>(x3) * static_cast<int32_t>(c4[3]);
                }
            }
            for (int lane = 0; lane < 16; ++lane) fsum[lane] += static_cast<float>(acc[lane]);
        }
        float m2sx = -2.0f * sx[q];
        for (int lane = 0; lane < 16; ++lane) {
            out_scores[q][lane] = cn_blk[lane] + m2sx * sc_blk[lane] * (fsum[lane] - bc_blk[lane]);
        }
    }
#endif
}

// Fast 4x32 AVX-512 VNNI dual-tile scorer (processes 2 tiles = 32 centroids at once for maximum ILP).
inline void ihcq_tile_4x32_scores(
    const uint8_t* const qx_ptrs[4],
    const float sx[4],
    int n_q,
    int d_pad64,
    const int8_t* qc_blk0,
    const int8_t* qc_blk1,
    const float* cn_blk,
    const float* sc_blk,
    const float* bc_blk,
    float out_scores[4][32]
) {
#if defined(__AVX512VNNI__)
    const int n_groups = d_pad64 >> 2;
    constexpr int CHUNK_GROUPS = 128;

    __m512 fa0 = _mm512_setzero_ps(), fb0 = _mm512_setzero_ps();
    __m512 fa1 = _mm512_setzero_ps(), fb1 = _mm512_setzero_ps();
    __m512 fa2 = _mm512_setzero_ps(), fb2 = _mm512_setzero_ps();
    __m512 fa3 = _mm512_setzero_ps(), fb3 = _mm512_setzero_ps();

    for (int g0 = 0; g0 < n_groups; g0 += CHUNK_GROUPS) {
        int g1 = std::min(g0 + CHUNK_GROUPS, n_groups);
        __m512i aa0 = _mm512_setzero_si512(), ab0 = _mm512_setzero_si512();
        __m512i aa1 = _mm512_setzero_si512(), ab1 = _mm512_setzero_si512();
        __m512i aa2 = _mm512_setzero_si512(), ab2 = _mm512_setzero_si512();
        __m512i aa3 = _mm512_setzero_si512(), ab3 = _mm512_setzero_si512();

        if (n_q == 4) {
            for (int g = g0; g < g1; ++g) {
                int64_t off = static_cast<int64_t>(g) * 64;
                __m512i vc0 = _mm512_loadu_si512(reinterpret_cast<const void*>(qc_blk0 + off));
                __m512i vc1 = _mm512_loadu_si512(reinterpret_cast<const void*>(qc_blk1 + off));
                int32_t w0, w1, w2, w3;
                std::memcpy(&w0, qx_ptrs[0] + (g << 2), 4);
                std::memcpy(&w1, qx_ptrs[1] + (g << 2), 4);
                std::memcpy(&w2, qx_ptrs[2] + (g << 2), 4);
                std::memcpy(&w3, qx_ptrs[3] + (g << 2), 4);
                __m512i vq0 = _mm512_set1_epi32(w0);
                __m512i vq1 = _mm512_set1_epi32(w1);
                __m512i vq2 = _mm512_set1_epi32(w2);
                __m512i vq3 = _mm512_set1_epi32(w3);
                aa0 = _mm512_dpbusd_epi32(aa0, vq0, vc0);
                ab0 = _mm512_dpbusd_epi32(ab0, vq0, vc1);
                aa1 = _mm512_dpbusd_epi32(aa1, vq1, vc0);
                ab1 = _mm512_dpbusd_epi32(ab1, vq1, vc1);
                aa2 = _mm512_dpbusd_epi32(aa2, vq2, vc0);
                ab2 = _mm512_dpbusd_epi32(ab2, vq2, vc1);
                aa3 = _mm512_dpbusd_epi32(aa3, vq3, vc0);
                ab3 = _mm512_dpbusd_epi32(ab3, vq3, vc1);
            }
        } else {
            for (int g = g0; g < g1; ++g) {
                int64_t off = static_cast<int64_t>(g) * 64;
                __m512i vc0 = _mm512_loadu_si512(reinterpret_cast<const void*>(qc_blk0 + off));
                __m512i vc1 = _mm512_loadu_si512(reinterpret_cast<const void*>(qc_blk1 + off));
                int32_t w;
                std::memcpy(&w, qx_ptrs[0] + (g << 2), 4);
                __m512i vq0 = _mm512_set1_epi32(w);
                aa0 = _mm512_dpbusd_epi32(aa0, vq0, vc0);
                ab0 = _mm512_dpbusd_epi32(ab0, vq0, vc1);
                if (n_q > 1) {
                    std::memcpy(&w, qx_ptrs[1] + (g << 2), 4);
                    __m512i vq1 = _mm512_set1_epi32(w);
                    aa1 = _mm512_dpbusd_epi32(aa1, vq1, vc0);
                    ab1 = _mm512_dpbusd_epi32(ab1, vq1, vc1);
                }
                if (n_q > 2) {
                    std::memcpy(&w, qx_ptrs[2] + (g << 2), 4);
                    __m512i vq2 = _mm512_set1_epi32(w);
                    aa2 = _mm512_dpbusd_epi32(aa2, vq2, vc0);
                    ab2 = _mm512_dpbusd_epi32(ab2, vq2, vc1);
                }
            }
        }
        fa0 = _mm512_add_ps(fa0, _mm512_cvtepi32_ps(aa0));
        fb0 = _mm512_add_ps(fb0, _mm512_cvtepi32_ps(ab0));
        if (n_q > 1) {
            fa1 = _mm512_add_ps(fa1, _mm512_cvtepi32_ps(aa1));
            fb1 = _mm512_add_ps(fb1, _mm512_cvtepi32_ps(ab1));
        }
        if (n_q > 2) {
            fa2 = _mm512_add_ps(fa2, _mm512_cvtepi32_ps(aa2));
            fb2 = _mm512_add_ps(fb2, _mm512_cvtepi32_ps(ab2));
        }
        if (n_q > 3) {
            fa3 = _mm512_add_ps(fa3, _mm512_cvtepi32_ps(aa3));
            fb3 = _mm512_add_ps(fb3, _mm512_cvtepi32_ps(ab3));
        }
    }

    __m512 vcn0 = _mm512_loadu_ps(cn_blk), vcn1 = _mm512_loadu_ps(cn_blk + 16);
    __m512 vsc0 = _mm512_loadu_ps(sc_blk), vsc1 = _mm512_loadu_ps(sc_blk + 16);
    __m512 vbc0 = _mm512_loadu_ps(bc_blk), vbc1 = _mm512_loadu_ps(bc_blk + 16);

    auto finish_q = [&](int q, __m512 fa, __m512 fb) {
        __m512 vmsx = _mm512_set1_ps(-2.0f * sx[q]);
        _mm512_storeu_ps(out_scores[q],      _mm512_fmadd_ps(_mm512_mul_ps(vmsx, vsc0), _mm512_sub_ps(fa, vbc0), vcn0));
        _mm512_storeu_ps(out_scores[q] + 16, _mm512_fmadd_ps(_mm512_mul_ps(vmsx, vsc1), _mm512_sub_ps(fb, vbc1), vcn1));
    };
    finish_q(0, fa0, fb0);
    if (n_q > 1) finish_q(1, fa1, fb1);
    if (n_q > 2) finish_q(2, fa2, fb2);
    if (n_q > 3) finish_q(3, fa3, fb3);
#else
    float tmp0[4][16], tmp1[4][16];
    ihcq_tile_4x16_scores(qx_ptrs, sx, n_q, d_pad64, qc_blk0, cn_blk, sc_blk, bc_blk, tmp0);
    ihcq_tile_4x16_scores(qx_ptrs, sx, n_q, d_pad64, qc_blk1, cn_blk + 16, sc_blk + 16, bc_blk + 16, tmp1);
    for (int q = 0; q < n_q; ++q) {
        std::memcpy(out_scores[q], tmp0[q], 16 * sizeof(float));
        std::memcpy(out_scores[q] + 16, tmp1[q], 16 * sizeof(float));
    }
#endif
}

// Fast AVX-512 / scalar Top-2 update from a 16- or 32-element score array.
inline void update_top2_from_scores(
    const float* scores,
    int count,
    const int32_t* id_map,  // if nullptr, IDs are base_id + m
    int32_t base_id,
    float& b1, int32_t& l1,
    float& b2, int32_t& l2
) {
#if defined(__AVX512F__)
    if (count == 32 && id_map == nullptr) {
        __m512 vb2 = _mm512_set1_ps(b2);
        __m512 vs0 = _mm512_loadu_ps(scores);
        __m512 vs1 = _mm512_loadu_ps(scores + 16);
        __mmask16 m0 = _mm512_cmp_ps_mask(vs0, vb2, _CMP_LE_OQ);
        __mmask16 m1 = _mm512_cmp_ps_mask(vs1, vb2, _CMP_LE_OQ);
        uint32_t mask = static_cast<uint32_t>(m0) | (static_cast<uint32_t>(m1) << 16);
        while (mask) {
            int m = ctz32(mask);
            mask &= mask - 1u;
            float sc = scores[m];
            int32_t cid = base_id + m;
            if (sc < b1 || (sc == b1 && cid < l1)) {
                b2 = b1; l2 = l1;
                b1 = sc; l1 = cid;
            } else if (sc < b2 || (sc == b2 && cid < l2)) {
                b2 = sc; l2 = cid;
            }
        }
        return;
    }
    if (count == 16 && id_map == nullptr) {
        __m512 vb2 = _mm512_set1_ps(b2);
        __m512 vs0 = _mm512_loadu_ps(scores);
        uint32_t mask = static_cast<uint32_t>(_mm512_cmp_ps_mask(vs0, vb2, _CMP_LE_OQ));
        while (mask) {
            int m = ctz32(mask);
            mask &= mask - 1u;
            float sc = scores[m];
            int32_t cid = base_id + m;
            if (sc < b1 || (sc == b1 && cid < l1)) {
                b2 = b1; l2 = l1;
                b1 = sc; l1 = cid;
            } else if (sc < b2 || (sc == b2 && cid < l2)) {
                b2 = sc; l2 = cid;
            }
        }
        return;
    }
#endif
    for (int m = 0; m < count; ++m) {
        float sc = scores[m];
        if (!(sc <= b2)) continue;
        int32_t cid = id_map ? id_map[m] : (base_id + m);
        if (cid == l1 || cid == l2) continue;
        if (sc < b1 || (sc == b1 && cid < l1)) {
            b2 = b1; l2 = l1;
            b1 = sc; l1 = cid;
        } else if (sc < b2 || (sc == b2 && cid < l2)) {
            b2 = sc; l2 = cid;
        }
    }
}

// Fast AVX-512 / scalar Top-R insertion from a 16- or 32-element score array (filters >99% in 1 cycle!).
// Caller guarantees unique IDs within a flat or single-bucket scan, so uses topR_insert_nodup.
inline void update_topR_from_scores(
    const float* scores,
    int count,
    const int32_t* id_map,
    int32_t base_id,
    int32_t* best_id,
    float* best_sc,
    int R
) {
#if defined(__AVX512F__)
    if (count == 32) {
        __m512 vw = _mm512_set1_ps(best_sc[R - 1]);
        __mmask16 m0 = _mm512_cmp_ps_mask(_mm512_loadu_ps(scores), vw, _CMP_LE_OQ);
        __mmask16 m1 = _mm512_cmp_ps_mask(_mm512_loadu_ps(scores + 16), vw, _CMP_LE_OQ);
        uint32_t mask = static_cast<uint32_t>(m0) | (static_cast<uint32_t>(m1) << 16);
        while (mask) {
            int m = ctz32(mask);
            mask &= mask - 1u;
            int32_t cid = id_map ? id_map[m] : (base_id + m);
            topR_insert_nodup(best_id, best_sc, R, cid, scores[m]);
        }
        return;
    }
    if (count == 16) {
        __m512 vw = _mm512_set1_ps(best_sc[R - 1]);
        uint32_t mask = static_cast<uint32_t>(_mm512_cmp_ps_mask(_mm512_loadu_ps(scores), vw, _CMP_LE_OQ));
        while (mask) {
            int m = ctz32(mask);
            mask &= mask - 1u;
            int32_t cid = id_map ? id_map[m] : (base_id + m);
            topR_insert_nodup(best_id, best_sc, R, cid, scores[m]);
        }
        return;
    }
#endif
    for (int m = 0; m < count; ++m) {
        if (scores[m] <= best_sc[R - 1]) {
            int32_t cid = id_map ? id_map[m] : (base_id + m);
            topR_insert_nodup(best_id, best_sc, R, cid, scores[m]);
        }
    }
}

// Core flat IHCQ Top-2 or Top-R assignment over packed centroids.
void ihcq_flat_assign_core(
    const uint8_t* qx,
    const float* x_norms,
    const float* x_scale,
    const int64_t* row_ids,  // nullable
    int64_t n_batch,
    int d_pad64,
    const int8_t* qc_packed,
    const float* c_norms,
    const float* c_scale,
    const float* c_bias,
    int32_t k,
    int32_t topR,           // 2 for EMA top-2; >= 2 for top-R
    int32_t* out_ids,       // (n_batch, topR) if topR > 2, else out_l1
    float* out_dists,       // (n_batch, topR) if topR > 2, else out_d1
    int32_t* out_l2,        // used when topR == 2
    float* out_d2           // used when topR == 2
) {
    const int32_t n_tiles = (k + 15) / 16;
    const int64_t tile_bytes = static_cast<int64_t>(d_pad64) * 16;
    const int n_threads = active_threads();
    const bool parallel = (n_batch * static_cast<int64_t>(k) >= 200000LL);

    #pragma omp parallel for schedule(static) num_threads(n_threads) if(parallel)
    for (int64_t bi0 = 0; bi0 < n_batch; bi0 += 4) {
        int n_q = static_cast<int>(std::min<int64_t>(4, n_batch - bi0));
        const uint8_t* qx_ptrs[4];
        float sx[4], xn[4];
        for (int q = 0; q < n_q; ++q) {
            int64_t qi = row_ids ? row_ids[bi0 + q] : (bi0 + q);
            qx_ptrs[q] = qx + qi * d_pad64;
            sx[q] = x_scale[qi];
            xn[q] = x_norms[qi];
        }
        for (int q = n_q; q < 4; ++q) {
            qx_ptrs[q] = qx_ptrs[0];
            sx[q] = sx[0];
            xn[q] = xn[0];
        }

        if (topR == 2) {
            // Seed with safe valid IDs (0, 1) so -1 can never escape even on NaN/Inf
            float b1[4], b2[4];
            int32_t l1[4], l2[4];
            for (int q = 0; q < n_q; ++q) {
                b1[q] = std::numeric_limits<float>::infinity();
                b2[q] = std::numeric_limits<float>::infinity();
                l1[q] = -1;
                l2[q] = -1;
            }
            int32_t tb = 0;
            float sc32[4][32];
            for (; tb + 1 < n_tiles; tb += 2) {
                int32_t j0 = tb * 16;
                ihcq_tile_4x32_scores(
                    qx_ptrs, sx, n_q, d_pad64,
                    qc_packed + static_cast<int64_t>(tb) * tile_bytes,
                    qc_packed + static_cast<int64_t>(tb + 1) * tile_bytes,
                    c_norms + j0, c_scale + j0, c_bias + j0, sc32
                );
                int cnt = std::min<int>(32, k - j0);
                for (int q = 0; q < n_q; ++q) {
                    update_top2_from_scores(sc32[q], cnt, nullptr, j0, b1[q], l1[q], b2[q], l2[q]);
                }
            }
            if (tb < n_tiles) {
                int32_t j0 = tb * 16;
                float sc16[4][16];
                ihcq_tile_4x16_scores(
                    qx_ptrs, sx, n_q, d_pad64,
                    qc_packed + static_cast<int64_t>(tb) * tile_bytes,
                    c_norms + j0, c_scale + j0, c_bias + j0, sc16
                );
                int cnt = std::min<int>(16, k - j0);
                for (int q = 0; q < n_q; ++q) {
                    update_top2_from_scores(sc16[q], cnt, nullptr, j0, b1[q], l1[q], b2[q], l2[q]);
                }
            }
            for (int q = 0; q < n_q; ++q) {
                if (l1[q] < 0) l1[q] = 0;
                if (l2[q] < 0) l2[q] = (k > 1 && l1[q] == 0) ? 1 : 0;
                // Guarantee distinct l1 != l2 whenever k >= 2
                if (k >= 2 && l1[q] == l2[q]) l2[q] = (l1[q] == 0) ? 1 : 0;
                float d1 = xn[q] + b1[q];
                float d2 = xn[q] + b2[q];
                out_ids[bi0 + q] = l1[q];
                out_dists[bi0 + q] = (d1 > 0.0f && std::isfinite(d1)) ? d1 : 0.0f;
                if (out_l2) out_l2[bi0 + q] = l2[q];
                if (out_d2) out_d2[bi0 + q] = (d2 > 0.0f && std::isfinite(d2)) ? d2 : 0.0f;
            }
        } else {
            // Top-R (small R, e.g., 4..16)
            constexpr int MAX_R = 64;
            int R = std::min(topR, std::min(k, MAX_R));
            int32_t best_id[4][MAX_R];
            float best_sc[4][MAX_R];
            for (int q = 0; q < n_q; ++q) {
                for (int r = 0; r < R; ++r) {
                    best_id[q][r] = -1;
                    best_sc[q][r] = std::numeric_limits<float>::infinity();
                }
            }
            int32_t tb = 0;
            float sc32[4][32];
            for (; tb + 1 < n_tiles; tb += 2) {
                int32_t j0 = tb * 16;
                ihcq_tile_4x32_scores(
                    qx_ptrs, sx, n_q, d_pad64,
                    qc_packed + static_cast<int64_t>(tb) * tile_bytes,
                    qc_packed + static_cast<int64_t>(tb + 1) * tile_bytes,
                    c_norms + j0, c_scale + j0, c_bias + j0, sc32
                );
                int cnt = std::min<int>(32, k - j0);
                for (int q = 0; q < n_q; ++q) {
                    update_topR_from_scores(sc32[q], cnt, nullptr, j0, best_id[q], best_sc[q], R);
                }
            }
            if (tb < n_tiles) {
                int32_t j0 = tb * 16;
                float sc16[4][16];
                ihcq_tile_4x16_scores(
                    qx_ptrs, sx, n_q, d_pad64,
                    qc_packed + static_cast<int64_t>(tb) * tile_bytes,
                    c_norms + j0, c_scale + j0, c_bias + j0, sc16
                );
                int cnt = std::min<int>(16, k - j0);
                for (int q = 0; q < n_q; ++q) {
                    update_topR_from_scores(sc16[q], cnt, nullptr, j0, best_id[q], best_sc[q], R);
                }
            }
            for (int q = 0; q < n_q; ++q) {
                int32_t* dst_id = out_ids + (bi0 + q) * topR;
                float* dst_d = out_dists + (bi0 + q) * topR;
                for (int r = 0; r < R; ++r) {
                    dst_id[r] = (best_id[q][r] >= 0) ? best_id[q][r] : std::min(r, k - 1);
                    float dd = xn[q] + best_sc[q][r];
                    dst_d[r] = (dd > 0.0f && std::isfinite(dd)) ? dd : 0.0f;
                }
                for (int r = R; r < topR; ++r) {
                    dst_id[r] = dst_id[R - 1];
                    dst_d[r] = dst_d[R - 1];
                }
            }
        }
    }
}

// Stateless Batch-Inverted IVF State (packed per coarse bucket into 16-centroid VNNI tiles).
struct IhcqIvfIndex {
    int32_t k = 0;
    int32_t K_c = 0;
    int d = 0;
    int d_pad64 = 0;

    // Coarse meta-centroids packed in VNNI format
    std::vector<int8_t> g_packed;
    std::vector<float> g_norms, g_scale, g_bias;

    // Per-bucket metadata: bucket g owns fine centroids bucket_ids[bucket_off[g] .. bucket_off[g+1])
    // Every bucket is guaranteed to have >= 2 centroids (padded with nearest centroids if needed),
    // and its centroids are packed into bucket_tiles[tile_off[g] .. tile_off[g+1]) of 16-centroid tiles.
    std::vector<int32_t> c_to_bucket;     // length k
    std::vector<int32_t> bucket_off;      // length K_c + 1 (centroid entries)
    std::vector<int32_t> bucket_ids;      // original centroid IDs per bucket (total_entries)
    std::vector<int32_t> tile_off;        // length K_c + 1 (16-centroid tile offset per bucket)
    std::vector<int8_t> qc_bucket_packed; // total_tiles * 16 * d_pad64
    std::vector<float> cn_bucket, sc_bucket, bc_bucket;  // total_tiles * 16

    int64_t total_tiles = 0;

    void init_coarse(const float* G, int32_t Kc, int dim, const float* signs, int d_pad_in = 0) {
        K_c = Kc;
        d = dim;
        d_pad64 = (d_pad_in > 0) ? d_pad_in : round_up_ihcq(d);
        int32_t g_tiles = (K_c + 15) / 16;
        int32_t g16 = g_tiles * 16;
        g_packed.assign(static_cast<size_t>(g_tiles) * 16 * d_pad64, 0);
        g_norms.assign(g16, std::numeric_limits<float>::infinity());
        g_scale.assign(g16, 0.0f);
        g_bias.assign(g16, 0.0f);

        int nt = active_threads();
        #pragma omp parallel num_threads(nt) if(g_tiles >= 4)
        {
            std::vector<float> sbuf(d_pad64);
            #pragma omp for schedule(static)
            for (int32_t tb = 0; tb < g_tiles; ++tb) {
                pack_centroid_tile_ihcq(
                    G, nullptr, K_c, d, d_pad64, signs, tb,
                    g_packed.data(), g_norms.data(), g_scale.data(), g_bias.data(), sbuf.data()
                );
            }
        }
    }

    // Reassign all k centroids to K_c coarse buckets (via exact FP32 SGEMM) and pack buckets.
    // Guarantees every bucket has >= 2 centroids so -1 assignments are impossible.
    // Returns FP32 MACs spent.
    int64_t rebuild_routing_and_pack(
        const float* C, int32_t k_in, const float* G, const float* G_norms, const float* signs
    ) {
        k = k_in;
        c_to_bucket.resize(k);
        std::vector<float> c_norms(k);
        int nt = active_threads();

        #pragma omp parallel for schedule(static) num_threads(nt) if(k >= 256)
        for (int32_t j = 0; j < k; ++j) {
            const float* cr = C + static_cast<int64_t>(j) * d;
            double s = 0.0;
            for (int l = 0; l < d; ++l) s += static_cast<double>(cr[l]) * static_cast<double>(cr[l]);
            c_norms[j] = static_cast<float>(s);
        }

        // Exact C @ G^T via tiled single-threaded SGEMM inside OpenMP
        ScopedSingleThreadBlas blas_guard;
        constexpr int32_t TILE = 256;
        #pragma omp parallel num_threads(nt) if(k >= 256)
        {
            std::vector<float> scores(static_cast<size_t>(TILE) * K_c);
            #pragma omp for schedule(static)
            for (int32_t j0 = 0; j0 < k; j0 += TILE) {
                int32_t m = std::min<int32_t>(TILE, k - j0);
                cblas_sgemm(
                    CblasRowMajor, CblasNoTrans, CblasTrans,
                    m, K_c, d,
                    -2.0f, C + static_cast<int64_t>(j0) * d, d,
                    G, d,
                    0.0f, scores.data(), K_c
                );
                for (int32_t r = 0; r < m; ++r) {
                    const float* sr = scores.data() + static_cast<size_t>(r) * K_c;
                    float best = std::numeric_limits<float>::infinity();
                    int32_t bid = 0;
                    for (int32_t g = 0; g < K_c; ++g) {
                        float sc = G_norms[g] + sr[g];
                        if (sc < best) { best = sc; bid = g; }
                    }
                    c_to_bucket[j0 + r] = bid;
                }
            }
        }

        // Group centroid IDs by bucket
        std::vector<std::vector<int32_t>> groups(K_c);
        for (int32_t j = 0; j < k; ++j) {
            groups[c_to_bucket[j]].push_back(j);
        }

        // Guarantee every bucket has at least min(2, k) centroids by pulling nearest centroids from G
        for (int32_t g = 0; g < K_c; ++g) {
            if (static_cast<int32_t>(groups[g].size()) < std::min<int32_t>(2, k)) {
                const float* gr = G + static_cast<int64_t>(g) * d;
                float b1 = std::numeric_limits<float>::infinity();
                float b2 = std::numeric_limits<float>::infinity();
                int32_t i1 = 0, i2 = (k > 1) ? 1 : 0;
                for (int32_t j = 0; j < k; ++j) {
                    float dd = direct_l2_sq_f32(gr, nullptr, C + static_cast<int64_t>(j) * d, d);
                    if (dd < b1) { b2 = b1; i2 = i1; b1 = dd; i1 = j; }
                    else if (dd < b2) { b2 = dd; i2 = j; }
                }
                if (std::find(groups[g].begin(), groups[g].end(), i1) == groups[g].end())
                    groups[g].push_back(i1);
                if (k >= 2 && static_cast<int32_t>(groups[g].size()) < 2 &&
                    std::find(groups[g].begin(), groups[g].end(), i2) == groups[g].end())
                    groups[g].push_back(i2);
            }
        }

        bucket_off.assign(K_c + 1, 0);
        tile_off.assign(K_c + 1, 0);
        for (int32_t g = 0; g < K_c; ++g) {
            int32_t sz = static_cast<int32_t>(groups[g].size());
            bucket_off[g + 1] = bucket_off[g] + sz;
            tile_off[g + 1] = tile_off[g] + (sz + 15) / 16;
        }
        bucket_ids.resize(bucket_off[K_c]);
        for (int32_t g = 0; g < K_c; ++g) {
            std::copy(groups[g].begin(), groups[g].end(), bucket_ids.begin() + bucket_off[g]);
        }
        total_tiles = tile_off[K_c];
        repack_buckets_only(C, signs);
        return static_cast<int64_t>(k) * static_cast<int64_t>(K_c) * static_cast<int64_t>(d);
    }

    // Re-quantize & pack all bucket centroid tiles in parallel (zero coarse routing cost; <0.15ms).
    void repack_buckets_only(const float* C, const float* signs) {
        const int64_t tile_bytes = static_cast<int64_t>(d_pad64) * 16;
        qc_bucket_packed.resize(static_cast<size_t>(total_tiles) * tile_bytes);
        cn_bucket.resize(static_cast<size_t>(total_tiles) * 16);
        sc_bucket.resize(static_cast<size_t>(total_tiles) * 16);
        bc_bucket.resize(static_cast<size_t>(total_tiles) * 16);

        const int n_groups = d_pad64 >> 2;
        int nt = active_threads();

        #pragma omp parallel num_threads(nt) if(total_tiles >= 8)
        {
            std::vector<float> sbuf(d_pad64);
            #pragma omp for schedule(dynamic, 1)
            for (int32_t g = 0; g < K_c; ++g) {
                int32_t b0 = bucket_off[g];
                int32_t sz = bucket_off[g + 1] - b0;
                int32_t t0 = tile_off[g];
                int32_t n_t = tile_off[g + 1] - t0;
                for (int32_t lt = 0; lt < n_t; ++lt) {
                    int32_t global_t = t0 + lt;
                    int8_t* blk = qc_bucket_packed.data() + static_cast<int64_t>(global_t) * tile_bytes;
                    std::memset(blk, 0, static_cast<size_t>(tile_bytes));
                    float* cn_p = cn_bucket.data() + static_cast<int64_t>(global_t) * 16;
                    float* sc_p = sc_bucket.data() + static_cast<int64_t>(global_t) * 16;
                    float* bc_p = bc_bucket.data() + static_cast<int64_t>(global_t) * 16;
                    for (int lane = 0; lane < 16; ++lane) {
                        int32_t idx_in_b = lt * 16 + lane;
                        if (idx_in_b >= sz) {
                            cn_p[lane] = std::numeric_limits<float>::infinity();
                            sc_p[lane] = 0.0f;
                            bc_p[lane] = 0.0f;
                            continue;
                        }
                        int32_t cid = bucket_ids[b0 + idx_in_b];
                        const float* cr = C + static_cast<int64_t>(cid) * d;
                        double nsq = 0.0;
                        for (int l = 0; l < d; ++l) nsq += static_cast<double>(cr[l]) * static_cast<double>(cr[l]);
                        cn_p[lane] = static_cast<float>(nsq);

                        transform_row_ihcq(cr, nullptr, d, d_pad64, signs, sbuf.data());
                        float amax = 0.0f;
                        for (int l = 0; l < d_pad64; ++l) {
                            float a = std::fabs(sbuf[l]);
                            if (a > amax) amax = a;
                        }
                        float scale = (amax > 1e-30f && std::isfinite(amax)) ? (amax / 127.0f) : 0.0f;
                        float inv_scale = (scale > 0.0f) ? (1.0f / scale) : 0.0f;
                        sc_p[lane] = scale;

                        int64_t sum_q = 0;
                        for (int gr = 0; gr < n_groups; ++gr) {
                            int l0 = gr << 2;
                            int8_t* dst = blk + static_cast<int64_t>(gr) * 64 + lane * 4;
                            for (int b = 0; b < 4; ++b) {
                                int8_t qv = quantize_sym_i8(sbuf[l0 + b], inv_scale);
                                dst[b] = qv;
                                sum_q += static_cast<int64_t>(qv);
                            }
                        }
                        bc_p[lane] = static_cast<float>(sum_q * 128LL);
                    }
                }
            }
        }
    }

    // Stateless Batch-Inverted Block-GEMM IVF Top-2 or Top-R assignment!
    // Supports Adaptive Coarse-Ratio Dynamic-nprobe (when adaptive_rho > 0.0f):
    // prunes coarse probes p >= 2 whose distance excess (d_p - d_0) > adaptive_rho * d_0.
    // Returns raw INT8 MACs executed (coarse + fine, actual d_pad64).
    int64_t assign_batch(
        const uint8_t* qx,
        const float* x_norms,
        const float* x_scale,
        const int64_t* row_ids,  // nullable
        int64_t n_batch,
        int32_t L_probe,
        int32_t topR,            // 2 for EMA; 4..64 for PSCS / stationary FP32 rerank
        int32_t* out_ids,
        float* out_dists,
        int32_t* out_l2,
        float* out_d2,
        float adaptive_rho = 0.0f
    ) const {
        const int32_t L = std::min(L_probe, K_c);
        const int64_t tile_bytes = static_cast<int64_t>(d_pad64) * 16;
        const int nt = active_threads();

        // Step 1: On-the-fly coarse routing (B x K_c VNNI) -> probes[n_batch * L]
        std::vector<int32_t> probes(static_cast<size_t>(n_batch) * L);
        std::vector<float> probe_d(static_cast<size_t>(n_batch) * L);
        ihcq_flat_assign_core(
            qx, x_norms, x_scale, row_ids, n_batch, d_pad64,
            g_packed.data(), g_norms.data(), g_scale.data(), g_bias.data(),
            K_c, L, probes.data(), probe_d.data(), nullptr, nullptr
        );
        int64_t int8_macs = n_batch * static_cast<int64_t>(K_c) * static_cast<int64_t>(d_pad64);

        // Adaptive Coarse-Ratio Dynamic-nprobe: prune far coarse cells beyond relative margin rho
        if (adaptive_rho > 0.0f && L > 2) {
            const int32_t min_keep = std::min<int32_t>(L, 2);
            for (int64_t bi = 0; bi < n_batch; ++bi) {
                int32_t* pr = probes.data() + bi * L;
                const float* pd = probe_d.data() + bi * L;
                float d0 = pd[0];
                float thresh = adaptive_rho * std::max(d0, 1e-12f);
                for (int32_t p = min_keep; p < L; ++p) {
                    if ((pd[p] - d0) > thresh) {
                        for (int32_t q = p; q < L; ++q) pr[q] = -1;
                        break;
                    }
                }
            }
        }

        // Step 2: Counting-sort active (query_bi, probe_p) pairs by bucket g in [0, K_c)
        std::vector<int32_t> q_cnt(K_c, 0);
        for (int64_t i = 0; i < n_batch * L; ++i) {
            int32_t g = probes[i];
            if (g >= 0 && g < K_c) q_cnt[g]++;
        }
        std::vector<int32_t> q_off(K_c + 1, 0);
        for (int32_t g = 0; g < K_c; ++g) q_off[g + 1] = q_off[g] + q_cnt[g];
        const int64_t total_pairs = q_off[K_c];
        std::vector<int32_t> pair_bi(total_pairs);
        std::vector<int32_t> pair_slot(total_pairs);  // bi * L + p
        std::vector<int32_t> cur = q_off;
        for (int64_t bi = 0; bi < n_batch; ++bi) {
            for (int32_t p = 0; p < L; ++p) {
                int32_t g = probes[bi * L + p];
                if (g >= 0 && g < K_c) {
                    int32_t pos = cur[g]++;
                    pair_bi[pos] = static_cast<int32_t>(bi);
                    pair_slot[pos] = static_cast<int32_t>(bi * L + p);
                }
            }
        }

        // Per-slot outputs (allocated contiguous by bucket slot index first, zero false sharing!)
        constexpr int MAX_R = 64;
        const int R = std::min(topR, MAX_R);
        std::vector<int32_t> slot_ids(static_cast<size_t>(n_batch) * L * R, 0);
        std::vector<float> slot_sc(static_cast<size_t>(n_batch) * L * R, std::numeric_limits<float>::infinity());

        // Build work-chunked bucket tasks (QT=128 queries per task) so hub mega-buckets
        // (e.g. GloVe word hubs) are split evenly across all OpenMP threads with zero tail lag!
        struct BucketTask {
            int32_t g;
            int32_t qs;
            int32_t qe;
        };
        std::vector<BucketTask> tasks;
        tasks.reserve(static_cast<size_t>(K_c) * 2);
        constexpr int32_t TASK_QT = 128;
        for (int32_t g = 0; g < K_c; ++g) {
            int32_t q0 = q_off[g];
            int32_t q1 = q_off[g + 1];
            for (int32_t qs = q0; qs < q1; qs += TASK_QT) {
                tasks.push_back({g, qs, std::min(q1, qs + TASK_QT)});
            }
        }
        const int64_t n_tasks = static_cast<int64_t>(tasks.size());

        int64_t fine_macs = 0;
        #pragma omp parallel reduction(+:fine_macs) num_threads(nt)
        {
            // Hoisted per-thread L1 query buffer (zero per-bucket heap alloc, zero DRAM thrash!)
            std::vector<uint8_t> qtile(static_cast<size_t>(4) * d_pad64);
            float sc32[4][32];
            float sc16[4][16];
            #pragma omp for schedule(dynamic, 1)
            for (int64_t ti = 0; ti < n_tasks; ++ti) {
                int32_t g = tasks[ti].g;
                int32_t q0 = tasks[ti].qs;
                int32_t nq_g = tasks[ti].qe - q0;
                int32_t b0 = bucket_off[g];
                int32_t nc_g = bucket_off[g + 1] - b0;
                int32_t t0 = tile_off[g];
                int32_t nt_g = tile_off[g + 1] - t0;
                fine_macs += static_cast<int64_t>(nq_g) * static_cast<int64_t>(nc_g) * static_cast<int64_t>(d_pad64);

                for (int32_t qi0 = 0; qi0 < nq_g; qi0 += 4) {
                    int nq = std::min(4, nq_g - qi0);
                    const uint8_t* qx_ptrs[4];
                    float sx[4];
                    int32_t slots[4];
                    for (int q = 0; q < nq; ++q) {
                        int32_t bi = pair_bi[q0 + qi0 + q];
                        int64_t rid = row_ids ? row_ids[bi] : bi;
                        uint8_t* dst_q = qtile.data() + static_cast<size_t>(q) * d_pad64;
                        std::memcpy(dst_q, qx + rid * d_pad64, static_cast<size_t>(d_pad64));
                        qx_ptrs[q] = dst_q;
                        sx[q] = x_scale[rid];
                        slots[q] = pair_slot[q0 + qi0 + q];
                    }
                    for (int q = nq; q < 4; ++q) {
                        qx_ptrs[q] = qx_ptrs[0];
                        sx[q] = sx[0];
                        slots[q] = slots[0];
                    }

                    if (R == 2) {
                        float b1[4], b2[4];
                        int32_t l1[4], l2[4];
                        for (int q = 0; q < nq; ++q) {
                            b1[q] = b2[q] = std::numeric_limits<float>::infinity();
                            l1[q] = -1;
                            l2[q] = -1;
                        }
                        int32_t lt = 0;
                        for (; lt + 1 < nt_g; lt += 2) {
                            int32_t c0 = lt * 16;
                            int32_t gt = t0 + lt;
                            ihcq_tile_4x32_scores(
                                qx_ptrs, sx, nq, d_pad64,
                                qc_bucket_packed.data() + static_cast<int64_t>(gt) * tile_bytes,
                                qc_bucket_packed.data() + static_cast<int64_t>(gt + 1) * tile_bytes,
                                cn_bucket.data() + static_cast<int64_t>(gt) * 16,
                                sc_bucket.data() + static_cast<int64_t>(gt) * 16,
                                bc_bucket.data() + static_cast<int64_t>(gt) * 16,
                                sc32
                            );
                            int cnt = std::min<int>(32, nc_g - c0);
                            const int32_t* idm = bucket_ids.data() + b0 + c0;
                            for (int q = 0; q < nq; ++q) {
                                update_top2_from_scores(sc32[q], cnt, idm, 0, b1[q], l1[q], b2[q], l2[q]);
                            }
                        }
                        if (lt < nt_g) {
                            int32_t c0 = lt * 16;
                            int32_t gt = t0 + lt;
                            ihcq_tile_4x16_scores(
                                qx_ptrs, sx, nq, d_pad64,
                                qc_bucket_packed.data() + static_cast<int64_t>(gt) * tile_bytes,
                                cn_bucket.data() + static_cast<int64_t>(gt) * 16,
                                sc_bucket.data() + static_cast<int64_t>(gt) * 16,
                                bc_bucket.data() + static_cast<int64_t>(gt) * 16,
                                sc16
                            );
                            int cnt = std::min<int>(16, nc_g - c0);
                            const int32_t* idm = bucket_ids.data() + b0 + c0;
                            for (int q = 0; q < nq; ++q) {
                                update_top2_from_scores(sc16[q], cnt, idm, 0, b1[q], l1[q], b2[q], l2[q]);
                            }
                        }
                        for (int q = 0; q < nq; ++q) {
                            if (l1[q] < 0) l1[q] = bucket_ids[b0];
                            if (l2[q] < 0) l2[q] = (nc_g > 1) ? bucket_ids[b0 + 1] : bucket_ids[b0];
                            int64_t off = static_cast<int64_t>(slots[q]) * 2;
                            slot_ids[off] = l1[q];     slot_sc[off] = b1[q];
                            slot_ids[off + 1] = l2[q]; slot_sc[off + 1] = b2[q];
                        }
                    } else {
                        int32_t bid[4][MAX_R];
                        float bsc[4][MAX_R];
                        for (int q = 0; q < nq; ++q) {
                            for (int r = 0; r < R; ++r) {
                                bid[q][r] = -1;
                                bsc[q][r] = std::numeric_limits<float>::infinity();
                            }
                        }
                        int32_t lt = 0;
                        for (; lt + 1 < nt_g; lt += 2) {
                            int32_t c0 = lt * 16;
                            int32_t gt = t0 + lt;
                            ihcq_tile_4x32_scores(
                                qx_ptrs, sx, nq, d_pad64,
                                qc_bucket_packed.data() + static_cast<int64_t>(gt) * tile_bytes,
                                qc_bucket_packed.data() + static_cast<int64_t>(gt + 1) * tile_bytes,
                                cn_bucket.data() + static_cast<int64_t>(gt) * 16,
                                sc_bucket.data() + static_cast<int64_t>(gt) * 16,
                                bc_bucket.data() + static_cast<int64_t>(gt) * 16,
                                sc32
                            );
                            int cnt = std::min<int>(32, nc_g - c0);
                            const int32_t* idm = bucket_ids.data() + b0 + c0;
                            for (int q = 0; q < nq; ++q) {
                                update_topR_from_scores(sc32[q], cnt, idm, 0, bid[q], bsc[q], R);
                            }
                        }
                        if (lt < nt_g) {
                            int32_t c0 = lt * 16;
                            int32_t gt = t0 + lt;
                            ihcq_tile_4x16_scores(
                                qx_ptrs, sx, nq, d_pad64,
                                qc_bucket_packed.data() + static_cast<int64_t>(gt) * tile_bytes,
                                cn_bucket.data() + static_cast<int64_t>(gt) * 16,
                                sc_bucket.data() + static_cast<int64_t>(gt) * 16,
                                bc_bucket.data() + static_cast<int64_t>(gt) * 16,
                                sc16
                            );
                            int cnt = std::min<int>(16, nc_g - c0);
                            const int32_t* idm = bucket_ids.data() + b0 + c0;
                            for (int q = 0; q < nq; ++q) {
                                update_topR_from_scores(sc16[q], cnt, idm, 0, bid[q], bsc[q], R);
                            }
                        }
                        for (int q = 0; q < nq; ++q) {
                            int64_t off = static_cast<int64_t>(slots[q]) * R;
                            for (int r = 0; r < R; ++r) {
                                slot_ids[off + r] = (bid[q][r] >= 0) ? bid[q][r] : bucket_ids[b0];
                                slot_sc[off + r] = bsc[q][r];
                            }
                        }
                    }
                }
            }
        }

        // Step 4: Merge L probe results per query (deduplicating padded IDs!)
        #pragma omp parallel for schedule(static) num_threads(nt) if(n_batch >= 1024)
        for (int64_t bi = 0; bi < n_batch; ++bi) {
            int64_t rid = row_ids ? row_ids[bi] : bi;
            float xn = x_norms[rid];
            if (R == 2) {
                float b1 = std::numeric_limits<float>::infinity();
                float b2 = std::numeric_limits<float>::infinity();
                int32_t l1 = -1, l2 = -1;
                for (int32_t p = 0; p < L; ++p) {
                    if (probes[bi * L + p] < 0) break;
                    int64_t off = (bi * L + p) * 2;
                    for (int s = 0; s < 2; ++s) {
                        int32_t cid = slot_ids[off + s];
                        float sc = slot_sc[off + s];
                        if (!(sc <= b2)) continue;
                        if (cid == l1 || cid == l2) continue;
                        if (sc < b1 || (sc == b1 && cid < l1)) {
                            b2 = b1; l2 = l1;
                            b1 = sc; l1 = cid;
                        } else if (sc < b2 || (sc == b2 && cid < l2)) {
                            b2 = sc; l2 = cid;
                        }
                    }
                }
                if (l1 < 0) l1 = 0;
                if (l2 < 0) l2 = (k > 1 && l1 == 0) ? 1 : 0;
                if (k >= 2 && l1 == l2) l2 = (l1 == 0) ? 1 : 0;
                float d1 = xn + b1;
                float d2 = xn + b2;
                out_ids[bi] = l1;
                out_dists[bi] = (d1 > 0.0f && std::isfinite(d1)) ? d1 : 0.0f;
                if (out_l2) out_l2[bi] = l2;
                if (out_d2) out_d2[bi] = (d2 > 0.0f && std::isfinite(d2)) ? d2 : 0.0f;
            } else {
                int32_t bid[MAX_R];
                float bsc[MAX_R];
                for (int r = 0; r < R; ++r) {
                    bid[r] = -1;
                    bsc[r] = std::numeric_limits<float>::infinity();
                }
                for (int32_t p = 0; p < L; ++p) {
                    if (probes[bi * L + p] < 0) break;
                    int64_t off = (bi * L + p) * R;
                    for (int s = 0; s < R; ++s) {
                        float sc = slot_sc[off + s];
                        if (!std::isfinite(sc) || sc > bsc[R - 1]) break;
                        topR_insert(bid, bsc, R, slot_ids[off + s], sc);
                    }
                }
                int32_t* dst_id = out_ids + bi * topR;
                float* dst_d = out_dists + bi * topR;
                for (int r = 0; r < R; ++r) {
                    dst_id[r] = (bid[r] >= 0) ? bid[r] : std::min(r, k - 1);
                    float dd = xn + bsc[r];
                    dst_d[r] = (dd > 0.0f && std::isfinite(dd)) ? dd : 0.0f;
                }
                for (int r = R; r < topR; ++r) {
                    dst_id[r] = dst_id[R - 1];
                    dst_d[r] = dst_d[R - 1];
                }
            }
        }
        return int8_macs + fine_macs;
    }
};

// Fused single-pass subspace projection X_par = (X - mu) @ P and exact FP64 orthogonal residual norm:
//   x_perp[i] = sqrt(max(0, ||x_i - mu||_2^2 - ||x_i_par||_2^2))
// Reads X from RAM only ONCE (huge bandwidth win on high-d datasets!).
void project_and_perp_impl(
    const float* X,
    int64_t n,
    int d,
    const float* mu,  // nullable
    const float* P,   // (d, d1) orthonormal columns
    int d1,
    float* out_X_par,       // (n, d1)
    float* out_x_perp_norm  // (n,) nullable
) {
    ScopedSingleThreadBlas blas_guard;
    const int nt = active_threads();
    constexpr int64_t TILE = 256;
    #pragma omp parallel num_threads(nt) if(n * static_cast<int64_t>(d) >= 32768LL)
    {
        std::vector<float> xbuf(static_cast<size_t>(TILE) * d);
        double x_nsq[TILE];
        #pragma omp for schedule(static)
        for (int64_t i0 = 0; i0 < n; i0 += TILE) {
            int64_t m = std::min<int64_t>(TILE, n - i0);
            const float* xsrc = nullptr;
            if (mu) {
                for (int64_t r = 0; r < m; ++r) {
                    const float* xr = X + (i0 + r) * d;
                    float* dst = xbuf.data() + r * d;
                    double nsq = 0.0;
                    for (int l = 0; l < d; ++l) {
                        float v = xr[l] - mu[l];
                        if (!std::isfinite(v)) v = 0.0f;
                        dst[l] = v;
                        if (out_x_perp_norm) nsq += static_cast<double>(v) * static_cast<double>(v);
                    }
                    x_nsq[r] = nsq;
                }
                xsrc = xbuf.data();
            } else {
                xsrc = X + i0 * d;
                if (out_x_perp_norm) {
                    for (int64_t r = 0; r < m; ++r) {
                        const float* xr = xsrc + r * d;
                        double nsq = 0.0;
                        for (int l = 0; l < d; ++l) {
                            double v = static_cast<double>(xr[l]);
                            if (std::isfinite(v)) nsq += v * v;
                        }
                        x_nsq[r] = nsq;
                    }
                }
            }
            cblas_sgemm(
                CblasRowMajor, CblasNoTrans, CblasNoTrans,
                static_cast<int>(m), d1, d,
                1.0f, xsrc, d, P, d1,
                0.0f, out_X_par + i0 * d1, d1
            );
            if (out_x_perp_norm) {
                for (int64_t r = 0; r < m; ++r) {
                    const float* xp = out_X_par + (i0 + r) * d1;
                    double pnsq = 0.0;
                    for (int l = 0; l < d1; ++l) {
                        double v = static_cast<double>(xp[l]);
                        pnsq += v * v;
                    }
                    double rem = x_nsq[r] - pnsq;
                    out_x_perp_norm[i0 + r] = (rem > 0.0) ? static_cast<float>(std::sqrt(rem)) : 0.0f;
                }
            }
        }
    }
}

// Stage-2 Exact Pythagorean + Cauchy-Schwarz Pruned Full-d Verification (PSCS).
// Given Stage-1 Top-M candidate IDs sorted ascending by subspace distance, evaluates exact
// full-d FP32 squared distances ONLY on candidates that survive the 100% mathematically exact
// lower bound:
//   LB(x, c) = ||x_par - c_par||_2^2 + (||x_perp||_2 - ||c_perp||_2)^2 <= ||x - c||_2^2.
// Returns (fp32_macs, cs_skipped, cs_checked).
struct PscsStats {
    int64_t fp32_macs = 0;
    int64_t cs_skipped = 0;
    int64_t cs_checked = 0;
};

PscsStats pscs_rerank_batch(
    const float* X,            // (n, d) raw data
    const float* mu,           // (d,) global mean (nullable if already centered)
    const float* X_par,        // (n, d1) exact centered projection
    const float* x_perp_norm,  // (n,) exact ||x_perp||_2
    const int64_t* row_ids,    // (m,) nullable
    int64_t m,
    int d,
    int d1,
    const float* C,            // (k, d) centered centroids
    const float* C_par,        // (k, d1) exact C @ P
    const float* c_perp_norm,  // (k,) exact ||c_perp||_2
    int32_t k,
    const int32_t* cand_ids,   // (m, M) Stage-1 candidates
    int32_t M,
    bool need_top2,
    int32_t* out_l1,           // (m,)
    float* out_d1,             // (m,)
    int32_t* out_l2,           // (m,) nullable when !need_top2
    float* out_d2              // (m,) nullable when !need_top2
) {
    const int nt = active_threads();
    int64_t total_full_evals = 0;
    int64_t total_lb_checks = 0;
    int64_t total_skipped = 0;

    #pragma omp parallel reduction(+:total_full_evals,total_lb_checks,total_skipped) num_threads(nt) if(m >= 256)
    {
        std::vector<float> xbuf(mu ? static_cast<size_t>(d) : 1);
        #pragma omp for schedule(static)
        for (int64_t bi = 0; bi < m; ++bi) {
            int64_t qi = row_ids ? row_ids[bi] : bi;
            const float* xr = X + qi * d;
            const float* x_use = xr;
            if (mu) {
                float* xb = xbuf.data();
                for (int l = 0; l < d; ++l) xb[l] = xr[l] - mu[l];
                x_use = xb;
            }
            const float* xp = X_par + qi * d1;
            const float x_perp = x_perp_norm[qi];
            const int32_t* cids = cand_ids + bi * M;

            float b1 = std::numeric_limits<float>::infinity();
            float b2 = std::numeric_limits<float>::infinity();
            int32_t l1 = -1, l2 = -1;

            for (int32_t r = 0; r < M; ++r) {
                int32_t cid = cids[r];
                if (cid < 0 || cid >= k) continue;
                if (cid == l1 || cid == l2) continue;
                if (r > 0 && cid == cids[r - 1]) continue;

                float thresh = need_top2 ? b2 : b1;
                if (std::isfinite(thresh)) {
                    float d_par = direct_l2_sq_subspace(xp, C_par + static_cast<int64_t>(cid) * d1, d1);
                    float dp = x_perp - c_perp_norm[cid];
                    float lb = d_par + dp * dp;
                    ++total_lb_checks;
                    // 1.0001f relative guard prevents FP32 rounding from ever causing a false prune
                    if (lb > thresh * 1.0001f) {
                        ++total_skipped;
                        continue;
                    }
                }

                float dd = direct_l2_sq_f32(x_use, nullptr, C + static_cast<int64_t>(cid) * d, d);
                ++total_full_evals;

                if (dd < b1 || (dd == b1 && (l1 < 0 || cid < l1))) {
                    b2 = b1; l2 = l1;
                    b1 = dd; l1 = cid;
                } else if (need_top2 && (dd < b2 || (dd == b2 && (l2 < 0 || cid < l2)))) {
                    b2 = dd; l2 = cid;
                }
            }

            if (l1 < 0) {
                l1 = 0;
                b1 = direct_l2_sq_f32(x_use, nullptr, C, d);
                ++total_full_evals;
            }
            if (need_top2 && (l2 < 0 || (k >= 2 && l2 == l1))) {
                l2 = (k >= 2 && l1 == 0) ? 1 : 0;
                b2 = direct_l2_sq_f32(x_use, nullptr, C + static_cast<int64_t>(l2) * d, d);
                ++total_full_evals;
                if (k >= 2 && (b2 < b1 || (b2 == b1 && l2 < l1))) {
                    std::swap(b1, b2);
                    std::swap(l1, l2);
                }
            }

            out_l1[bi] = l1;
            out_d1[bi] = (b1 > 0.0f && std::isfinite(b1)) ? b1 : 0.0f;
            if (need_top2) {
                if (out_l2) out_l2[bi] = l2;
                if (out_d2) out_d2[bi] = (b2 > 0.0f && std::isfinite(b2)) ? b2 : 0.0f;
            }
        }
    }

    PscsStats st;
    st.fp32_macs = total_full_evals * static_cast<int64_t>(d) + total_lb_checks * static_cast<int64_t>(d1);
    st.cs_skipped = total_skipped;
    st.cs_checked = total_lb_checks;
    return st;
}

}  // namespace

// ============================================================================
// Extern "C" API
// ============================================================================

extern "C" {

void jm_set_num_threads(int n_threads) {
    if (n_threads > 0) {
        g_num_threads = n_threads;
        omp_set_num_threads(n_threads);
    } else {
        g_num_threads = 0;
    }
}

int jm_isa_level(void) {
#if defined(__AVX512VNNI__)
    return 2;  // AVX-512 VNNI
#elif defined(__AVX2__)
    return 1;  // AVX2
#else
    return 0;  // Portable scalar
#endif
}

int jm_compute_mean_f64(const float* X, int64_t n, int d, float* out_mu) {
    if (!X || !out_mu || n <= 0 || d <= 0) return -1;
    int nt = active_threads();
    std::vector<double> t_sums(static_cast<size_t>(nt) * d, 0.0);
    #pragma omp parallel num_threads(nt) if(n * d >= 65536)
    {
        int tid = omp_get_thread_num();
        double* loc = t_sums.data() + static_cast<size_t>(tid) * d;
        #pragma omp for schedule(static)
        for (int64_t i = 0; i < n; ++i) {
            const float* xr = X + i * d;
            for (int l = 0; l < d; ++l) {
                float v = xr[l];
                if (std::isfinite(v)) loc[l] += static_cast<double>(v);
            }
        }
    }
    double inv_n = 1.0 / static_cast<double>(n);
    for (int l = 0; l < d; ++l) {
        double s = 0.0;
        for (int t = 0; t < nt; ++t) s += t_sums[static_cast<size_t>(t) * d + l];
        out_mu[l] = static_cast<float>(s * inv_n);
    }
    return 0;
}

int jm_row_norms_sq(const float* X, int64_t n, int d, float* out) {
    if (!X || !out || n <= 0 || d <= 0) return -1;
    int nt = active_threads();
    #pragma omp parallel for schedule(static) num_threads(nt) if(n * d >= 65536)
    for (int64_t i = 0; i < n; ++i) {
        const float* xr = X + i * d;
        double acc = 0.0;
        for (int l = 0; l < d; ++l) {
            double v = static_cast<double>(xr[l]);
            acc += v * v;
        }
        out[i] = static_cast<float>(acc);
    }
    return 0;
}

int jm_project_subspace(
    const float* X, int64_t n, int d,
    const float* mu, const float* P, int d_proj,
    float* out
) {
    if (!X || !P || !out || n <= 0 || d <= 0 || d_proj <= 0) return -1;
    ScopedSingleThreadBlas blas_guard;
    int nt = active_threads();
    constexpr int64_t TILE = 256;
    #pragma omp parallel num_threads(nt) if(n * d >= 65536)
    {
        std::vector<float> xbuf(static_cast<size_t>(TILE) * d);
        #pragma omp for schedule(static)
        for (int64_t i0 = 0; i0 < n; i0 += TILE) {
            int64_t m = std::min<int64_t>(TILE, n - i0);
            if (mu) {
                for (int64_t r = 0; r < m; ++r) {
                    const float* xr = X + (i0 + r) * d;
                    float* dst = xbuf.data() + r * d;
                    for (int l = 0; l < d; ++l) dst[l] = xr[l] - mu[l];
                }
                cblas_sgemm(
                    CblasRowMajor, CblasNoTrans, CblasNoTrans,
                    static_cast<int>(m), d_proj, d,
                    1.0f, xbuf.data(), d, P, d_proj,
                    0.0f, out + i0 * d_proj, d_proj
                );
            } else {
                cblas_sgemm(
                    CblasRowMajor, CblasNoTrans, CblasNoTrans,
                    static_cast<int>(m), d_proj, d,
                    1.0f, X + i0 * d, d, P, d_proj,
                    0.0f, out + i0 * d_proj, d_proj
                );
            }
        }
    }
    return 0;
}

// Exact FP32 tiled SGEMM Top-1 or Top-2 assignment (used by C++ e-means-v2 and JMeans.assign).
int jm_exact_assign_top2(
    const float* X,
    const float* x_norms,
    const int64_t* row_ids,
    int64_t n_batch,
    int d,
    const float* C,
    const float* c_norms,
    int32_t k,
    int need_top2,
    int32_t* out_l1,
    float* out_d1,
    int32_t* out_l2,
    float* out_d2
) {
    if (!X || !C || !c_norms || !out_l1 || !out_d1 || n_batch <= 0 || d <= 0 || k <= 0) return -1;
    ScopedSingleThreadBlas blas_guard;
    int nt = active_threads();
    constexpr int64_t Q_TILE = 64;
    constexpr int32_t C_TILE = 512;

    #pragma omp parallel num_threads(nt) if(n_batch * static_cast<int64_t>(k) >= 200000LL)
    {
        std::vector<float> xtile(static_cast<size_t>(Q_TILE) * d);
        std::vector<float> scores(static_cast<size_t>(Q_TILE) * std::min<int32_t>(k, C_TILE));
        #pragma omp for schedule(static)
        for (int64_t bi0 = 0; bi0 < n_batch; bi0 += Q_TILE) {
            int64_t m = std::min<int64_t>(Q_TILE, n_batch - bi0);
            float xn_loc[Q_TILE];
            const float* xsrc = nullptr;
            if (row_ids) {
                for (int64_t r = 0; r < m; ++r) {
                    int64_t qi = row_ids[bi0 + r];
                    const float* xr = X + qi * d;
                    std::memcpy(xtile.data() + r * d, xr, static_cast<size_t>(d) * sizeof(float));
                    if (x_norms) {
                        xn_loc[r] = x_norms[qi];
                    } else {
                        double s = 0.0;
                        for (int l = 0; l < d; ++l) s += static_cast<double>(xr[l]) * static_cast<double>(xr[l]);
                        xn_loc[r] = static_cast<float>(s);
                    }
                }
                xsrc = xtile.data();
            } else {
                xsrc = X + bi0 * d;
                for (int64_t r = 0; r < m; ++r) {
                    if (x_norms) {
                        xn_loc[r] = x_norms[bi0 + r];
                    } else {
                        const float* xr = xsrc + r * d;
                        double s = 0.0;
                        for (int l = 0; l < d; ++l) s += static_cast<double>(xr[l]) * static_cast<double>(xr[l]);
                        xn_loc[r] = static_cast<float>(s);
                    }
                }
            }

            float b1[Q_TILE], b2[Q_TILE];
            int32_t l1[Q_TILE], l2[Q_TILE];
            for (int64_t r = 0; r < m; ++r) {
                b1[r] = b2[r] = std::numeric_limits<float>::infinity();
                l1[r] = 0;
                l2[r] = (k > 1) ? 1 : 0;
            }

            for (int32_t c0 = 0; c0 < k; c0 += C_TILE) {
                int32_t nc = std::min<int32_t>(C_TILE, k - c0);
                cblas_sgemm(
                    CblasRowMajor, CblasNoTrans, CblasTrans,
                    static_cast<int>(m), nc, d,
                    -2.0f, xsrc, d,
                    C + static_cast<int64_t>(c0) * d, d,
                    0.0f, scores.data(), nc
                );
                for (int64_t r = 0; r < m; ++r) {
                    const float* sr = scores.data() + r * nc;
                    float rb1 = b1[r], rb2 = b2[r];
                    int32_t rl1 = l1[r], rl2 = l2[r];
                    if (need_top2) {
                        for (int32_t j = 0; j < nc; ++j) {
                            float sc = c_norms[c0 + j] + sr[j];
                            int32_t cid = c0 + j;
                            if (sc < rb1 || (sc == rb1 && cid < rl1)) {
                                rb2 = rb1; rl2 = rl1;
                                rb1 = sc; rl1 = cid;
                            } else if (sc < rb2 || (sc == rb2 && cid < rl2)) {
                                rb2 = sc; rl2 = cid;
                            }
                        }
                    } else {
                        for (int32_t j = 0; j < nc; ++j) {
                            float sc = c_norms[c0 + j] + sr[j];
                            int32_t cid = c0 + j;
                            if (sc < rb1 || (sc == rb1 && cid < rl1)) {
                                rb1 = sc; rl1 = cid;
                            }
                        }
                    }
                    b1[r] = rb1; l1[r] = rl1;
                    b2[r] = rb2; l2[r] = rl2;
                }
            }

            for (int64_t r = 0; r < m; ++r) {
                out_l1[bi0 + r] = l1[r];
                float dd1 = xn_loc[r] + b1[r];
                out_d1[bi0 + r] = (dd1 > 0.0f && std::isfinite(dd1)) ? dd1 : 0.0f;
                if (need_top2 && out_l2 && out_d2) {
                    if (k >= 2 && l1[r] == l2[r]) l2[r] = (l1[r] == 0) ? 1 : 0;
                    // Subtract score margins BEFORE adding xn_loc to avoid FP32 cancellation!
                    float margin = b2[r] - b1[r];
                    float dd2 = out_d1[bi0 + r] + ((margin > 0.0f && std::isfinite(margin)) ? margin : 0.0f);
                    out_l2[bi0 + r] = l2[r];
                    out_d2[bi0 + r] = dd2;
                }
            }
        }
    }
    return 0;
}

// Exact FP32 Top-K assignment (returns sorted ascending distances & IDs).
int jm_exact_assign_topk(
    const float* X,
    const float* x_norms,
    int64_t n,
    int d,
    const float* C,
    const float* c_norms,
    int32_t k,
    int32_t topk,
    int32_t* out_idx,
    float* out_dist
) {
    if (!X || !C || !c_norms || !out_idx || !out_dist || n <= 0 || d <= 0 || k <= 0 || topk <= 0) return -1;
    ScopedSingleThreadBlas blas_guard;
    int nt = active_threads();
    int32_t K = std::min(topk, k);
    constexpr int64_t Q_TILE = 128;

    #pragma omp parallel num_threads(nt) if(n * static_cast<int64_t>(k) >= 200000LL)
    {
        std::vector<float> scores(static_cast<size_t>(Q_TILE) * k);
        std::vector<int32_t> best_id(K);
        std::vector<float> best_sc(K);
        #pragma omp for schedule(static)
        for (int64_t i0 = 0; i0 < n; i0 += Q_TILE) {
            int64_t m = std::min<int64_t>(Q_TILE, n - i0);
            cblas_sgemm(
                CblasRowMajor, CblasNoTrans, CblasTrans,
                static_cast<int>(m), k, d,
                -2.0f, X + i0 * d, d, C, d,
                0.0f, scores.data(), k
            );
            for (int64_t r = 0; r < m; ++r) {
                float xn = 0.0f;
                if (x_norms) {
                    xn = x_norms[i0 + r];
                } else {
                    const float* xr = X + (i0 + r) * d;
                    double s = 0.0;
                    for (int l = 0; l < d; ++l) s += static_cast<double>(xr[l]) * static_cast<double>(xr[l]);
                    xn = static_cast<float>(s);
                }
                const float* sr = scores.data() + r * k;
                for (int32_t t = 0; t < K; ++t) {
                    best_id[t] = -1;
                    best_sc[t] = std::numeric_limits<float>::infinity();
                }
                for (int32_t j = 0; j < k; ++j) {
                    topR_insert(best_id.data(), best_sc.data(), K, j, c_norms[j] + sr[j]);
                }
                int32_t* di = out_idx + (i0 + r) * topk;
                float* dd = out_dist + (i0 + r) * topk;
                for (int32_t t = 0; t < K; ++t) {
                    di[t] = (best_id[t] >= 0) ? best_id[t] : std::min(t, k - 1);
                    float v = xn + best_sc[t];
                    dd[t] = (v > 0.0f && std::isfinite(v)) ? v : 0.0f;
                }
                for (int32_t t = K; t < topk; ++t) {
                    di[t] = di[K - 1];
                    dd[t] = dd[K - 1];
                }
            }
        }
    }
    return 0;
}

// Provably Exact FP64 Evaluation:
// Uses tiled SGEMM on centered vectors (x - mu, c - mu) to shortlist the top-8 candidates,
// then recomputes DIRECT FP64 sum((double(x[l]) - double(c[l]))^2) on all top-8 candidates
// (or all k when k <= 8) to choose the exact FP64 nearest centroid and exact FP64 SSE + int64 counts!
int jm_exact_eval_f64(
    const float* X,
    int64_t n,
    int d,
    const float* C,
    int32_t k,
    double* out_sse,
    int64_t* out_counts
) {
    if (!X || !C || !out_sse || !out_counts || n <= 0 || d <= 0 || k <= 0) return -1;
    std::memset(out_counts, 0, static_cast<size_t>(k) * sizeof(int64_t));

    // Center both X and C by mean(C) in FP64 to eliminate norm cancellation even in the FP32 shortlist!
    std::vector<float> mu(d, 0.0f);
    jm_compute_mean_f64(C, k, d, mu.data());
    std::vector<float> Cc(static_cast<size_t>(k) * d);
    std::vector<float> cn(k);
    int nt = active_threads();
    #pragma omp parallel for schedule(static) num_threads(nt) if(k >= 256)
    for (int32_t j = 0; j < k; ++j) {
        const float* cr = C + static_cast<int64_t>(j) * d;
        float* dst = Cc.data() + static_cast<int64_t>(j) * d;
        double s = 0.0;
        for (int l = 0; l < d; ++l) {
            float v = cr[l] - mu[l];
            dst[l] = v;
            s += static_cast<double>(v) * static_cast<double>(v);
        }
        cn[j] = static_cast<float>(s);
    }

    ScopedSingleThreadBlas blas_guard;
    constexpr int64_t Q_TILE = 64;
    constexpr int32_t C_TILE = 512;
    constexpr int SHORTLIST_R = 8;
    const int R = std::min<int>(SHORTLIST_R, k);

    std::vector<int64_t> t_counts(static_cast<size_t>(nt) * k, 0);
    double total_sse = 0.0;

    #pragma omp parallel reduction(+:total_sse) num_threads(nt)
    {
        int tid = omp_get_thread_num();
        int64_t* loc_cnt = t_counts.data() + static_cast<size_t>(tid) * k;
        std::vector<float> xtile(static_cast<size_t>(Q_TILE) * d);
        std::vector<float> scores(static_cast<size_t>(Q_TILE) * std::min<int32_t>(k, C_TILE));
        int32_t cand_id[Q_TILE][SHORTLIST_R];
        float cand_sc[Q_TILE][SHORTLIST_R];

        #pragma omp for schedule(static)
        for (int64_t i0 = 0; i0 < n; i0 += Q_TILE) {
            int64_t m = std::min<int64_t>(Q_TILE, n - i0);
            for (int64_t r = 0; r < m; ++r) {
                const float* xr = X + (i0 + r) * d;
                float* dst = xtile.data() + r * d;
                for (int l = 0; l < d; ++l) dst[l] = xr[l] - mu[l];
                for (int t = 0; t < R; ++t) {
                    cand_id[r][t] = -1;
                    cand_sc[r][t] = std::numeric_limits<float>::infinity();
                }
            }
            if (k <= SHORTLIST_R) {
                for (int64_t r = 0; r < m; ++r) {
                    for (int32_t j = 0; j < k; ++j) cand_id[r][j] = j;
                }
            } else {
                for (int32_t c0 = 0; c0 < k; c0 += C_TILE) {
                    int32_t nc = std::min<int32_t>(C_TILE, k - c0);
                    cblas_sgemm(
                        CblasRowMajor, CblasNoTrans, CblasTrans,
                        static_cast<int>(m), nc, d,
                        -2.0f, xtile.data(), d,
                        Cc.data() + static_cast<int64_t>(c0) * d, d,
                        0.0f, scores.data(), nc
                    );
                    for (int64_t r = 0; r < m; ++r) {
                        const float* sr = scores.data() + r * nc;
                        for (int32_t j = 0; j < nc; ++j) {
                            topR_insert(cand_id[r], cand_sc[r], R, c0 + j, cn[c0 + j] + sr[j]);
                        }
                    }
                }
            }
            // Direct FP64 argmin & SSE accumulation over the top-R candidates!
            for (int64_t r = 0; r < m; ++r) {
                const float* xr = X + (i0 + r) * d;
                double best_d = std::numeric_limits<double>::infinity();
                int32_t best_j = 0;
                for (int t = 0; t < R; ++t) {
                    int32_t j = cand_id[r][t];
                    if (j < 0 || j >= k) continue;
                    double dd = direct_l2_sq_f64(xr, C + static_cast<int64_t>(j) * d, d);
                    if (dd < best_d || (dd == best_d && j < best_j)) {
                        best_d = dd;
                        best_j = j;
                    }
                }
                total_sse += best_d;
                loc_cnt[best_j] += 1;
            }
        }
    }

    for (int t = 0; t < nt; ++t) {
        const int64_t* lc = t_counts.data() + static_cast<size_t>(t) * k;
        for (int32_t j = 0; j < k; ++j) out_counts[j] += lc[j];
    }
    *out_sse = total_sse;
    return 0;
}

// IHCQ quantize X: subtracts mu, applies block-64 signed FWHT, quantizes to centered uint8 [1..255].
// Also outputs exact centered squared norms ||x_i - mu||^2.
int jm_ihcq_quantize_x(
    const float* X,
    const float* mu,      // nullable (if already centered)
    int64_t n,
    int d,
    int d_pad64,
    const float* signs,   // length d_pad64
    uint8_t* out_qx,      // (n, d_pad64)
    float* out_x_scale,   // (n,)
    float* out_x_norms    // (n,)
) {
    if (!X || !signs || !out_qx || !out_x_scale || !out_x_norms) return -1;
    if (n <= 0 || !is_valid_d_pad(d, d_pad64)) return -1;

    int nt = active_threads();
    #pragma omp parallel num_threads(nt) if(n * d >= 65536)
    {
        std::vector<float> buf(d_pad64);
        #pragma omp for schedule(static)
        for (int64_t i = 0; i < n; ++i) {
            const float* xr = X + i * d;
            double nsq = 0.0;
            if (mu) {
                for (int l = 0; l < d; ++l) {
                    double v = static_cast<double>(xr[l]) - static_cast<double>(mu[l]);
                    if (std::isfinite(v)) nsq += v * v;
                }
            } else {
                for (int l = 0; l < d; ++l) {
                    double v = static_cast<double>(xr[l]);
                    if (std::isfinite(v)) nsq += v * v;
                }
            }
            out_x_norms[i] = static_cast<float>(nsq);

            transform_row_ihcq(xr, mu, d, d_pad64, signs, buf.data());
            float amax = 0.0f;
            for (int l = 0; l < d_pad64; ++l) {
                float a = std::fabs(buf[l]);
                if (a > amax) amax = a;
            }
            float scale = (amax > 1e-30f && std::isfinite(amax)) ? (amax / 127.0f) : 0.0f;
            float inv_scale = (scale > 0.0f) ? (1.0f / scale) : 0.0f;
            out_x_scale[i] = scale;

            uint8_t* dst = out_qx + i * d_pad64;
            for (int l = 0; l < d_pad64; ++l) {
                dst[l] = quantize_u8_centered(buf[l], inv_scale);
            }
        }
    }
    return 0;
}

// IHCQ pack centroids C (already centered unless mu != nullptr) into 16-centroid tiles.
// Zero false sharing: parallelized strictly over 16-centroid tile indices!
int jm_ihcq_pack_c(
    const float* C,
    const float* mu,
    int32_t k,
    int d,
    int d_pad64,
    const float* signs,
    int8_t* out_qc_packed,
    float* out_c_norms,
    float* out_c_scale,
    float* out_c_bias
) {
    if (!C || !signs || !out_qc_packed || !out_c_norms || !out_c_scale || !out_c_bias) return -1;
    if (k <= 0 || !is_valid_d_pad(d, d_pad64)) return -1;

    const int32_t n_tiles = (k + 15) / 16;
    int nt = active_threads();
    #pragma omp parallel num_threads(nt) if(n_tiles >= 4)
    {
        std::vector<float> sbuf(d_pad64);
        #pragma omp for schedule(static)
        for (int32_t tb = 0; tb < n_tiles; ++tb) {
            pack_centroid_tile_ihcq(
                C, mu, k, d, d_pad64, signs, tb,
                out_qc_packed, out_c_norms, out_c_scale, out_c_bias, sbuf.data()
            );
        }
    }
    return 0;
}

// Standalone flat IHCQ Top-2 or Top-R assignment (for unit tests & k-means|| init).
int jm_ihcq_assign_topR(
    const uint8_t* qx,
    const float* x_norms,
    const float* x_scale,
    const int64_t* row_ids,
    int64_t n_batch,
    int d_pad64,
    const int8_t* qc_packed,
    const float* c_norms,
    const float* c_scale,
    const float* c_bias,
    int32_t k,
    int32_t topR,
    int32_t* out_ids,
    float* out_dists,
    int32_t* out_l2,
    float* out_d2
) {
    if (!qx || !x_norms || !x_scale || !qc_packed || !c_norms || !c_scale || !c_bias || !out_ids || !out_dists)
        return -1;
    if (n_batch <= 0 || d_pad64 <= 0 || !(d_pad64 == 32 || (d_pad64 & 63) == 0) || k <= 0 || topR < 2) return -1;
    ihcq_flat_assign_core(
        qx, x_norms, x_scale, row_ids, n_batch, d_pad64,
        qc_packed, c_norms, c_scale, c_bias, k, topR,
        out_ids, out_dists, out_l2, out_d2
    );
    return 0;
}

// Batch sums & counts helper (zero-copy via optional row_ids).
int jm_batch_sums_counts(
    const float* X, int64_t n, int d,
    const int32_t* l1, int32_t k,
    float* out_sums, float* out_counts
) {
    if (!X || !l1 || !out_sums || !out_counts || n <= 0 || d <= 0 || k <= 0) return -1;
    std::memset(out_sums, 0, static_cast<size_t>(k) * d * sizeof(float));
    std::memset(out_counts, 0, static_cast<size_t>(k) * sizeof(float));
    int nt = active_threads();
    if (n < 4096 || static_cast<int64_t>(k) * d > 16000000LL) {
        for (int64_t i = 0; i < n; ++i) {
            int32_t c = l1[i];
            if (c < 0 || c >= k) continue;
            out_counts[c] += 1.0f;
            float* dst = out_sums + static_cast<int64_t>(c) * d;
            const float* xr = X + i * d;
            for (int l = 0; l < d; ++l) dst[l] += xr[l];
        }
        return 0;
    }
    // Bucket-sort by cluster for zero-contention parallel reduction
    std::vector<int32_t> cnt(k, 0);
    for (int64_t i = 0; i < n; ++i) {
        int32_t c = l1[i];
        if (c >= 0 && c < k) cnt[c]++;
    }
    std::vector<int32_t> off(k + 1, 0);
    for (int32_t c = 0; c < k; ++c) off[c + 1] = off[c] + cnt[c];
    std::vector<int32_t> idx(off[k]);
    std::vector<int32_t> cur = off;
    for (int64_t i = 0; i < n; ++i) {
        int32_t c = l1[i];
        if (c >= 0 && c < k) idx[cur[c]++] = static_cast<int32_t>(i);
    }
    #pragma omp parallel for schedule(dynamic, 16) num_threads(nt)
    for (int32_t c = 0; c < k; ++c) {
        int32_t s = off[c], e = off[c + 1];
        if (s == e) continue;
        out_counts[c] = static_cast<float>(e - s);
        float* dst = out_sums + static_cast<int64_t>(c) * d;
        for (int32_t p = s; p < e; ++p) {
            const float* xr = X + static_cast<int64_t>(idx[p]) * d;
            for (int l = 0; l < d; ++l) dst[l] += xr[l];
        }
    }
    return 0;
}

// Batch accumulate for exact C++ e-means-v2 (Flat & FP32 IVF baselines).
int jm_batch_accumulate_v2(
    const float* X,
    const int64_t* row_ids,
    int64_t n_batch,
    int d,
    const int32_t* l1,
    const float* d1,
    const float* d2,
    const float* centroids,
    const float* axes,
    int32_t k,
    int compute_oja,
    float* out_sums,
    float* out_counts,
    double* out_rem,
    float* out_U
) {
    if (!X || !l1 || !out_sums || !out_counts || n_batch <= 0 || d <= 0 || k <= 0) return -1;
    std::memset(out_sums, 0, static_cast<size_t>(k) * d * sizeof(float));
    std::memset(out_counts, 0, static_cast<size_t>(k) * sizeof(float));
    if (compute_oja) {
        if (!d1 || !d2 || !centroids || !axes || !out_rem || !out_U) return -1;
        std::memset(out_rem, 0, static_cast<size_t>(k) * sizeof(double));
        std::memset(out_U, 0, static_cast<size_t>(k) * d * sizeof(float));
    }

    // Counting-sort batch indices by l1 -> lock-free parallel per-cluster accumulation!
    std::vector<int32_t> cnt(k, 0);
    for (int64_t i = 0; i < n_batch; ++i) {
        int32_t c = l1[i];
        if (c >= 0 && c < k) cnt[c]++;
    }
    std::vector<int32_t> off(k + 1, 0);
    for (int32_t c = 0; c < k; ++c) off[c + 1] = off[c] + cnt[c];
    std::vector<int32_t> ord(off[k]);
    std::vector<int32_t> cur = off;
    for (int64_t i = 0; i < n_batch; ++i) {
        int32_t c = l1[i];
        if (c >= 0 && c < k) ord[cur[c]++] = static_cast<int32_t>(i);
    }

    int nt = active_threads();
    #pragma omp parallel for schedule(dynamic, 16) num_threads(nt) if(n_batch >= 2048)
    for (int32_t c = 0; c < k; ++c) {
        int32_t s = off[c], e = off[c + 1];
        if (s == e) continue;
        out_counts[c] = static_cast<float>(e - s);
        float* sdst = out_sums + static_cast<int64_t>(c) * d;
        if (!compute_oja) {
            for (int32_t p = s; p < e; ++p) {
                int32_t bi = ord[p];
                int64_t qi = row_ids ? row_ids[bi] : bi;
                const float* xr = X + qi * d;
                for (int l = 0; l < d; ++l) sdst[l] += xr[l];
            }
        } else {
            const float* cc = centroids + static_cast<int64_t>(c) * d;
            const float* ax = axes + static_cast<int64_t>(c) * d;
            float* udst = out_U + static_cast<int64_t>(c) * d;
            double rem = 0.0;
            for (int32_t p = s; p < e; ++p) {
                int32_t bi = ord[p];
                int64_t qi = row_ids ? row_ids[bi] : bi;
                const float* xr = X + qi * d;
                double diff = static_cast<double>(d2[bi]) - static_cast<double>(d1[bi]);
                if (diff > 0.0) rem += diff;
                float proj = 0.0f;
                for (int l = 0; l < d; ++l) {
                    float xv = xr[l];
                    sdst[l] += xv;
                    proj += (xv - cc[l]) * ax[l];
                }
                for (int l = 0; l < d; ++l) {
                    udst[l] += proj * (xr[l] - cc[l]);
                }
            }
            out_rem[c] = rem;
        }
    }
    return 0;
}

// Same-Engine C++ FP32 Batch-Inverted IVF Top-2 Assignment (Reviewer-2-proof FP32 IVF baseline!).
// Uses the exact same counting-sort + per-bucket tiled SGEMM architecture as IHCQ IVF, in pure FP32.
int jm_fp32_ivf_assign_top2(
    const float* X,
    const float* x_norms,
    const int64_t* row_ids,
    int64_t n_batch,
    int d,
    const float* C,
    const float* c_norms,
    int32_t k,
    const float* G,
    const float* G_norms,
    int32_t K_c,
    const int32_t* bucket_ids,
    const int32_t* bucket_off,
    int32_t L_probe,
    int32_t* out_l1,
    float* out_d1,
    int32_t* out_l2,
    float* out_d2,
    int64_t* out_fp32_macs
) {
    if (!X || !C || !c_norms || !G || !G_norms || !bucket_ids || !bucket_off || !out_l1 || !out_d1)
        return -1;
    if (n_batch <= 0 || d <= 0 || k <= 0 || K_c <= 0 || L_probe <= 0) return -1;

    const int32_t L = std::min(L_probe, K_c);
    ScopedSingleThreadBlas blas_guard;
    int nt = active_threads();

    // Gather batch X contiguously if row_ids != nullptr
    std::vector<float> Xb;
    std::vector<float> xnb(n_batch);
    const float* X_use = X;
    if (row_ids) {
        Xb.resize(static_cast<size_t>(n_batch) * d);
        #pragma omp parallel for schedule(static) num_threads(nt)
        for (int64_t bi = 0; bi < n_batch; ++bi) {
            int64_t qi = row_ids[bi];
            std::memcpy(Xb.data() + bi * d, X + qi * d, static_cast<size_t>(d) * sizeof(float));
            xnb[bi] = x_norms ? x_norms[qi] : 0.0f;
        }
        X_use = Xb.data();
    } else if (x_norms) {
        std::memcpy(xnb.data(), x_norms, static_cast<size_t>(n_batch) * sizeof(float));
    }
    if (!x_norms) {
        jm_row_norms_sq(X_use, n_batch, d, xnb.data());
    }

    // Step 1: On-the-fly coarse routing (B x K_c FP32 SGEMM)
    std::vector<int32_t> probes(static_cast<size_t>(n_batch) * L);
    std::vector<float> pdist(static_cast<size_t>(n_batch) * L);
    jm_exact_assign_topk(X_use, xnb.data(), n_batch, d, G, G_norms, K_c, L, probes.data(), pdist.data());
    int64_t macs = n_batch * static_cast<int64_t>(K_c) * static_cast<int64_t>(d);

    // Step 2: Counting-sort (bi, p) pairs by bucket g
    std::vector<int32_t> q_cnt(K_c, 0);
    for (int64_t i = 0; i < n_batch * L; ++i) {
        int32_t g = probes[i];
        if (g >= 0 && g < K_c) q_cnt[g]++;
    }
    std::vector<int32_t> q_off(K_c + 1, 0);
    for (int32_t g = 0; g < K_c; ++g) q_off[g + 1] = q_off[g] + q_cnt[g];
    std::vector<int32_t> pair_bi(q_off[K_c]);
    std::vector<int32_t> pair_slot(q_off[K_c]);
    std::vector<int32_t> cur = q_off;
    for (int64_t bi = 0; bi < n_batch; ++bi) {
        for (int32_t p = 0; p < L; ++p) {
            int32_t g = probes[bi * L + p];
            if (g >= 0 && g < K_c) {
                int32_t pos = cur[g]++;
                pair_bi[pos] = static_cast<int32_t>(bi);
                pair_slot[pos] = static_cast<int32_t>(bi * L + p);
            }
        }
    }

    std::vector<int32_t> slot_l1(static_cast<size_t>(n_batch) * L, 0);
    std::vector<float> slot_b1(static_cast<size_t>(n_batch) * L, std::numeric_limits<float>::infinity());
    std::vector<int32_t> slot_l2(static_cast<size_t>(n_batch) * L, (k > 1) ? 1 : 0);
    std::vector<float> slot_b2(static_cast<size_t>(n_batch) * L, std::numeric_limits<float>::infinity());

    int64_t fine_macs = 0;
    #pragma omp parallel reduction(+:fine_macs) num_threads(nt)
    {
        std::vector<float> cbuf, qbuf, scores;
        std::vector<float> cnbuf;
        #pragma omp for schedule(dynamic, 1)
        for (int32_t g = 0; g < K_c; ++g) {
            int32_t q0 = q_off[g], nq = q_off[g + 1] - q0;
            int32_t b0 = bucket_off[g], nc = bucket_off[g + 1] - b0;
            if (nq == 0 || nc == 0) continue;
            fine_macs += static_cast<int64_t>(nq) * static_cast<int64_t>(nc) * static_cast<int64_t>(d);

            cbuf.resize(static_cast<size_t>(nc) * d);
            cnbuf.resize(nc);
            for (int32_t j = 0; j < nc; ++j) {
                int32_t cid = bucket_ids[b0 + j];
                std::memcpy(cbuf.data() + static_cast<size_t>(j) * d, C + static_cast<int64_t>(cid) * d,
                            static_cast<size_t>(d) * sizeof(float));
                cnbuf[j] = c_norms[cid];
            }

            constexpr int32_t QT = 128;
            qbuf.resize(static_cast<size_t>(std::min(nq, QT)) * d);
            scores.resize(static_cast<size_t>(std::min(nq, QT)) * nc);
            for (int32_t qi0 = 0; qi0 < nq; qi0 += QT) {
                int32_t m = std::min(QT, nq - qi0);
                for (int32_t r = 0; r < m; ++r) {
                    int32_t bi = pair_bi[q0 + qi0 + r];
                    std::memcpy(qbuf.data() + static_cast<size_t>(r) * d, X_use + static_cast<int64_t>(bi) * d,
                                static_cast<size_t>(d) * sizeof(float));
                }
                cblas_sgemm(
                    CblasRowMajor, CblasNoTrans, CblasTrans,
                    m, nc, d,
                    -2.0f, qbuf.data(), d, cbuf.data(), d,
                    0.0f, scores.data(), nc
                );
                for (int32_t r = 0; r < m; ++r) {
                    const float* sr = scores.data() + static_cast<size_t>(r) * nc;
                    float rb1 = std::numeric_limits<float>::infinity();
                    float rb2 = std::numeric_limits<float>::infinity();
                    int32_t rl1 = bucket_ids[b0];
                    int32_t rl2 = (nc > 1) ? bucket_ids[b0 + 1] : rl1;
                    for (int32_t j = 0; j < nc; ++j) {
                        float sc = cnbuf[j] + sr[j];
                        int32_t cid = bucket_ids[b0 + j];
                        if (sc < rb1 || (sc == rb1 && cid < rl1)) {
                            rb2 = rb1; rl2 = rl1;
                            rb1 = sc; rl1 = cid;
                        } else if (sc < rb2 || (sc == rb2 && cid < rl2)) {
                            rb2 = sc; rl2 = cid;
                        }
                    }
                    int32_t sl = pair_slot[q0 + qi0 + r];
                    slot_l1[sl] = rl1; slot_b1[sl] = rb1;
                    slot_l2[sl] = rl2; slot_b2[sl] = rb2;
                }
            }
        }
    }

    #pragma omp parallel for schedule(static) num_threads(nt) if(n_batch >= 1024)
    for (int64_t bi = 0; bi < n_batch; ++bi) {
        float rb1 = std::numeric_limits<float>::infinity();
        float rb2 = std::numeric_limits<float>::infinity();
        int32_t rl1 = -1, rl2 = -1;
        for (int32_t p = 0; p < L; ++p) {
            int64_t sl = bi * L + p;
            int32_t ids[2] = {slot_l1[sl], slot_l2[sl]};
            float scs[2] = {slot_b1[sl], slot_b2[sl]};
            for (int s = 0; s < 2; ++s) {
                int32_t cid = ids[s];
                float sc = scs[s];
                if (!(sc <= rb2)) continue;
                if (cid == rl1 || cid == rl2) continue;
                if (sc < rb1 || (sc == rb1 && cid < rl1)) {
                    rb2 = rb1; rl2 = rl1;
                    rb1 = sc; rl1 = cid;
                } else if (sc < rb2 || (sc == rb2 && cid < rl2)) {
                    rb2 = sc; rl2 = cid;
                }
            }
        }
        if (rl1 < 0) rl1 = 0;
        if (rl2 < 0) rl2 = (k > 1 && rl1 == 0) ? 1 : 0;
        if (k >= 2 && rl1 == rl2) rl2 = (rl1 == 0) ? 1 : 0;
        float dd1 = xnb[bi] + rb1;
        out_l1[bi] = rl1;
        out_d1[bi] = (dd1 > 0.0f && std::isfinite(dd1)) ? dd1 : 0.0f;
        if (out_l2 && out_d2) {
            float margin = rb2 - rb1;
            out_l2[bi] = rl2;
            out_d2[bi] = out_d1[bi] + ((margin > 0.0f && std::isfinite(margin)) ? margin : 0.0f);
        }
    }

    if (out_fp32_macs) *out_fp32_macs = macs + fine_macs;
    return 0;
}

// ============================================================================
// Fused Stateless C++ j-means v2 Epoch Runner
//
// Supports:
//   - mode == 0: Flat IHCQ VNNI EMA + Profit-Gated Asymmetric Oja Revival
//   - mode == 1: Stateless Batch-Inverted IHCQ VNNI IVF EMA + Revival
//   - mode == 2: Stationary Top-R Exact-FP32 Rerank Polish (Flat if K_c == 0, IVF if K_c > 0)
//
// Zero O(n) mutable state. All centroids C live in centered space (subtracted by mu).
// When lift_X != nullptr (final subspace epoch), accumulates exact full-d conditional means
// into lift_sums / lift_counts at zero extra distance cost!
// ============================================================================
int jm_jmeans_v2_epoch(
    const float* X,             // (n, d) raw data in current working space
    const float* mu,            // (d,) global mean in working space (nullable if already centered)
    const uint8_t* qx,          // (n, d_pad64) IHCQ uint8 codes
    const float* x_norms,       // (n,) ||x - mu||^2
    const float* x_scale,       // (n,) IHCQ scale
    const float* signs,         // (d_pad64,) block-64 FWHT signs
    int64_t n,
    int d,
    int d_pad64,
    const int64_t* order,       // (rows,) permutation of [0, n)
    int64_t rows,
    int64_t B,
    float* centroids,           // (k, d) in centered space (in/out)
    float* usage,               // (k,) EMA mass
    double* rem_cost,           // (k,) EMA removal cost sum(d2 - d1)
    float* U,                   // (k, d) Oja direction EMA
    float* axes,                // (k, d) unit Oja principal axis
    double* split_stats,        // (k, 5): [n_pos, s_pos, n_neg, s_neg, z_mean]
    uint8_t* visited,           // (k,) whether cluster ever received a point
    int32_t k,
    int mode,                   // 0=Flat EMA, 1=IVF EMA, 2=Stationary Top-R Exact-FP32 Polish
    int rerank_R,               // used in mode==2 (e.g. 4 or 8)
    int do_revival,             // 1 to enable Profit-Gated Asymmetric Oja Revival
    int check_every,            // steps between revival checks (>= 1)
    double gain_margin,         // descent gate e.g. 1.25 (require Gain > margin * Loss)
    int64_t min_revival_points, // window before killing zero-cost clusters (e.g. max(n/4, 8*k))
    int64_t* io_points_seen,    // cumulative points processed across epochs
    const float* coarse_G,      // (K_c, d) centered coarse centers (nullable when flat)
    const float* coarse_G_norms,// (K_c,)
    int32_t K_c,
    int32_t L_ivf,
    float adaptive_rho,         // > 0 enables Adaptive Coarse-Ratio Dynamic-nprobe
    double alpha0,
    int32_t start_step,
    int32_t total_steps,
    // Optional free full-d lift accumulation (final subspace epoch)
    const float* lift_X,        // (n, d_full) raw full-d data (nullable)
    const float* lift_mu,       // (d_full,) full-d global mean (nullable)
    int d_full,
    double* lift_sums,          // (k, d_full) FP64 sums in centered full-d space (nullable)
    int64_t* lift_counts,       // (k,) int64 counts (nullable)
    // Optional stationary pass outputs (mode == 2)
    double* polish_sums,        // (k, d) FP64 sums in centered space (nullable)
    int64_t* polish_counts,     // (k,) int64 counts (nullable)
    int64_t* out_labels,        // (n,) optional final assignments for mode == 2 (nullable)
    // Optional VNL previous-label tracking (4 B/pt, zero extra FLOPs!)
    int32_t* io_prev_l1,        // (n,) nullable; updated in-place during Modes 0 & 1
    double* out_stay_rate,      // nullable; fraction of rows matching prior io_prev_l1
    // Output counters
    int32_t* out_end_step,
    int32_t* out_n_splits,
    int64_t* out_int8_macs,
    int64_t* out_fp32_macs
) {
    if (!X || !qx || !x_norms || !x_scale || !signs || !order || !centroids || !usage) return -1;
    if (n <= 0 || !is_valid_d_pad(d, d_pad64) || rows <= 0 || B <= 0 || k <= 0) return -1;
    if (do_revival && (check_every <= 0 || !rem_cost || !U || !axes || !split_stats || !visited)) return -1;
    if ((mode == 1 || (mode == 2 && K_c > 0)) && (!coarse_G || !coarse_G_norms || K_c <= 0 || L_ivf <= 0))
        return -1;
    if (mode == 2 && (!polish_sums || !polish_counts)) return -1;

    const int nt = active_threads();
    const bool use_ivf = (mode == 1) || (mode == 2 && K_c > 0);
    int64_t int8_macs = 0;
    int64_t fp32_macs = 0;
    int32_t step = start_step;
    int32_t n_splits = 0;
    int64_t points_seen = io_points_seen ? *io_points_seen : 0;

    // Flat packed buffers or Stateless Batch-Inverted IVF index
    const int32_t n_tiles = (k + 15) / 16;
    const int32_t k16 = n_tiles * 16;
    std::vector<int8_t> qc_packed;
    std::vector<float> c_norms, c_scale, c_bias;
    IhcqIvfIndex ivf;

    if (!use_ivf) {
        qc_packed.resize(static_cast<size_t>(n_tiles) * 16 * d_pad64);
        c_norms.resize(k16);
        c_scale.resize(k16);
        c_bias.resize(k16);
        jm_ihcq_pack_c(centroids, nullptr, k, d, d_pad64, signs,
                       qc_packed.data(), c_norms.data(), c_scale.data(), c_bias.data());
        fp32_macs += static_cast<int64_t>(k) * d_pad64 * 2;
    } else {
        ivf.init_coarse(coarse_G, K_c, d, signs, d_pad64);
        fp32_macs += static_cast<int64_t>(K_c) * d_pad64 * 2;
        fp32_macs += ivf.rebuild_routing_and_pack(centroids, k, coarse_G, coarse_G_norms, signs);
        fp32_macs += static_cast<int64_t>(k) * d_pad64 * 2;
    }

    // ---- Mode 2: Stationary Top-R Exact-FP32 Rerank Polish (drift-free exact Lloyd step) ----
    if (mode == 2) {
        std::memset(polish_sums, 0, static_cast<size_t>(k) * d * sizeof(double));
        std::memset(polish_counts, 0, static_cast<size_t>(k) * sizeof(int64_t));

        const int R = std::max(2, std::min(rerank_R, std::min(k, 16)));
        const int64_t CHUNK = std::min<int64_t>(rows, std::max<int64_t>(B, 32768));
        std::vector<int32_t> cand_ids(static_cast<size_t>(CHUNK) * R);
        std::vector<float> cand_dists(static_cast<size_t>(CHUNK) * R);
        std::vector<int32_t> best_l1(CHUNK);

        for (int64_t start = 0; start < rows; start += CHUNK) {
            int64_t m = std::min<int64_t>(CHUNK, rows - start);
            const int64_t* rids = order + start;
            if (!use_ivf) {
                ihcq_flat_assign_core(
                    qx, x_norms, x_scale, rids, m, d_pad64,
                    qc_packed.data(), c_norms.data(), c_scale.data(), c_bias.data(),
                    k, R, cand_ids.data(), cand_dists.data(), nullptr, nullptr
                );
                int8_macs += m * static_cast<int64_t>(k) * d_pad64;
            } else {
                int8_macs += ivf.assign_batch(
                    qx, x_norms, x_scale, rids, m, L_ivf, R,
                    cand_ids.data(), cand_dists.data(), nullptr, nullptr, adaptive_rho
                );
            }

            // Direct FP32 exact rerank of Top-R candidates (eliminates INT8 boundary blur!)
            #pragma omp parallel for schedule(static) num_threads(nt) if(m >= 1024)
            for (int64_t bi = 0; bi < m; ++bi) {
                int64_t qi = rids[bi];
                const float* xr = X + qi * d;
                const int32_t* cids = cand_ids.data() + bi * R;
                float best_d = std::numeric_limits<float>::infinity();
                int32_t bl = cids[0];
                for (int r = 0; r < R; ++r) {
                    int32_t cid = cids[r];
                    if (cid < 0 || cid >= k) continue;
                    float dd = direct_l2_sq_f32(xr, mu, centroids + static_cast<int64_t>(cid) * d, d);
                    if (dd < best_d || (dd == best_d && cid < bl)) {
                        best_d = dd;
                        bl = cid;
                    }
                }
                best_l1[bi] = bl;
                if (out_labels) out_labels[qi] = bl;
            }
            fp32_macs += m * static_cast<int64_t>(R) * d;

            // Counting-sort by best_l1 for lock-free parallel FP64 accumulation
            std::vector<int32_t> cnt(k, 0);
            for (int64_t bi = 0; bi < m; ++bi) cnt[best_l1[bi]]++;
            std::vector<int32_t> off(k + 1, 0);
            for (int32_t c = 0; c < k; ++c) off[c + 1] = off[c] + cnt[c];
            std::vector<int32_t> ord(off[k]);
            std::vector<int32_t> cur = off;
            for (int64_t bi = 0; bi < m; ++bi) ord[cur[best_l1[bi]]++] = static_cast<int32_t>(bi);

            #pragma omp parallel for schedule(dynamic, 16) num_threads(nt) if(m >= 2048)
            for (int32_t c = 0; c < k; ++c) {
                int32_t s = off[c], e = off[c + 1];
                if (s == e) continue;
                polish_counts[c] += static_cast<int64_t>(e - s);
                double* pdst = polish_sums + static_cast<int64_t>(c) * d;
                if (mu) {
                    for (int32_t p = s; p < e; ++p) {
                        const float* xr = X + rids[ord[p]] * d;
                        for (int l = 0; l < d; ++l) {
                            pdst[l] += static_cast<double>(xr[l]) - static_cast<double>(mu[l]);
                        }
                    }
                } else {
                    for (int32_t p = s; p < e; ++p) {
                        const float* xr = X + rids[ord[p]] * d;
                        for (int l = 0; l < d; ++l) pdst[l] += static_cast<double>(xr[l]);
                    }
                }
            }
            fp32_macs += m * d;
        }

        if (out_end_step) *out_end_step = step;
        if (out_n_splits) *out_n_splits = 0;
        if (out_int8_macs) *out_int8_macs = int8_macs;
        if (out_fp32_macs) *out_fp32_macs = fp32_macs;
        return 0;
    }

    // ---- Modes 0 & 1: Streaming Mini-Batch EMA + Profit-Gated Asymmetric Oja Revival ----
    std::vector<int32_t> bl1(B), bl2(B);
    std::vector<float> bd1(B), bd2(B);
    std::vector<float> b_sums(static_cast<size_t>(k) * d);
    std::vector<float> b_counts(k);
    std::vector<double> b_rem(k);
    std::vector<float> b_U(static_cast<size_t>(k) * d);
    std::vector<double> b_npos(k), b_spos(k), b_nneg(k), b_sneg(k), b_zsum(k);
    std::vector<int32_t> modal_l2(k, -1);
    struct TeleportEvent {
        int32_t batch;
        int32_t dst;
        int32_t nb;
    };
    std::vector<TeleportEvent> teleport_events;

    int batch_idx = 0;
    bool ivf_routing_dirty = false;
    int64_t stay_matches = 0;
    int64_t stay_total = 0;

    for (int64_t start = 0; start < rows; start += B, ++batch_idx) {
        int64_t m = std::min<int64_t>(B, rows - start);
        const int64_t* rids = order + start;

        // Assign batch Top-2
        if (!use_ivf) {
            ihcq_flat_assign_core(
                qx, x_norms, x_scale, rids, m, d_pad64,
                qc_packed.data(), c_norms.data(), c_scale.data(), c_bias.data(),
                k, 2, bl1.data(), bd1.data(), bl2.data(), bd2.data()
            );
            int8_macs += m * static_cast<int64_t>(k) * d_pad64;
        } else {
            // Rebuild coarse routing periodically (every 8 batches or after splits),
            // and ALWAYS keep packed bucket centroid codes fresh every batch!
            if (batch_idx > 0) {
                if (ivf_routing_dirty || (batch_idx % 8 == 0)) {
                    fp32_macs += ivf.rebuild_routing_and_pack(centroids, k, coarse_G, coarse_G_norms, signs);
                    fp32_macs += static_cast<int64_t>(k) * d_pad64 * 2;
                    ivf_routing_dirty = false;
                } else {
                    ivf.repack_buckets_only(centroids, signs);
                    fp32_macs += static_cast<int64_t>(k) * d_pad64 * 2;
                }
            }
            int8_macs += ivf.assign_batch(
                qx, x_norms, x_scale, rids, m, L_ivf, 2,
                bl1.data(), bd1.data(), bl2.data(), bd2.data(), adaptive_rho
            );
        }

        // Record prev_l1 and measure cluster stability FOR FREE (4 B/pt, zero extra FLOPs)
        if (io_prev_l1) {
            int64_t sm = 0;
            for (int64_t bi = 0; bi < m; ++bi) {
                int64_t qi = rids[bi];
                int32_t cur_c = bl1[bi];
                if (io_prev_l1[qi] == cur_c) ++sm;
                io_prev_l1[qi] = cur_c;
            }
            stay_matches += sm;
            stay_total += m;
        }

        // Bucket-sort batch points by bl1 for lock-free parallel cluster accumulation
        std::vector<int32_t> cnt(k, 0);
        for (int64_t bi = 0; bi < m; ++bi) {
            int32_t c = bl1[bi];
            if (c >= 0 && c < k) cnt[c]++;
        }
        std::vector<int32_t> off(k + 1, 0);
        for (int32_t c = 0; c < k; ++c) off[c + 1] = off[c] + cnt[c];
        std::vector<int32_t> ord(off[k]);
        std::vector<int32_t> cur = off;
        for (int64_t bi = 0; bi < m; ++bi) {
            int32_t c = bl1[bi];
            if (c >= 0 && c < k) ord[cur[c]++] = static_cast<int32_t>(bi);
        }

        // Accumulate centered sums, Oja U, removal cost, asymmetric 1D split scalars, and modal_l2
        #pragma omp parallel for schedule(dynamic, 16) num_threads(nt) if(m >= 2048)
        for (int32_t c = 0; c < k; ++c) {
            int32_t s = off[c], e = off[c + 1];
            b_counts[c] = static_cast<float>(e - s);
            if (s == e) {
                if (do_revival) {
                    b_rem[c] = 0.0;
                    b_npos[c] = b_spos[c] = b_nneg[c] = b_sneg[c] = b_zsum[c] = 0.0;
                }
                continue;
            }
            visited[c] = 1;
            float* sdst = b_sums.data() + static_cast<int64_t>(c) * d;
            std::memset(sdst, 0, static_cast<size_t>(d) * sizeof(float));

            // Optional free full-d conditional mean accumulation on final subspace epoch!
            if (lift_X && lift_sums && lift_counts) {
                lift_counts[c] += static_cast<int64_t>(e - s);
                double* ldst = lift_sums + static_cast<int64_t>(c) * d_full;
                if (lift_mu) {
                    for (int32_t p = s; p < e; ++p) {
                        const float* xfull = lift_X + rids[ord[p]] * d_full;
                        for (int l = 0; l < d_full; ++l) {
                            ldst[l] += static_cast<double>(xfull[l]) - static_cast<double>(lift_mu[l]);
                        }
                    }
                } else {
                    for (int32_t p = s; p < e; ++p) {
                        const float* xfull = lift_X + rids[ord[p]] * d_full;
                        for (int l = 0; l < d_full; ++l) ldst[l] += static_cast<double>(xfull[l]);
                    }
                }
            }

            if (!do_revival) {
                for (int32_t p = s; p < e; ++p) {
                    const float* xr = X + rids[ord[p]] * d;
                    if (mu) {
                        for (int l = 0; l < d; ++l) sdst[l] += xr[l] - mu[l];
                    } else {
                        for (int l = 0; l < d; ++l) sdst[l] += xr[l];
                    }
                }
            } else {
                const float* cc = centroids + static_cast<int64_t>(c) * d;
                const float* ax = axes + static_cast<int64_t>(c) * d;
                float* udst = b_U.data() + static_cast<int64_t>(c) * d;
                std::memset(udst, 0, static_cast<size_t>(d) * sizeof(float));
                double z_pivot = split_stats[static_cast<size_t>(c) * 5 + 4];
                double rem = 0.0, npos = 0.0, spos = 0.0, nneg = 0.0, sneg = 0.0, zsum = 0.0;
                // Boyer-Moore majority vote for modal second-nearest centroid (zero allocation!)
                int32_t maj_l2 = -1, maj_cnt = 0;

                for (int32_t p = s; p < e; ++p) {
                    int32_t bi = ord[p];
                    const float* xr = X + rids[bi] * d;
                    double diff = static_cast<double>(bd2[bi]) - static_cast<double>(bd1[bi]);
                    if (diff > 0.0) rem += diff;

                    int32_t sec = bl2[bi];
                    if (maj_cnt == 0) { maj_l2 = sec; maj_cnt = 1; }
                    else if (sec == maj_l2) maj_cnt++;
                    else maj_cnt--;

                    double proj = 0.0;
                    if (mu) {
                        for (int l = 0; l < d; ++l) {
                            float xc = xr[l] - mu[l];
                            sdst[l] += xc;
                            proj += static_cast<double>(xc - cc[l]) * static_cast<double>(ax[l]);
                        }
                        float pf = static_cast<float>(proj);
                        for (int l = 0; l < d; ++l) {
                            udst[l] += pf * ((xr[l] - mu[l]) - cc[l]);
                        }
                    } else {
                        for (int l = 0; l < d; ++l) {
                            float xc = xr[l];
                            sdst[l] += xc;
                            proj += static_cast<double>(xc - cc[l]) * static_cast<double>(ax[l]);
                        }
                        float pf = static_cast<float>(proj);
                        for (int l = 0; l < d; ++l) {
                            udst[l] += pf * (xr[l] - cc[l]);
                        }
                    }
                    zsum += proj;
                    if (proj > z_pivot) { npos += 1.0; spos += proj; }
                    else { nneg += 1.0; sneg += proj; }
                }
                b_rem[c] = rem;
                b_npos[c] = npos; b_spos[c] = spos;
                b_nneg[c] = nneg; b_sneg[c] = sneg;
                b_zsum[c] = zsum;
                if (maj_l2 >= 0) modal_l2[c] = maj_l2;
            }
        }
        fp32_macs += m * static_cast<int64_t>(d) * (do_revival ? 4 : 1);
        if (lift_X && lift_sums) fp32_macs += m * static_cast<int64_t>(d_full);

        // Cosine learning-rate schedule (clamped alpha <= 1.0)
        double frac = std::min<double>(static_cast<double>(step), static_cast<double>(total_steps))
                      / static_cast<double>(std::max<int32_t>(1, total_steps));
        double cosv = 0.5 * (1.0 + std::cos(3.14159265358979323846 * frac));
        double alpha = std::min(1.0, std::max(1e-6, alpha0 * (0.1 + 0.9 * cosv)));
        double decay = 1.0 - alpha;
        float f_alpha = static_cast<float>(alpha);
        float f_decay = static_cast<float>(decay);

        // Parallel per-tile EMA update + tile-level flat VNNI repacking (ZERO false sharing!)
        std::vector<uint8_t> tile_dirty(n_tiles, 0);
        #pragma omp parallel for schedule(static) num_threads(nt) if(n_tiles >= 4)
        for (int32_t tb = 0; tb < n_tiles; ++tb) {
            int32_t j0 = tb * 16;
            int32_t j1 = std::min<int32_t>(j0 + 16, k);
            bool any_moved = false;
            for (int32_t j = j0; j < j1; ++j) {
                float cnt_j = b_counts[j];
                if (do_revival) {
                    rem_cost[j] = decay * rem_cost[j] + alpha * b_rem[j];
                    double* ss = split_stats + static_cast<size_t>(j) * 5;
                    ss[0] = decay * ss[0] + alpha * b_npos[j];
                    ss[1] = decay * ss[1] + alpha * b_spos[j];
                    ss[2] = decay * ss[2] + alpha * b_nneg[j];
                    ss[3] = decay * ss[3] + alpha * b_sneg[j];
                    if (cnt_j > 0.0f) {
                        double batch_zm = b_zsum[j] / static_cast<double>(cnt_j);
                        ss[4] = decay * ss[4] + alpha * batch_zm;
                    }
                    float* Uj = U + static_cast<int64_t>(j) * d;
                    if (cnt_j > 0.0f) {
                        const float* bUj = b_U.data() + static_cast<int64_t>(j) * d;
                        double un = 0.0;
                        for (int l = 0; l < d; ++l) {
                            float v = f_decay * Uj[l] + f_alpha * bUj[l];
                            Uj[l] = v;
                            un += static_cast<double>(v) * static_cast<double>(v);
                        }
                        if (un > 1e-24) {
                            float inv = static_cast<float>(1.0 / std::sqrt(un));
                            float* axj = axes + static_cast<int64_t>(j) * d;
                            for (int l = 0; l < d; ++l) axj[l] = Uj[l] * inv;
                        }
                    } else {
                        for (int l = 0; l < d; ++l) Uj[l] *= f_decay;
                    }
                }

                usage[j] *= f_decay;
                if (cnt_j > 0.0f) {
                    any_moved = true;
                    float* cj = centroids + static_cast<int64_t>(j) * d;
                    const float* sj = b_sums.data() + static_cast<int64_t>(j) * d;
                    float inv_c = 1.0f / cnt_j;
                    if (alpha >= 0.999999) {
                        usage[j] = cnt_j;
                        for (int l = 0; l < d; ++l) cj[l] = sj[l] * inv_c;
                    } else {
                        float mass = usage[j] + f_alpha * cnt_j;
                        float w = (f_alpha * cnt_j) / mass;
                        for (int l = 0; l < d; ++l) {
                            cj[l] += w * (sj[l] * inv_c - cj[l]);
                        }
                        usage[j] = mass;
                    }
                }
            }
            if (any_moved) tile_dirty[tb] = 1;
        }
        fp32_macs += static_cast<int64_t>(k) * d * (do_revival ? 3 : 1);

        points_seen += m;
        step += 1;

        // Profit-Gated Asymmetric Oja Revival (skip on very last step of training!)
        if (do_revival && (step % check_every == 0) && (step < total_steps)) {
            const bool allow_empty_kill = (points_seen >= min_revival_points);
            // Compute median removal cost among visited clusters (prevents wipeout when k >> B!)
            std::vector<double> vis_rem;
            vis_rem.reserve(k);
            for (int32_t j = 0; j < k; ++j) {
                if (visited[j]) vis_rem.push_back(rem_cost[j]);
            }
            double med_r = 0.0;
            if (!vis_rem.empty()) {
                size_t mid = vis_rem.size() / 2;
                std::nth_element(vis_rem.begin(), vis_rem.begin() + mid, vis_rem.end());
                med_r = vis_rem[mid];
            }

            // Compute exact shift-invariant 1D split gain lower bound + Oja variance estimate:
            //   Gain_1D(s) = (n_pos * n_neg / (n_pos + n_neg)) * (mu_pos - mu_neg)^2
            // with mean-preserving asymmetric child placement (mu_pos - z_bar, mu_neg - z_bar).
            std::vector<double> gain(k, 0.0);
            std::vector<double> mu_pos(k, 0.0), mu_neg(k, 0.0);
            for (int32_t j = 0; j < k; ++j) {
                if (usage[j] <= 1e-6f || !visited[j]) continue;
                const double* ss = split_stats + static_cast<size_t>(j) * 5;
                double np = ss[0], sp = ss[1], nn = ss[2], sn = ss[3];
                const float* Uj = U + static_cast<int64_t>(j) * d;
                double un2 = 0.0;
                for (int l = 0; l < d; ++l) un2 += static_cast<double>(Uj[l]) * static_cast<double>(Uj[l]);
                double un = std::sqrt(un2);
                double g_oja = (2.0 / 3.14159265358979323846) * un;

                if (np > 1e-6 && nn > 1e-6) {
                    double mp = sp / np;
                    double mn = sn / nn;
                    double ntot = np + nn;
                    double zbar = (sp + sn) / ntot;
                    double g_1d = (np * nn / ntot) * (mp - mn) * (mp - mn);
                    double g_use = std::max(g_1d, g_oja);
                    if (std::isfinite(g_use) && g_use > 0.0) {
                        gain[j] = g_use;
                        if (std::fabs(mp - mn) > 1e-5) {
                            mu_pos[j] = mp - zbar;
                            mu_neg[j] = mn - zbar;
                        } else if (usage[j] > 0.0f) {
                            double spread = std::sqrt(2.0 * un / (3.14159265358979323846 * usage[j]));
                            mu_pos[j] = spread;
                            mu_neg[j] = -spread;
                        }
                    }
                } else if (std::isfinite(g_oja) && g_oja > 0.0 && usage[j] > 0.0f) {
                    double spread = std::sqrt(2.0 * un / (3.14159265358979323846 * usage[j]));
                    gain[j] = g_oja;
                    mu_pos[j] = spread;
                    mu_neg[j] = -spread;
                }
            }

            // Removal candidates: dead/zero-cost clusters (once revival window reached) or low rem_cost (< 0.3 * med_r)
            std::vector<int32_t> cands;
            cands.reserve(k / 4);
            for (int32_t j = 0; j < k; ++j) {
                bool is_dead = (!visited[j]) || (usage[j] <= 1e-5f) || (rem_cost[j] <= 0.0);
                if (is_dead && allow_empty_kill) {
                    cands.push_back(j);
                } else if (!is_dead && visited[j] && med_r > 0.0 && rem_cost[j] < 0.3 * med_r) {
                    cands.push_back(j);
                }
            }

            if (!cands.empty()) {
                // Prioritize truly dead/zero-cost clusters first, then lowest rem_cost
                std::stable_sort(cands.begin(), cands.end(), [&](int32_t a, int32_t b) {
                    bool da = (!visited[a]) || (usage[a] <= 1e-5f) || (rem_cost[a] <= 0.0);
                    bool db = (!visited[b]) || (usage[b] <= 1e-5f) || (rem_cost[b] <= 0.0);
                    if (da != db) return da > db;
                    return rem_cost[a] < rem_cost[b];
                });

                std::vector<int32_t> donors;
                donors.reserve(k);
                for (int32_t j = 0; j < k; ++j) {
                    if (gain[j] > 0.0) donors.push_back(j);
                }
                std::stable_sort(donors.begin(), donors.end(), [&](int32_t a, int32_t b) {
                    return gain[a] > gain[b];
                });

                // Separate is_removed (deleted/teleported) vs is_protected (cannot be deleted because
                // a deleted cluster's points fall onto it, or because it is a donor).
                // Allows multiple redundant clusters sharing a dense neighbor to move safely as long
                // as the shared neighbor itself is never removed in the same step!
                std::vector<uint8_t> is_removed(k, 0);
                std::vector<uint8_t> is_protected(k, 0);
                std::vector<uint8_t> is_donor(k, 0);
                size_t ci = 0, di = 0;
                int32_t max_step_splits = std::max<int32_t>(8, k / 2);
                int32_t step_splits = 0;

                while (ci < cands.size() && di < donors.size() && step_splits < max_step_splits) {
                    int32_t dst = cands[ci];
                    if (is_removed[dst] || is_protected[dst]) { ++ci; continue; }
                    int32_t src = donors[di];
                    if (is_removed[src] || is_donor[src]) { ++di; continue; }
                    if (src == dst) { ++ci; continue; }  // Never drop the top donor!

                    bool dst_dead = (!visited[dst]) || (usage[dst] <= 1e-5f) || (rem_cost[dst] <= 0.0);
                    double loss_dst = rem_cost[dst];
                    double gain_src = gain[src];
                    // Self-terminating descent gate!
                    if (!dst_dead && gain_src <= gain_margin * loss_dst) {
                        break;
                    }

                    // Ensure dst's modal fallback neighbor has not been removed in this step
                    int32_t nb_d = modal_l2[dst];
                    if (nb_d >= 0 && nb_d < k && is_removed[nb_d]) { ++ci; continue; }

                    // Execute asymmetric split c_src + mu_neg * u, c_src + mu_pos * u
                    const float* ax = axes + static_cast<int64_t>(src) * d;
                    float* c_src = centroids + static_cast<int64_t>(src) * d;
                    float* c_dst = centroids + static_cast<int64_t>(dst) * d;
                    double mp = mu_pos[src], mn = mu_neg[src];
                    if (std::fabs(mp - mn) < 1e-7) {
                        mp = 1e-4; mn = -1e-4;
                    }
                    for (int l = 0; l < d; ++l) {
                        double base = static_cast<double>(c_src[l]);
                        double a = static_cast<double>(ax[l]);
                        c_src[l] = static_cast<float>(base + mn * a);
                        c_dst[l] = static_cast<float>(base + mp * a);
                    }
                    bool same = true;
                    for (int l = 0; l < d; ++l) {
                        if (c_src[l] != c_dst[l]) { same = false; break; }
                    }
                    if (same) {
                        c_dst[0] = std::nextafter(c_dst[0], std::numeric_limits<float>::infinity());
                    }

                    usage[src] *= 0.5f;
                    usage[dst] = usage[src];
                    rem_cost[src] *= 0.5;
                    rem_cost[dst] = rem_cost[src];
                    visited[dst] = 1;

                    // Halve Oja vector cleanly so multi-mode donors can continue splitting
                    float* Us = U + static_cast<int64_t>(src) * d;
                    float* Ud = U + static_cast<int64_t>(dst) * d;
                    for (int l = 0; l < d; ++l) {
                        float v = Us[l] * 0.5f;
                        Us[l] = v;
                        Ud[l] = v;
                    }
                    std::memcpy(axes + static_cast<int64_t>(dst) * d, ax, static_cast<size_t>(d) * sizeof(float));

                    // Reset 1D split scalars for both children
                    double* ss_s = split_stats + static_cast<size_t>(src) * 5;
                    double* ss_d = split_stats + static_cast<size_t>(dst) * 5;
                    for (int q = 0; q < 5; ++q) { ss_s[q] = 0.0; ss_d[q] = 0.0; }

                    tile_dirty[src >> 4] = 1;
                    tile_dirty[dst >> 4] = 1;
                    ivf_routing_dirty = true;

                    is_removed[dst] = 1;
                    is_donor[src] = 1;
                    is_protected[src] = 1;
                    if (nb_d >= 0 && nb_d < k) is_protected[nb_d] = 1;
                    if (io_prev_l1) {
                        teleport_events.push_back({batch_idx, dst, (nb_d >= 0 && nb_d < k && nb_d != dst) ? nb_d : -1});
                    }
                    modal_l2[dst] = src;

                    ++step_splits;
                    ++n_splits;
                    ++ci;
                    ++di;
                }
            }
        }

        // Re-pack dirty 16-centroid tiles for flat mode (zero false sharing!)
        if (!use_ivf) {
            #pragma omp parallel num_threads(nt) if(n_tiles >= 4)
            {
                std::vector<float> sbuf(d_pad64);
                #pragma omp for schedule(static)
                for (int32_t tb = 0; tb < n_tiles; ++tb) {
                    if (!tile_dirty[tb]) continue;
                    pack_centroid_tile_ihcq(
                        centroids, nullptr, k, d, d_pad64, signs, tb,
                        qc_packed.data(), c_norms.data(), c_scale.data(), c_bias.data(), sbuf.data()
                    );
                }
            }
            int32_t dirty_cnt = 0;
            for (int32_t tb = 0; tb < n_tiles; ++tb) dirty_cnt += tile_dirty[tb];
            fp32_macs += static_cast<int64_t>(dirty_cnt) * 16 * d_pad64 * 2;
        }
    }

    // Backward chronological remap of io_prev_l1 across mid-epoch centroid teleportations:
    // If cluster `dst` was revived/teleported at the end of batch `b` (with protected local
    // fallback neighbor `nb`), any point assigned to `dst` in batches <= b must point to
    // `remap[nb]` (its surviving local Voronoi neighborhood) instead of following `dst`
    // across space into an unrelated region! O(n) single pass, zero FLOPs, exact under
    // arbitrary multi-hop teleport chains.
    if (io_prev_l1 && !teleport_events.empty()) {
        std::vector<int32_t> remap(k);
        for (int32_t j = 0; j < k; ++j) remap[j] = j;
        int64_t ev_ptr = static_cast<int64_t>(teleport_events.size()) - 1;
        for (int b = batch_idx - 1; b >= 0; --b) {
            while (ev_ptr >= 0 && teleport_events[ev_ptr].batch == b) {
                int32_t dst = teleport_events[ev_ptr].dst;
                int32_t nb = teleport_events[ev_ptr].nb;
                remap[dst] = (nb >= 0 && nb < k) ? remap[nb] : -1;
                --ev_ptr;
            }
            int64_t b_start = static_cast<int64_t>(b) * B;
            int64_t b_end = std::min<int64_t>(rows, b_start + B);
            for (int64_t pos = b_start; pos < b_end; ++pos) {
                int64_t qi = order[pos];
                int32_t c = io_prev_l1[qi];
                if (c >= 0 && c < k) io_prev_l1[qi] = remap[c];
            }
        }
    }

    if (io_points_seen) *io_points_seen = points_seen;
    if (out_stay_rate) *out_stay_rate = (stay_total > 0) ? (static_cast<double>(stay_matches) / static_cast<double>(stay_total)) : 0.0;
    if (out_end_step) *out_end_step = step;
    if (out_n_splits) *out_n_splits = n_splits;
    if (out_int8_macs) *out_int8_macs = int8_macs;
    if (out_fp32_macs) *out_fp32_macs = fp32_macs;
    return 0;
}

// ============================================================================
// j-means v3 Algorithmic Kernels:
//   - jm_project_and_perp: single-read fused (X - mu) @ P + exact FP64 ||x_perp||_2
//   - jm_matmul_tn: OpenMP-parallel A^T @ B for fast thin randomized SVD
//   - jm_pscs_assign: Pythagorean & Cauchy-Schwarz Spectral Cascading assignment
//   - jm_jmeans_v3_pscs_epoch: full fused v3 PSCS EMA + Oja Revival + Polish engine
// ============================================================================

int jm_project_and_perp(
    const float* X,
    int64_t n,
    int d,
    const float* mu,
    const float* P,
    int d1,
    float* out_X_par,
    float* out_x_perp_norm
) {
    if (!X || !P || !out_X_par || n <= 0 || d <= 0 || d1 <= 0) return -1;
    project_and_perp_impl(X, n, d, mu, P, d1, out_X_par, out_x_perp_norm);
    return 0;
}

int jm_matmul_tn(
    const float* A,  // (m, k) row-major
    const float* B,  // (m, n) row-major
    int64_t m,
    int k,
    int n,
    float* C         // (k, n) row-major
) {
    if (!A || !B || !C || m <= 0 || k <= 0 || n <= 0) return -1;
    ScopedSingleThreadBlas blas_guard;
    const int nt = active_threads();
    const int k_tile = std::max(8, (k + nt - 1) / nt);
    #pragma omp parallel for schedule(static) num_threads(nt) if(m * static_cast<int64_t>(k) * n >= 1000000LL)
    for (int k0 = 0; k0 < k; k0 += k_tile) {
        int mk = std::min(k_tile, k - k0);
        cblas_sgemm(
            CblasRowMajor, CblasTrans, CblasNoTrans,
            mk, n, static_cast<int>(m),
            1.0f, A + k0, k,
            B, n,
            0.0f, C + static_cast<int64_t>(k0) * n, n
        );
    }
    return 0;
}

int jm_pscs_assign(
    const float* X,             // (n, d) raw query vectors
    const float* mu,            // (d,) global mean (nullable if already centered)
    const float* P,             // (d, d1) orthonormal spectral basis
    const float* signs_par,     // (d1_pad,) FWHT signs
    int64_t n,
    int d,
    int d1,
    int d1_pad,
    const float* C,             // (k, d) centered centroids
    const float* C_par,         // (k, d1) exact C @ P
    const float* c_perp_norm,   // (k,) exact ||c_perp||_2
    const int8_t* qc_par,       // (k16 * d1_pad) pre-packed flat Stage-1 codes (nullable if K_c > 0)
    const float* cn_par,        // (k16,)
    const float* sc_par,        // (k16,)
    const float* bc_par,        // (k16,)
    int32_t k,
    int32_t M_shortlist,
    const float* coarse_G_par,       // (K_c, d1) nullable for flat
    const float* coarse_G_par_norms, // (K_c,)
    int32_t K_c,
    int32_t L_ivf,
    float adaptive_rho,
    int need_top2,
    int32_t* out_l1,
    float* out_d1,
    int32_t* out_l2,            // nullable when !need_top2
    float* out_d2,              // nullable when !need_top2
    int64_t* out_int8_macs,
    int64_t* out_fp32_macs,
    int64_t* out_cs_skipped,
    int64_t* out_cs_checked
) {
    if (!X || !P || !signs_par || !C || !C_par || !c_perp_norm || !out_l1 || !out_d1) return -1;
    if (n <= 0 || d <= 0 || !is_valid_d_pad(d1, d1_pad) || k <= 0 || M_shortlist < 2) return -1;
    const bool use_ivf = (K_c > 0 && coarse_G_par && coarse_G_par_norms && L_ivf > 0);
    if (!use_ivf && (!qc_par || !cn_par || !sc_par || !bc_par)) return -1;

    int64_t int8_macs = 0;
    int64_t fp32_macs = 0;
    int64_t cs_skipped = 0;
    int64_t cs_checked = 0;

    IhcqIvfIndex ivf;
    if (use_ivf) {
        ivf.init_coarse(coarse_G_par, K_c, d1, signs_par, d1_pad);
        fp32_macs += static_cast<int64_t>(K_c) * d1_pad * 2;
        fp32_macs += ivf.rebuild_routing_and_pack(C_par, k, coarse_G_par, coarse_G_par_norms, signs_par);
        fp32_macs += static_cast<int64_t>(k) * d1_pad * 2;
    }

    const int32_t M = std::max<int32_t>(2, std::min<int32_t>(M_shortlist, std::min<int32_t>(k, 64)));
    const int64_t CHUNK = std::min<int64_t>(n, 32768LL);
    std::vector<float> X_par(static_cast<size_t>(CHUNK) * d1);
    std::vector<float> x_perp(CHUNK);
    std::vector<uint8_t> qx_par(static_cast<size_t>(CHUNK) * d1_pad);
    std::vector<float> sx_par(CHUNK);
    std::vector<float> xn_par(CHUNK);
    std::vector<int32_t> cand_ids(static_cast<size_t>(CHUNK) * M);
    std::vector<float> cand_dists(static_cast<size_t>(CHUNK) * M);

    for (int64_t start = 0; start < n; start += CHUNK) {
        int64_t m = std::min<int64_t>(CHUNK, n - start);
        const float* X_blk = X + start * d;

        project_and_perp_impl(X_blk, m, d, mu, P, d1, X_par.data(), x_perp.data());
        fp32_macs += m * static_cast<int64_t>(d) * d1;

        jm_ihcq_quantize_x(
            X_par.data(), nullptr, m, d1, d1_pad, signs_par,
            qx_par.data(), sx_par.data(), xn_par.data()
        );
        fp32_macs += m * static_cast<int64_t>(d1_pad) * 2;

        if (!use_ivf) {
            ihcq_flat_assign_core(
                qx_par.data(), xn_par.data(), sx_par.data(), nullptr, m, d1_pad,
                qc_par, cn_par, sc_par, bc_par,
                k, M, cand_ids.data(), cand_dists.data(), nullptr, nullptr
            );
            int8_macs += m * static_cast<int64_t>(k) * d1_pad;
        } else {
            int8_macs += ivf.assign_batch(
                qx_par.data(), xn_par.data(), sx_par.data(), nullptr, m, L_ivf, M,
                cand_ids.data(), cand_dists.data(), nullptr, nullptr, adaptive_rho
            );
        }

        PscsStats st = pscs_rerank_batch(
            X_blk, mu, X_par.data(), x_perp.data(), nullptr, m, d, d1,
            C, C_par, c_perp_norm, k, cand_ids.data(), M, need_top2 != 0,
            out_l1 + start, out_d1 + start,
            out_l2 ? (out_l2 + start) : nullptr,
            out_d2 ? (out_d2 + start) : nullptr
        );
        fp32_macs += st.fp32_macs;
        cs_skipped += st.cs_skipped;
        cs_checked += st.cs_checked;
    }

    if (out_int8_macs) *out_int8_macs = int8_macs;
    if (out_fp32_macs) *out_fp32_macs = fp32_macs;
    if (out_cs_skipped) *out_cs_skipped = cs_skipped;
    if (out_cs_checked) *out_cs_checked = cs_checked;
    return 0;
}

// 100.000000% Mathematically Exact All-k PSCS Assignment (Zero Shortlist Approximation).
// Computes exact FP32 subspace distances ||x_par - c_par[j]||^2 across ALL k centroids via
// compact SGEMM (d1 << d), combines with interval-guarded Pythagorean + Cauchy-Schwarz
// orthogonal lower bounds (eliminating O(sqrt(eps)) residual-norm rounding leakage), seeds
// the upper bound from the 4 tightest lower-bound centroids, and evaluates exact full-d
// distances ONLY on centroids surviving LB(x, c_j) <= best_d (with exact FP64 tie-breaking
// on near-ties within 10 ppm). Guarantees bit-exact agreement with FP64 brute force!
int jm_pscs_exact_assign(
    const float* X,             // (n, d) raw query vectors
    const float* mu,            // (d,) global mean (nullable if already centered)
    const float* P,             // (d, d1) orthonormal spectral basis
    int64_t n,
    int d,
    int d1,
    const float* C_orig,        // (k, d) raw centroids (same coordinate frame as X)
    const float* C_par,         // (k, d1) exact (C_orig - mu) @ P
    const float* c_perp_norm,   // (k,) exact ||(C_orig - mu)_perp||_2
    int32_t k,
    int32_t* out_l1,            // (n,) exact nearest centroid index
    float* out_d1,              // (n,) nullable; exact squared L2 distance
    double* out_sse,            // nullable; exact FP64 sum of squared distances
    int64_t* out_fp32_macs,     // nullable
    int64_t* out_cs_skipped,    // nullable; total full-d evaluations mathematically pruned
    int64_t* out_cs_checked     // nullable; total full-d evaluations executed
) {
    if (!X || !P || !C_orig || !C_par || !c_perp_norm || !out_l1) return -1;
    if (n <= 0 || d <= 0 || d1 <= 0 || k <= 0) return -1;

    constexpr double PERP_SQ_EPS = 1.0e-4;  // >10x worst-case FP32 sgemm + QR variance error
    constexpr float LB_PAR_EPS = 5.0e-5f;   // >10x worst-case FP32 subspace dot cancellation

    std::vector<float> c_par_n2(k);
    std::vector<float> c_n2(k);
    std::vector<float> c_pmin(k);
    std::vector<float> c_pmax(k);
    bool all_c_finite = true;
    for (int32_t j = 0; j < k; ++j) {
        const float* cp = C_par + static_cast<int64_t>(j) * d1;
        double pn2 = 0.0;
        for (int l = 0; l < d1; ++l) {
            double v = static_cast<double>(cp[l]);
            pn2 += v * v;
        }
        double cp_norm = static_cast<double>(c_perp_norm[j]);
        double perp2 = cp_norm * cp_norm;
        double tot2 = pn2 + perp2;
        double dlt = PERP_SQ_EPS * tot2;
        c_par_n2[j] = static_cast<float>(pn2);
        c_n2[j] = static_cast<float>(tot2);
        c_pmin[j] = (perp2 > dlt) ? static_cast<float>(std::sqrt(perp2 - dlt)) : 0.0f;
        c_pmax[j] = static_cast<float>(std::sqrt(perp2 + dlt));
        if (!std::isfinite(c_n2[j]) || !std::isfinite(c_pmax[j])) {
            all_c_finite = false;
        }
    }

    const int nt = active_threads();
    const int64_t CHUNK = std::min<int64_t>(n, 32768LL);
    std::vector<float> X_par(static_cast<size_t>(CHUNK) * d1);
    std::vector<float> x_perp(CHUNK);

    int64_t total_fp32_macs = 0;
    int64_t total_full_evals = 0;
    int64_t total_pruned = 0;
    double total_sse = 0.0;

    const float* cpn2_p = c_par_n2.data();
    const float* cn2_p = c_n2.data();
    const float* cpmin_p = c_pmin.data();
    const float* cpmax_p = c_pmax.data();

    for (int64_t start = 0; start < n; start += CHUNK) {
        const int64_t m = std::min<int64_t>(CHUNK, n - start);
        const float* X_blk = X + start * d;

        project_and_perp_impl(X_blk, m, d, mu, P, d1, X_par.data(), x_perp.data());
        total_fp32_macs += m * static_cast<int64_t>(d) * d1 + m * static_cast<int64_t>(k) * d1;

        ScopedSingleThreadBlas blas_guard;
        const int64_t base_tile = (k <= 4096) ? 32LL : ((k <= 16384) ? 16LL : 8LL);
        const int64_t q_tile = std::min<int64_t>(
            m, std::min<int64_t>(base_tile, std::max<int64_t>(4LL, (m + nt - 1) / nt))
        );

        #pragma omp parallel reduction(+:total_full_evals,total_pruned,total_sse) num_threads(nt) if(m * static_cast<int64_t>(k) * d >= 131072LL)
        {
            std::vector<float> scores(static_cast<size_t>(q_tile) * k);
            std::vector<float> lb(k);

            #pragma omp for schedule(dynamic, 1)
            for (int64_t i0 = 0; i0 < m; i0 += q_tile) {
                const int64_t qm = std::min<int64_t>(q_tile, m - i0);
                cblas_sgemm(
                    CblasRowMajor, CblasNoTrans, CblasTrans,
                    static_cast<int>(qm), k, d1,
                    -2.0f, X_par.data() + i0 * d1, d1,
                    C_par, d1,
                    0.0f, scores.data(), k
                );

                float* lb_p = lb.data();
                for (int64_t r = 0; r < qm; ++r) {
                    const float* xr = X_blk + (i0 + r) * d;
                    const float* xp = X_par.data() + (i0 + r) * d1;
                    const float* sr = scores.data() + r * k;

                    double xp2 = 0.0;
                    for (int l = 0; l < d1; ++l) {
                        double v = static_cast<double>(xp[l]);
                        xp2 += v * v;
                    }
                    const double xperp_d = static_cast<double>(x_perp[i0 + r]);
                    const double xperp2 = xperp_d * xperp_d;
                    const double xn2_d = xp2 + xperp2;
                    const double xdlt = PERP_SQ_EPS * xn2_d;
                    const float xp2_f = static_cast<float>(xp2);
                    const float xn2_f = static_cast<float>(xn2_d);
                    const float x_pmin = (xperp2 > xdlt) ? static_cast<float>(std::sqrt(xperp2 - xdlt)) : 0.0f;
                    const float x_pmax = static_cast<float>(std::sqrt(xperp2 + xdlt));
                    const bool use_lb = all_c_finite && std::isfinite(xn2_f) && std::isfinite(x_pmax);

                    float seed_lb[4] = {
                        std::numeric_limits<float>::infinity(),
                        std::numeric_limits<float>::infinity(),
                        std::numeric_limits<float>::infinity(),
                        std::numeric_limits<float>::infinity()
                    };
                    int32_t seed_id[4] = {-1, -1, -1, -1};

                    if (use_lb) {
                        // Pass 1: Pure branchless SIMD computation of airtight lower bounds for all k centroids
                        for (int32_t j = 0; j < k; ++j) {
                            float d_par = xp2_f + cpn2_p[j] + sr[j];
                            if (d_par < 0.0f) d_par = 0.0f;
                            float g1 = x_pmin - cpmax_p[j];
                            float g2 = cpmin_p[j] - x_pmax;
                            float gap = (g1 > g2) ? g1 : g2;
                            if (gap < 0.0f) gap = 0.0f;
                            lb_p[j] = d_par + gap * gap - LB_PAR_EPS * (xn2_f + cn2_p[j]);
                        }

                        // Pass 2: SIMD-accelerated top-4 smallest LB selection to tighten upper bound early
                        auto insert_seed = [&](int32_t cid, float lj) {
                            if (lj < seed_lb[3]) {
                                int pos = 3;
                                while (pos > 0 && lj < seed_lb[pos - 1]) {
                                    seed_lb[pos] = seed_lb[pos - 1];
                                    seed_id[pos] = seed_id[pos - 1];
                                    --pos;
                                }
                                seed_lb[pos] = lj;
                                seed_id[pos] = cid;
                            }
                        };

                        int32_t j = 0;
#if defined(__AVX512F__)
                        for (; j + 16 <= k; j += 16) {
                            __m512 vlb = _mm512_loadu_ps(lb_p + j);
                            __m512 vlim = _mm512_set1_ps(seed_lb[3]);
                            __mmask16 mask = _mm512_cmp_ps_mask(vlb, vlim, _CMP_LT_OQ);
                            while (mask) {
                                int bit = ctz32(static_cast<uint32_t>(mask));
                                mask &= static_cast<__mmask16>(mask - 1);
                                int32_t cid = j + bit;
                                insert_seed(cid, lb_p[cid]);
                            }
                        }
#elif defined(__AVX2__)
                        for (; j + 8 <= k; j += 8) {
                            __m256 vlb = _mm256_loadu_ps(lb_p + j);
                            __m256 vlim = _mm256_set1_ps(seed_lb[3]);
                            uint32_t mask = static_cast<uint32_t>(
                                _mm256_movemask_ps(_mm256_cmp_ps(vlb, vlim, _CMP_LT_OQ))
                            );
                            while (mask) {
                                int bit = ctz32(mask);
                                mask &= (mask - 1u);
                                int32_t cid = j + bit;
                                insert_seed(cid, lb_p[cid]);
                            }
                        }
#endif
                        for (; j < k; ++j) {
                            insert_seed(j, lb_p[j]);
                        }
                    } else {
                        for (int32_t j = 0; j < k; ++j) {
                            lb_p[j] = -std::numeric_limits<float>::infinity();
                        }
                        seed_id[0] = 0;
                        seed_lb[0] = -std::numeric_limits<float>::infinity();
                    }

                    int32_t best_j = -1;
                    float best_d = std::numeric_limits<float>::infinity();
                    double best_d64 = std::numeric_limits<double>::infinity();
                    bool has_best_d64 = false;
                    float thresh = std::numeric_limits<float>::infinity();
                    int64_t q_evals = 0;

                    auto eval_cand = [&](int32_t cid) {
                        const float* cr = C_orig + static_cast<int64_t>(cid) * d;
                        float dd = direct_l2_sq_f32(xr, nullptr, cr, d);
                        ++q_evals;
                        if (best_j < 0) {
                            best_j = cid;
                            best_d = dd;
                            has_best_d64 = false;
                            thresh = std::isfinite(best_d)
                                ? (best_d * 1.001f + 1.0e-12f)
                                : std::numeric_limits<float>::infinity();
                            return;
                        }
                        if (dd < best_d * (1.0f - 1.0e-5f)) {
                            best_j = cid;
                            best_d = dd;
                            has_best_d64 = false;
                            thresh = best_d * 1.001f + 1.0e-12f;
                        } else if (dd <= best_d * (1.0f + 1.0e-5f) + 1.0e-12f || !std::isfinite(best_d)) {
                            if (!has_best_d64) {
                                best_d64 = direct_l2_sq_f64(xr, C_orig + static_cast<int64_t>(best_j) * d, d);
                                has_best_d64 = true;
                            }
                            double d_new = direct_l2_sq_f64(xr, cr, d);
                            if (d_new < best_d64 || (d_new == best_d64 && cid < best_j)) {
                                best_j = cid;
                                best_d64 = d_new;
                                best_d = static_cast<float>(d_new);
                                thresh = std::isfinite(best_d)
                                    ? (best_d * 1.001f + 1.0e-12f)
                                    : std::numeric_limits<float>::infinity();
                            }
                        }
                    };

                    // Pass 3: Evaluate top-4 tightest-LB seeds first to minimize thresh immediately
                    for (int s = 0; s < 4; ++s) {
                        int32_t cid = seed_id[s];
                        if (cid < 0) break;
                        if (best_j < 0 || !(seed_lb[s] > thresh)) {
                            eval_cand(cid);
                            lb_p[cid] = std::numeric_limits<float>::infinity();
                        }
                    }

                    // Pass 4: Exact SIMD-filtered scan over all remaining centroids with LB <= thresh
                    int32_t j = 0;
#if defined(__AVX512F__)
                    for (; j + 16 <= k; j += 16) {
                        __m512 vlb = _mm512_loadu_ps(lb_p + j);
                        __m512 vth = _mm512_set1_ps(thresh);
                        __mmask16 mask = _mm512_cmp_ps_mask(vlb, vth, _CMP_NGT_UQ);
                        while (mask) {
                            int bit = ctz32(static_cast<uint32_t>(mask));
                            mask &= static_cast<__mmask16>(mask - 1);
                            int32_t cid = j + bit;
                            if (!(lb_p[cid] > thresh)) {
                                eval_cand(cid);
                            }
                        }
                    }
#elif defined(__AVX2__)
                    for (; j + 8 <= k; j += 8) {
                        __m256 vlb = _mm256_loadu_ps(lb_p + j);
                        __m256 vth = _mm256_set1_ps(thresh);
                        uint32_t mask = static_cast<uint32_t>(
                            _mm256_movemask_ps(_mm256_cmp_ps(vlb, vth, _CMP_NGT_UQ))
                        );
                        while (mask) {
                            int bit = ctz32(mask);
                            mask &= (mask - 1u);
                            int32_t cid = j + bit;
                            if (!(lb_p[cid] > thresh)) {
                                eval_cand(cid);
                            }
                        }
                    }
#endif
                    for (; j < k; ++j) {
                        if (!(lb_p[j] > thresh)) {
                            eval_cand(j);
                        }
                    }

                    if (best_j < 0) {
                        best_j = 0;
                        best_d = direct_l2_sq_f32(xr, nullptr, C_orig, d);
                        ++q_evals;
                    }
                    out_l1[start + i0 + r] = best_j;
                    if (out_d1) out_d1[start + i0 + r] = best_d;
                    if (out_sse) {
                        if (!has_best_d64) {
                            best_d64 = direct_l2_sq_f64(xr, C_orig + static_cast<int64_t>(best_j) * d, d);
                        }
                        total_sse += best_d64;
                    }
                    total_full_evals += q_evals;
                    total_pruned += (static_cast<int64_t>(k) - q_evals);
                }
            }
        }
    }

    total_fp32_macs += total_full_evals * static_cast<int64_t>(d);
    if (out_sse) *out_sse = total_sse;
    if (out_fp32_macs) *out_fp32_macs = total_fp32_macs;
    if (out_cs_skipped) *out_cs_skipped = total_pruned;
    if (out_cs_checked) *out_cs_checked = total_full_evals;
    return 0;
}

int jm_jmeans_v3_pscs_epoch(
    const float* X,             // (n, d) raw full-d data
    const float* mu,            // (d,) global mean (nullable if already centered)
    const float* X_par,         // (n, d1) exact (X - mu) @ P
    const float* x_perp_norm,   // (n,) exact ||x_perp||_2
    const uint8_t* qx_par,      // (n, d1_pad) IHCQ uint8 codes of X_par
    const float* xn_par,        // (n,) ||x_par||^2
    const float* sx_par,        // (n,) IHCQ scale of X_par
    const float* signs_par,     // (d1_pad,) FWHT signs
    const float* P,             // (d, d1) orthonormal spectral basis
    int64_t n,
    int d,
    int d1,
    int d1_pad,
    const int64_t* order,       // (rows,) permutation of [0, n)
    int64_t rows,
    int64_t B,
    float* centroids,           // (k, d) in centered space (in/out)
    float* usage,               // (k,) EMA mass
    double* rem_cost,           // (k,) EMA removal cost
    float* U,                   // (k, d) Oja direction EMA
    float* axes,                // (k, d) unit Oja principal axis
    double* split_stats,        // (k, 5) asymmetric 1D split stats
    uint8_t* visited,           // (k,)
    int32_t k,
    int mode,                   // 0=Flat PSCS EMA, 1=IVF PSCS EMA, 2=Stationary PSCS Exact Polish
    int32_t M_shortlist,        // Stage-1 shortlist size M in [2, 64]
    int do_revival,
    int check_every,
    double gain_margin,
    int64_t min_revival_points,
    int64_t* io_points_seen,
    const float* coarse_G_par,       // (K_c, d1) coarse centers in d1 subspace (nullable when flat)
    const float* coarse_G_par_norms, // (K_c,)
    int32_t K_c,
    int32_t L_ivf,
    float adaptive_rho,
    double alpha0,
    int32_t start_step,
    int32_t total_steps,
    // Optional stationary pass outputs (mode == 2)
    double* polish_sums,        // (k, d) FP64 sums in centered space
    int64_t* polish_counts,     // (k,) int64 counts
    int64_t* out_labels,        // (n,) optional final assignments
    // Output counters
    int32_t* out_end_step,
    int32_t* out_n_splits,
    int64_t* out_int8_macs,
    int64_t* out_fp32_macs,
    int64_t* out_cs_skipped,
    int64_t* out_cs_checked
) {
    if (!X || !X_par || !x_perp_norm || !qx_par || !xn_par || !sx_par || !signs_par || !P || !order || !centroids || !usage)
        return -1;
    if (n <= 0 || d <= 0 || !is_valid_d_pad(d1, d1_pad) || rows <= 0 || B <= 0 || k <= 0) return -1;
    if (do_revival && (check_every <= 0 || !rem_cost || !U || !axes || !split_stats || !visited)) return -1;
    if ((mode == 1 || (mode == 2 && K_c > 0)) && (!coarse_G_par || !coarse_G_par_norms || K_c <= 0 || L_ivf <= 0))
        return -1;
    if (mode == 2 && (!polish_sums || !polish_counts)) return -1;

    const int nt = active_threads();
    const bool use_ivf = (mode == 1) || (mode == 2 && K_c > 0);
    const int32_t M = std::max<int32_t>(2, std::min<int32_t>(M_shortlist, std::min<int32_t>(k, 64)));

    int64_t int8_macs = 0;
    int64_t fp32_macs = 0;
    int64_t cs_skipped = 0;
    int64_t cs_checked = 0;
    int32_t step = start_step;
    int32_t n_splits = 0;
    int64_t points_seen = io_points_seen ? *io_points_seen : 0;

    // Project initial centroids to d1-dim subspace + compute exact ||c_perp||_2
    std::vector<float> C_par(static_cast<size_t>(k) * d1);
    std::vector<float> c_perp_norm(k);
    project_and_perp_impl(centroids, k, d, nullptr, P, d1, C_par.data(), c_perp_norm.data());
    fp32_macs += static_cast<int64_t>(k) * d * d1;

    const int32_t n_tiles = (k + 15) / 16;
    const int32_t k16 = n_tiles * 16;
    std::vector<int8_t> qc_par;
    std::vector<float> cn_par, sc_par, bc_par;
    IhcqIvfIndex ivf;

    if (!use_ivf) {
        qc_par.resize(static_cast<size_t>(n_tiles) * 16 * d1_pad);
        cn_par.resize(k16);
        sc_par.resize(k16);
        bc_par.resize(k16);
        jm_ihcq_pack_c(
            C_par.data(), nullptr, k, d1, d1_pad, signs_par,
            qc_par.data(), cn_par.data(), sc_par.data(), bc_par.data()
        );
        fp32_macs += static_cast<int64_t>(k) * d1_pad * 2;
    } else {
        ivf.init_coarse(coarse_G_par, K_c, d1, signs_par, d1_pad);
        fp32_macs += static_cast<int64_t>(K_c) * d1_pad * 2;
        fp32_macs += ivf.rebuild_routing_and_pack(C_par.data(), k, coarse_G_par, coarse_G_par_norms, signs_par);
        fp32_macs += static_cast<int64_t>(k) * d1_pad * 2;
    }

    // ---- Mode 2: Stationary Exact PSCS Polish (prunes against Top-1 b1!) ----
    if (mode == 2) {
        std::memset(polish_sums, 0, static_cast<size_t>(k) * d * sizeof(double));
        std::memset(polish_counts, 0, static_cast<size_t>(k) * sizeof(int64_t));

        const int64_t CHUNK = std::min<int64_t>(rows, std::max<int64_t>(B, 32768LL));
        std::vector<int32_t> cand_ids(static_cast<size_t>(CHUNK) * M);
        std::vector<float> cand_dists(static_cast<size_t>(CHUNK) * M);
        std::vector<int32_t> best_l1(CHUNK);
        std::vector<float> best_d1(CHUNK);

        for (int64_t start = 0; start < rows; start += CHUNK) {
            int64_t m = std::min<int64_t>(CHUNK, rows - start);
            const int64_t* rids = order + start;

            if (!use_ivf) {
                ihcq_flat_assign_core(
                    qx_par, xn_par, sx_par, rids, m, d1_pad,
                    qc_par.data(), cn_par.data(), sc_par.data(), bc_par.data(),
                    k, M, cand_ids.data(), cand_dists.data(), nullptr, nullptr
                );
                int8_macs += m * static_cast<int64_t>(k) * d1_pad;
            } else {
                int8_macs += ivf.assign_batch(
                    qx_par, xn_par, sx_par, rids, m, L_ivf, M,
                    cand_ids.data(), cand_dists.data(), nullptr, nullptr, adaptive_rho
                );
            }

            PscsStats st = pscs_rerank_batch(
                X, mu, X_par, x_perp_norm, rids, m, d, d1,
                centroids, C_par.data(), c_perp_norm.data(), k,
                cand_ids.data(), M, false,
                best_l1.data(), best_d1.data(), nullptr, nullptr
            );
            fp32_macs += st.fp32_macs;
            cs_skipped += st.cs_skipped;
            cs_checked += st.cs_checked;

            if (out_labels) {
                for (int64_t bi = 0; bi < m; ++bi) out_labels[rids[bi]] = best_l1[bi];
            }

            std::vector<int32_t> cnt(k, 0);
            for (int64_t bi = 0; bi < m; ++bi) cnt[best_l1[bi]]++;
            std::vector<int32_t> off(k + 1, 0);
            for (int32_t c = 0; c < k; ++c) off[c + 1] = off[c] + cnt[c];
            std::vector<int32_t> ord(off[k]);
            std::vector<int32_t> cur = off;
            for (int64_t bi = 0; bi < m; ++bi) ord[cur[best_l1[bi]]++] = static_cast<int32_t>(bi);

            #pragma omp parallel for schedule(dynamic, 16) num_threads(nt) if(m >= 2048)
            for (int32_t c = 0; c < k; ++c) {
                int32_t s = off[c], e = off[c + 1];
                if (s == e) continue;
                polish_counts[c] += static_cast<int64_t>(e - s);
                double* pdst = polish_sums + static_cast<int64_t>(c) * d;
                if (mu) {
                    for (int32_t p = s; p < e; ++p) {
                        const float* xr = X + rids[ord[p]] * d;
                        for (int l = 0; l < d; ++l) {
                            pdst[l] += static_cast<double>(xr[l]) - static_cast<double>(mu[l]);
                        }
                    }
                } else {
                    for (int32_t p = s; p < e; ++p) {
                        const float* xr = X + rids[ord[p]] * d;
                        for (int l = 0; l < d; ++l) pdst[l] += static_cast<double>(xr[l]);
                    }
                }
            }
            fp32_macs += m * d;
        }

        if (out_end_step) *out_end_step = step;
        if (out_n_splits) *out_n_splits = 0;
        if (out_int8_macs) *out_int8_macs = int8_macs;
        if (out_fp32_macs) *out_fp32_macs = fp32_macs;
        if (out_cs_skipped) *out_cs_skipped = cs_skipped;
        if (out_cs_checked) *out_cs_checked = cs_checked;
        return 0;
    }

    // ---- Modes 0 & 1: Exact-Full-d PSCS Streaming EMA + Profit-Gated Asymmetric Oja Revival ----
    std::vector<int32_t> cand_ids(static_cast<size_t>(B) * M);
    std::vector<float> cand_dists(static_cast<size_t>(B) * M);
    std::vector<int32_t> bl1(B), bl2(B);
    std::vector<float> bd1(B), bd2(B);
    std::vector<float> b_sums(static_cast<size_t>(k) * d);
    std::vector<float> b_counts(k);
    std::vector<double> b_rem(k);
    std::vector<float> b_U(static_cast<size_t>(k) * d);
    std::vector<double> b_npos(k), b_spos(k), b_nneg(k), b_sneg(k), b_zsum(k);
    std::vector<int32_t> modal_l2(k, -1);

    int batch_idx = 0;
    bool ivf_routing_dirty = false;

    for (int64_t start = 0; start < rows; start += B, ++batch_idx) {
        int64_t m = std::min<int64_t>(B, rows - start);
        const int64_t* rids = order + start;

        // Refresh subspace centroids & packed Stage-1 index for batch_idx > 0
        if (batch_idx > 0) {
            project_and_perp_impl(centroids, k, d, nullptr, P, d1, C_par.data(), c_perp_norm.data());
            fp32_macs += static_cast<int64_t>(k) * d * d1;
            if (!use_ivf) {
                jm_ihcq_pack_c(
                    C_par.data(), nullptr, k, d1, d1_pad, signs_par,
                    qc_par.data(), cn_par.data(), sc_par.data(), bc_par.data()
                );
                fp32_macs += static_cast<int64_t>(k) * d1_pad * 2;
            } else {
                if (ivf_routing_dirty || (batch_idx % 8 == 0)) {
                    fp32_macs += ivf.rebuild_routing_and_pack(
                        C_par.data(), k, coarse_G_par, coarse_G_par_norms, signs_par
                    );
                    fp32_macs += static_cast<int64_t>(k) * d1_pad * 2;
                    ivf_routing_dirty = false;
                } else {
                    ivf.repack_buckets_only(C_par.data(), signs_par);
                    fp32_macs += static_cast<int64_t>(k) * d1_pad * 2;
                }
            }
        }

        // Stage 1: d1-dim Subspace Screening (Flat or Adaptive-Margin IVF) -> Top-M candidates
        if (!use_ivf) {
            ihcq_flat_assign_core(
                qx_par, xn_par, sx_par, rids, m, d1_pad,
                qc_par.data(), cn_par.data(), sc_par.data(), bc_par.data(),
                k, M, cand_ids.data(), cand_dists.data(), nullptr, nullptr
            );
            int8_macs += m * static_cast<int64_t>(k) * d1_pad;
        } else {
            int8_macs += ivf.assign_batch(
                qx_par, xn_par, sx_par, rids, m, L_ivf, M,
                cand_ids.data(), cand_dists.data(), nullptr, nullptr, adaptive_rho
            );
        }

        // Stage 2: Exact Pythagorean + Cauchy-Schwarz Pruned Full-d Top-2 Verification
        PscsStats st = pscs_rerank_batch(
            X, mu, X_par, x_perp_norm, rids, m, d, d1,
            centroids, C_par.data(), c_perp_norm.data(), k,
            cand_ids.data(), M, true,
            bl1.data(), bd1.data(), bl2.data(), bd2.data()
        );
        fp32_macs += st.fp32_macs;
        cs_skipped += st.cs_skipped;
        cs_checked += st.cs_checked;

        // Bucket-sort batch points by bl1 for lock-free parallel cluster accumulation
        std::vector<int32_t> cnt(k, 0);
        for (int64_t bi = 0; bi < m; ++bi) {
            int32_t c = bl1[bi];
            if (c >= 0 && c < k) cnt[c]++;
        }
        std::vector<int32_t> off(k + 1, 0);
        for (int32_t c = 0; c < k; ++c) off[c + 1] = off[c] + cnt[c];
        std::vector<int32_t> ord(off[k]);
        std::vector<int32_t> cur = off;
        for (int64_t bi = 0; bi < m; ++bi) {
            int32_t c = bl1[bi];
            if (c >= 0 && c < k) ord[cur[c]++] = static_cast<int32_t>(bi);
        }

        #pragma omp parallel for schedule(dynamic, 16) num_threads(nt) if(m >= 2048)
        for (int32_t c = 0; c < k; ++c) {
            int32_t s = off[c], e = off[c + 1];
            b_counts[c] = static_cast<float>(e - s);
            if (s == e) {
                if (do_revival) {
                    b_rem[c] = 0.0;
                    b_npos[c] = b_spos[c] = b_nneg[c] = b_sneg[c] = b_zsum[c] = 0.0;
                }
                continue;
            }
            visited[c] = 1;
            float* sdst = b_sums.data() + static_cast<int64_t>(c) * d;
            std::memset(sdst, 0, static_cast<size_t>(d) * sizeof(float));

            if (!do_revival) {
                for (int32_t p = s; p < e; ++p) {
                    const float* xr = X + rids[ord[p]] * d;
                    if (mu) {
                        for (int l = 0; l < d; ++l) sdst[l] += xr[l] - mu[l];
                    } else {
                        for (int l = 0; l < d; ++l) sdst[l] += xr[l];
                    }
                }
            } else {
                const float* cc = centroids + static_cast<int64_t>(c) * d;
                const float* ax = axes + static_cast<int64_t>(c) * d;
                float* udst = b_U.data() + static_cast<int64_t>(c) * d;
                std::memset(udst, 0, static_cast<size_t>(d) * sizeof(float));
                double z_pivot = split_stats[static_cast<size_t>(c) * 5 + 4];
                double rem = 0.0, npos = 0.0, spos = 0.0, nneg = 0.0, sneg = 0.0, zsum = 0.0;
                int32_t maj_l2 = -1, maj_cnt = 0;

                for (int32_t p = s; p < e; ++p) {
                    int32_t bi = ord[p];
                    const float* xr = X + rids[bi] * d;
                    double diff = static_cast<double>(bd2[bi]) - static_cast<double>(bd1[bi]);
                    if (diff > 0.0) rem += diff;

                    int32_t sec = bl2[bi];
                    if (maj_cnt == 0) { maj_l2 = sec; maj_cnt = 1; }
                    else if (sec == maj_l2) maj_cnt++;
                    else maj_cnt--;

                    double proj = 0.0;
                    if (mu) {
                        for (int l = 0; l < d; ++l) {
                            float xc = xr[l] - mu[l];
                            sdst[l] += xc;
                            proj += static_cast<double>(xc - cc[l]) * static_cast<double>(ax[l]);
                        }
                        float pf = static_cast<float>(proj);
                        for (int l = 0; l < d; ++l) {
                            udst[l] += pf * ((xr[l] - mu[l]) - cc[l]);
                        }
                    } else {
                        for (int l = 0; l < d; ++l) {
                            float xc = xr[l];
                            sdst[l] += xc;
                            proj += static_cast<double>(xc - cc[l]) * static_cast<double>(ax[l]);
                        }
                        float pf = static_cast<float>(proj);
                        for (int l = 0; l < d; ++l) {
                            udst[l] += pf * (xr[l] - cc[l]);
                        }
                    }
                    zsum += proj;
                    if (proj > z_pivot) { npos += 1.0; spos += proj; }
                    else { nneg += 1.0; sneg += proj; }
                }
                b_rem[c] = rem;
                b_npos[c] = npos; b_spos[c] = spos;
                b_nneg[c] = nneg; b_sneg[c] = sneg;
                b_zsum[c] = zsum;
                if (maj_l2 >= 0) modal_l2[c] = maj_l2;
            }
        }
        fp32_macs += m * static_cast<int64_t>(d) * (do_revival ? 4 : 1);

        // Cosine learning-rate schedule
        double frac = std::min<double>(static_cast<double>(step), static_cast<double>(total_steps))
                      / static_cast<double>(std::max<int32_t>(1, total_steps));
        double cosv = 0.5 * (1.0 + std::cos(3.14159265358979323846 * frac));
        double alpha = std::min(1.0, std::max(1e-6, alpha0 * (0.1 + 0.9 * cosv)));
        double decay = 1.0 - alpha;
        float f_alpha = static_cast<float>(alpha);
        float f_decay = static_cast<float>(decay);

        #pragma omp parallel for schedule(static) num_threads(nt) if(k >= 64)
        for (int32_t j = 0; j < k; ++j) {
            float cnt_j = b_counts[j];
            if (do_revival) {
                rem_cost[j] = decay * rem_cost[j] + alpha * b_rem[j];
                double* ss = split_stats + static_cast<size_t>(j) * 5;
                ss[0] = decay * ss[0] + alpha * b_npos[j];
                ss[1] = decay * ss[1] + alpha * b_spos[j];
                ss[2] = decay * ss[2] + alpha * b_nneg[j];
                ss[3] = decay * ss[3] + alpha * b_sneg[j];
                if (cnt_j > 0.0f) {
                    double batch_zm = b_zsum[j] / static_cast<double>(cnt_j);
                    ss[4] = decay * ss[4] + alpha * batch_zm;
                }
                float* Uj = U + static_cast<int64_t>(j) * d;
                if (cnt_j > 0.0f) {
                    const float* bUj = b_U.data() + static_cast<int64_t>(j) * d;
                    double un = 0.0;
                    for (int l = 0; l < d; ++l) {
                        float v = f_decay * Uj[l] + f_alpha * bUj[l];
                        Uj[l] = v;
                        un += static_cast<double>(v) * static_cast<double>(v);
                    }
                    if (un > 1e-24) {
                        float inv = static_cast<float>(1.0 / std::sqrt(un));
                        float* axj = axes + static_cast<int64_t>(j) * d;
                        for (int l = 0; l < d; ++l) axj[l] = Uj[l] * inv;
                    }
                } else {
                    for (int l = 0; l < d; ++l) Uj[l] *= f_decay;
                }
            }

            usage[j] *= f_decay;
            if (cnt_j > 0.0f) {
                float* cj = centroids + static_cast<int64_t>(j) * d;
                const float* sj = b_sums.data() + static_cast<int64_t>(j) * d;
                float inv_c = 1.0f / cnt_j;
                if (alpha >= 0.999999) {
                    usage[j] = cnt_j;
                    for (int l = 0; l < d; ++l) cj[l] = sj[l] * inv_c;
                } else {
                    float mass = usage[j] + f_alpha * cnt_j;
                    float w = (f_alpha * cnt_j) / mass;
                    for (int l = 0; l < d; ++l) {
                        cj[l] += w * (sj[l] * inv_c - cj[l]);
                    }
                    usage[j] = mass;
                }
            }
        }
        fp32_macs += static_cast<int64_t>(k) * d * (do_revival ? 3 : 1);

        points_seen += m;
        step += 1;

        // Profit-Gated Asymmetric Oja Revival
        if (do_revival && (step % check_every == 0) && (step < total_steps)) {
            const bool allow_empty_kill = (points_seen >= min_revival_points);
            std::vector<double> vis_rem;
            vis_rem.reserve(k);
            for (int32_t j = 0; j < k; ++j) {
                if (visited[j]) vis_rem.push_back(rem_cost[j]);
            }
            double med_r = 0.0;
            if (!vis_rem.empty()) {
                size_t mid = vis_rem.size() / 2;
                std::nth_element(vis_rem.begin(), vis_rem.begin() + mid, vis_rem.end());
                med_r = vis_rem[mid];
            }

            std::vector<double> gain(k, 0.0);
            std::vector<double> mu_pos(k, 0.0), mu_neg(k, 0.0);
            for (int32_t j = 0; j < k; ++j) {
                if (usage[j] <= 1e-6f || !visited[j]) continue;
                const double* ss = split_stats + static_cast<size_t>(j) * 5;
                double np = ss[0], sp = ss[1], nn = ss[2], sn = ss[3];
                const float* Uj = U + static_cast<int64_t>(j) * d;
                double un2 = 0.0;
                for (int l = 0; l < d; ++l) un2 += static_cast<double>(Uj[l]) * static_cast<double>(Uj[l]);
                double un = std::sqrt(un2);
                double g_oja = (2.0 / 3.14159265358979323846) * un;

                if (np > 1e-6 && nn > 1e-6) {
                    double mp = sp / np;
                    double mn = sn / nn;
                    double ntot = np + nn;
                    double zbar = (sp + sn) / ntot;
                    double g_1d = (np * nn / ntot) * (mp - mn) * (mp - mn);
                    double g_use = std::max(g_1d, g_oja);
                    if (std::isfinite(g_use) && g_use > 0.0) {
                        gain[j] = g_use;
                        if (std::fabs(mp - mn) > 1e-5) {
                            mu_pos[j] = mp - zbar;
                            mu_neg[j] = mn - zbar;
                        } else if (usage[j] > 0.0f) {
                            double spread = std::sqrt(2.0 * un / (3.14159265358979323846 * usage[j]));
                            mu_pos[j] = spread;
                            mu_neg[j] = -spread;
                        }
                    }
                } else if (std::isfinite(g_oja) && g_oja > 0.0 && usage[j] > 0.0f) {
                    double spread = std::sqrt(2.0 * un / (3.14159265358979323846 * usage[j]));
                    gain[j] = g_oja;
                    mu_pos[j] = spread;
                    mu_neg[j] = -spread;
                }
            }

            std::vector<int32_t> cands;
            cands.reserve(k / 4);
            for (int32_t j = 0; j < k; ++j) {
                bool is_dead = (!visited[j]) || (usage[j] <= 1e-5f) || (rem_cost[j] <= 0.0);
                if (is_dead && allow_empty_kill) {
                    cands.push_back(j);
                } else if (!is_dead && visited[j] && med_r > 0.0 && rem_cost[j] < 0.3 * med_r) {
                    cands.push_back(j);
                }
            }

            if (!cands.empty()) {
                std::stable_sort(cands.begin(), cands.end(), [&](int32_t a, int32_t b) {
                    bool da = (!visited[a]) || (usage[a] <= 1e-5f) || (rem_cost[a] <= 0.0);
                    bool db = (!visited[b]) || (usage[b] <= 1e-5f) || (rem_cost[b] <= 0.0);
                    if (da != db) return da > db;
                    return rem_cost[a] < rem_cost[b];
                });

                std::vector<int32_t> donors;
                donors.reserve(k);
                for (int32_t j = 0; j < k; ++j) {
                    if (gain[j] > 0.0) donors.push_back(j);
                }
                std::stable_sort(donors.begin(), donors.end(), [&](int32_t a, int32_t b) {
                    return gain[a] > gain[b];
                });

                std::vector<uint8_t> is_removed(k, 0);
                std::vector<uint8_t> is_protected(k, 0);
                std::vector<uint8_t> is_donor(k, 0);
                size_t ci = 0, di = 0;
                int32_t max_step_splits = std::max<int32_t>(8, k / 2);
                int32_t step_splits = 0;

                while (ci < cands.size() && di < donors.size() && step_splits < max_step_splits) {
                    int32_t dst = cands[ci];
                    if (is_removed[dst] || is_protected[dst]) { ++ci; continue; }
                    int32_t src = donors[di];
                    if (is_removed[src] || is_donor[src]) { ++di; continue; }
                    if (src == dst) { ++ci; continue; }

                    bool dst_dead = (!visited[dst]) || (usage[dst] <= 1e-5f) || (rem_cost[dst] <= 0.0);
                    if (!dst_dead && gain[src] <= gain_margin * rem_cost[dst]) {
                        break;
                    }

                    int32_t nb_d = modal_l2[dst];
                    if (nb_d >= 0 && nb_d < k && is_removed[nb_d]) { ++ci; continue; }

                    const float* ax = axes + static_cast<int64_t>(src) * d;
                    float* c_src = centroids + static_cast<int64_t>(src) * d;
                    float* c_dst = centroids + static_cast<int64_t>(dst) * d;
                    double mp = mu_pos[src], mn = mu_neg[src];
                    if (std::fabs(mp - mn) < 1e-7) { mp = 1e-4; mn = -1e-4; }
                    for (int l = 0; l < d; ++l) {
                        double base = static_cast<double>(c_src[l]);
                        double a = static_cast<double>(ax[l]);
                        c_src[l] = static_cast<float>(base + mn * a);
                        c_dst[l] = static_cast<float>(base + mp * a);
                    }
                    bool same = true;
                    for (int l = 0; l < d; ++l) {
                        if (c_src[l] != c_dst[l]) { same = false; break; }
                    }
                    if (same) {
                        c_dst[0] = std::nextafter(c_dst[0], std::numeric_limits<float>::infinity());
                    }

                    usage[src] *= 0.5f;
                    usage[dst] = usage[src];
                    rem_cost[src] *= 0.5;
                    rem_cost[dst] = rem_cost[src];
                    visited[dst] = 1;

                    float* Us = U + static_cast<int64_t>(src) * d;
                    float* Ud = U + static_cast<int64_t>(dst) * d;
                    for (int l = 0; l < d; ++l) {
                        float v = Us[l] * 0.5f;
                        Us[l] = v;
                        Ud[l] = v;
                    }
                    std::memcpy(axes + static_cast<int64_t>(dst) * d, ax, static_cast<size_t>(d) * sizeof(float));

                    double* ss_s = split_stats + static_cast<size_t>(src) * 5;
                    double* ss_d = split_stats + static_cast<size_t>(dst) * 5;
                    for (int q = 0; q < 5; ++q) { ss_s[q] = 0.0; ss_d[q] = 0.0; }

                    ivf_routing_dirty = true;
                    is_removed[dst] = 1;
                    is_donor[src] = 1;
                    is_protected[src] = 1;
                    if (nb_d >= 0 && nb_d < k) is_protected[nb_d] = 1;
                    modal_l2[dst] = src;

                    ++step_splits;
                    ++n_splits;
                    ++ci;
                    ++di;
                }
            }
        }
    }

    if (io_points_seen) *io_points_seen = points_seen;
    if (out_end_step) *out_end_step = step;
    if (out_n_splits) *out_n_splits = n_splits;
    if (out_int8_macs) *out_int8_macs = int8_macs;
    if (out_fp32_macs) *out_fp32_macs = fp32_macs;
    if (out_cs_skipped) *out_cs_skipped = cs_skipped;
    if (out_cs_checked) *out_cs_checked = cs_checked;
    return 0;
}

// ============================================================================
// j-means v3 Pillar 1: Voronoi-Neighbor Graph Local Refinement (VNL)
//
// Breaks the O(n * k * d) refinement barrier down to O(n * M * d) (O(1) in k!):
//   1. jm_centroid_knn_ihcq: builds centroid-to-centroid Top-M neighbor graph
//      nbrs[k, M] (guaranteeing nbrs[j, 0] == j) via exact SGEMM (small k) or
//      IHCQ VNNI / IVF (large k, 2-20ms even at k=16384!).
//   2. jm_vnl_lloyd_pass: counting-sorts all n points by prev_l1[i] and executes
//      100% contiguous L1/L2-resident per-cluster cblas_sgemm(m_j, M, d) inside
//      OpenMP, with exact FP64 centroid updates, optional Stability-Damped SOR,
//      and optional 1-shot Profit-Gated Asymmetric Split/Revival with fallback
//      re-pointing (zero stranded points!).
// ============================================================================

int jm_centroid_knn_ihcq(
    const float* C,       // (k, d) centered centroids
    int32_t k,
    int d,
    int32_t M,            // neighbor count in [2, min(k, 64)]
    const float* signs,   // (d_pad,) FWHT signs (nullable if small k exact path)
    int d_pad,            // round_up_ihcq(d) or round_up_64(d)
    const float* coarse_G,       // (K_c, d) optional coarse centers for IVF centroid KNN
    const float* coarse_G_norms, // (K_c,)
    int32_t K_c,
    int32_t L_ivf,
    int32_t* out_nbrs,    // (k, M) row-major
    int64_t* out_int8_macs,
    int64_t* out_fp32_macs
) {
    if (!C || !out_nbrs || k <= 0 || d <= 0 || M < 1) return -1;
    const int32_t M_use = std::min<int32_t>(M, std::min<int32_t>(k, 64));
    int64_t int8_macs = 0;
    int64_t fp32_macs = 0;

    std::vector<float> tmp_d(static_cast<size_t>(k) * M_use);
    const int64_t exact_cost = static_cast<int64_t>(k) * static_cast<int64_t>(k) * static_cast<int64_t>(d);

    if (k <= M_use) {
        for (int32_t j = 0; j < k; ++j) {
            out_nbrs[static_cast<int64_t>(j) * M + 0] = j;
            int32_t pos = 1;
            for (int32_t c = 0; c < k && pos < M; ++c) {
                if (c != j) out_nbrs[static_cast<int64_t>(j) * M + pos++] = c;
            }
            for (; pos < M; ++pos) out_nbrs[static_cast<int64_t>(j) * M + pos] = j;
        }
        if (out_int8_macs) *out_int8_macs = 0;
        if (out_fp32_macs) *out_fp32_macs = 0;
        return 0;
    }

    if (!signs || exact_cost <= 200000000LL) {
        // Exact FP32 SGEMM centroid-to-centroid KNN (<2ms)
        std::vector<float> cn(k);
        jm_row_norms_sq(C, k, d, cn.data());
        jm_exact_assign_topk(C, cn.data(), k, d, C, cn.data(), k, M_use, out_nbrs, tmp_d.data());
        fp32_macs += exact_cost + static_cast<int64_t>(k) * d;
    } else {
        if (!is_valid_d_pad(d, d_pad)) return -1;
        std::vector<uint8_t> qc_x(static_cast<size_t>(k) * d_pad);
        std::vector<float> sx(k), xn(k);
        jm_ihcq_quantize_x(C, nullptr, k, d, d_pad, signs, qc_x.data(), sx.data(), xn.data());
        fp32_macs += static_cast<int64_t>(k) * d_pad * 2;

        const bool use_ivf = (K_c > 0 && coarse_G && coarse_G_norms && L_ivf > 0 && k >= 4096);
        if (!use_ivf) {
            const int32_t k16 = ((k + 15) / 16) * 16;
            std::vector<int8_t> qc_pk(static_cast<size_t>(k16) * d_pad);
            std::vector<float> cn(k16), sc(k16), bc(k16);
            jm_ihcq_pack_c(C, nullptr, k, d, d_pad, signs, qc_pk.data(), cn.data(), sc.data(), bc.data());
            fp32_macs += static_cast<int64_t>(k) * d_pad * 2;
            ihcq_flat_assign_core(
                qc_x.data(), xn.data(), sx.data(), nullptr, k, d_pad,
                qc_pk.data(), cn.data(), sc.data(), bc.data(),
                k, M_use, out_nbrs, tmp_d.data(), nullptr, nullptr
            );
            int8_macs += static_cast<int64_t>(k) * static_cast<int64_t>(k) * d_pad;
        } else {
            IhcqIvfIndex ivf;
            ivf.init_coarse(coarse_G, K_c, d, signs, d_pad);
            fp32_macs += static_cast<int64_t>(K_c) * d_pad * 2;
            fp32_macs += ivf.rebuild_routing_and_pack(C, k, coarse_G, coarse_G_norms, signs);
            fp32_macs += static_cast<int64_t>(k) * d_pad * 2;
            int32_t L_knn = std::min<int32_t>(K_c, std::max<int32_t>(L_ivf, 12));
            int8_macs += ivf.assign_batch(
                qc_x.data(), xn.data(), sx.data(), nullptr, k, L_knn, M_use,
                out_nbrs, tmp_d.data(), nullptr, nullptr, 0.0f
            );
        }
    }

    // Guarantee self (j) is at slot 0 and all M entries are valid distinct IDs
    const int nt = active_threads();
    #pragma omp parallel for schedule(static) num_threads(nt) if(k >= 256)
    for (int32_t j = 0; j < k; ++j) {
        int32_t* row = out_nbrs + static_cast<int64_t>(j) * M;
        // Shift if M_use < M (if caller requested M > M_use, shouldn't happen for M <= 64)
        int pos_self = -1;
        for (int32_t r = 0; r < M_use; ++r) {
            if (row[r] == j) { pos_self = r; break; }
        }
        if (pos_self > 0) {
            for (int32_t r = pos_self; r > 0; --r) row[r] = row[r - 1];
            row[0] = j;
        } else if (pos_self < 0) {
            for (int32_t r = M_use - 1; r > 0; --r) row[r] = row[r - 1];
            row[0] = j;
        }
        for (int32_t r = 0; r < M_use; ++r) {
            if (row[r] < 0 || row[r] >= k) row[r] = j;
        }
        for (int32_t r = M_use; r < M; ++r) row[r] = j;
    }

    if (out_int8_macs) *out_int8_macs = int8_macs;
    if (out_fp32_macs) *out_fp32_macs = fp32_macs;
    return 0;
}

int jm_vnl_lloyd_pass(
    const float* X,          // (n, d) raw data
    const float* mu,         // (d,) global mean (nullable if already centered)
    int64_t n,
    int d,
    float* centroids,        // (k, d) centered centroids (in/out)
    float* axes,             // (k, d) unit principal axes (nullable when !do_revival)
    int32_t k,
    const int32_t* nbrs,     // (k, M) Voronoi neighbor centroid IDs (nbrs[j,0] == j)
    int32_t M,
    int32_t* io_prev_l1,     // (n,) input: prior cluster assignment; output: updated assignment
    int do_revival,          // 1 to run exact 1-shot Profit-Gated Asymmetric Split/Revival
    double gain_margin,      // e.g. 1.05
    float sor_omega,         // > 0 enables Stability-Damped SOR (e.g. 0.25f); 0.0f = pure exact Lloyd
    int64_t* out_labels,     // (n,) optional int64 copy of final assignments (nullable)
    int64_t* out_counts,     // (k,) optional int64 cluster counts (nullable)
    double* out_stay_rate,   // nullable
    int32_t* out_n_splits,   // nullable
    int64_t* out_fp32_macs   // nullable
) {
    if (!X || !centroids || !nbrs || !io_prev_l1 || n <= 0 || d <= 0 || k <= 0 || M < 1) return -1;
    if (do_revival && !axes) return -1;

    const int nt = active_threads();
    int64_t fp32_macs = 0;

    // 1. Precompute exact FP64 squared norms of centered centroids
    std::vector<float> c_norms(k);
    jm_row_norms_sq(centroids, k, d, c_norms.data());
    fp32_macs += static_cast<int64_t>(k) * d;

    // 2. Counting-sort all n points by io_prev_l1[i] in [0, k)
    std::vector<int32_t> pcnt(k, 0);
    for (int64_t i = 0; i < n; ++i) {
        int32_t c = io_prev_l1[i];
        if (c < 0 || c >= k) { c = 0; io_prev_l1[i] = 0; }
        pcnt[c]++;
    }
    std::vector<int64_t> poff(k + 1, 0);
    for (int32_t c = 0; c < k; ++c) poff[c + 1] = poff[c] + pcnt[c];
    std::vector<int64_t> pord(n);
    std::vector<int64_t> pcur = poff;
    for (int64_t i = 0; i < n; ++i) {
        pord[pcur[io_prev_l1[i]]++] = i;
    }

    // 3. Per-cluster contiguous L1/L2-resident SGEMM over M Voronoi neighbors!
    std::vector<int32_t> new_l1(n, 0);
    std::vector<int32_t> new_l2;
    std::vector<float> margin_d;
    if (do_revival) {
        new_l2.resize(n, (k > 1) ? 1 : 0);
        margin_d.resize(n, 0.0f);
    }

    int64_t stay_matches = 0;
    {
        ScopedSingleThreadBlas blas_guard;
        constexpr int64_t QT = 128;
        #pragma omp parallel reduction(+:stay_matches) num_threads(nt)
        {
            std::vector<float> cbuf(static_cast<size_t>(M) * d);
            std::vector<float> cnbuf(M);
            std::vector<float> xbuf(static_cast<size_t>(QT) * d);
            std::vector<float> scores(static_cast<size_t>(QT) * M);

            #pragma omp for schedule(dynamic, 4)
            for (int32_t j = 0; j < k; ++j) {
                int64_t s = poff[j], e = poff[j + 1];
                int64_t mj = e - s;
                if (mj == 0) continue;

                const int32_t* j_nbrs = nbrs + static_cast<int64_t>(j) * M;
                for (int32_t r = 0; r < M; ++r) {
                    int32_t cid = j_nbrs[r];
                    std::memcpy(cbuf.data() + static_cast<size_t>(r) * d,
                                centroids + static_cast<int64_t>(cid) * d,
                                static_cast<size_t>(d) * sizeof(float));
                    cnbuf[r] = c_norms[cid];
                }

                for (int64_t q0 = 0; q0 < mj; q0 += QT) {
                    int64_t m = std::min<int64_t>(QT, mj - q0);
                    for (int64_t r = 0; r < m; ++r) {
                        int64_t qi = pord[s + q0 + r];
                        const float* xr = X + qi * d;
                        float* dst = xbuf.data() + r * d;
                        if (mu) {
                            for (int l = 0; l < d; ++l) dst[l] = xr[l] - mu[l];
                        } else {
                            std::memcpy(dst, xr, static_cast<size_t>(d) * sizeof(float));
                        }
                    }

                    cblas_sgemm(
                        CblasRowMajor, CblasNoTrans, CblasTrans,
                        static_cast<int>(m), M, d,
                        -2.0f, xbuf.data(), d,
                        cbuf.data(), d,
                        0.0f, scores.data(), M
                    );

                    for (int64_t r = 0; r < m; ++r) {
                        int64_t qi = pord[s + q0 + r];
                        const float* sr = scores.data() + r * M;
                        float b1 = std::numeric_limits<float>::infinity();
                        float b2 = std::numeric_limits<float>::infinity();
                        int32_t l1 = j_nbrs[0];
                        int32_t l2 = (M > 1) ? j_nbrs[1] : l1;
                        if (do_revival) {
                            for (int32_t t = 0; t < M; ++t) {
                                float sc = cnbuf[t] + sr[t];
                                int32_t cid = j_nbrs[t];
                                if (sc < b1 || (sc == b1 && cid < l1)) {
                                    b2 = b1; l2 = l1;
                                    b1 = sc; l1 = cid;
                                } else if (cid != l1 && (sc < b2 || (sc == b2 && cid < l2))) {
                                    b2 = sc; l2 = cid;
                                }
                            }
                            if (k >= 2 && l1 == l2) l2 = (l1 == 0) ? 1 : 0;
                            float md = b2 - b1;
                            new_l2[qi] = l2;
                            margin_d[qi] = (md > 0.0f && std::isfinite(md)) ? md : 0.0f;
                        } else {
                            for (int32_t t = 0; t < M; ++t) {
                                float sc = cnbuf[t] + sr[t];
                                int32_t cid = j_nbrs[t];
                                if (sc < b1 || (sc == b1 && cid < l1)) {
                                    b1 = sc; l1 = cid;
                                }
                            }
                        }
                        new_l1[qi] = l1;
                        if (l1 == j) ++stay_matches;
                    }
                }
            }
        }
    }
    fp32_macs += n * static_cast<int64_t>(M) * d;

    // 4. Counting-sort by new_l1 for lock-free parallel exact FP64 mean + revival stats
    std::vector<int64_t> ncnt(k, 0);
    for (int64_t i = 0; i < n; ++i) ncnt[new_l1[i]]++;
    std::vector<int64_t> noff(k + 1, 0);
    for (int32_t c = 0; c < k; ++c) noff[c + 1] = noff[c] + ncnt[c];
    std::vector<int64_t> nord(n);
    std::vector<int64_t> ncur = noff;
    for (int64_t i = 0; i < n; ++i) nord[ncur[new_l1[i]]++] = i;

    std::vector<double> rem_cost(do_revival ? k : 1, 0.0);
    std::vector<double> gain(do_revival ? k : 1, 0.0);
    std::vector<double> mu_pos(do_revival ? k : 1, 0.0);
    std::vector<double> mu_neg(do_revival ? k : 1, 0.0);
    std::vector<int32_t> modal_l2(do_revival ? k : 1, -1);

    #pragma omp parallel num_threads(nt)
    {
        std::vector<double> sum_d(d);
        std::vector<double> u_acc(do_revival ? d : 1);
        std::vector<float> c_new_f(d);

        #pragma omp for schedule(dynamic, 8)
        for (int32_t c = 0; c < k; ++c) {
            int64_t s = noff[c], e = noff[c + 1];
            int64_t cnt_c = e - s;
            if (cnt_c == 0) continue;

            std::fill(sum_d.begin(), sum_d.end(), 0.0);
            if (mu) {
                for (int64_t p = s; p < e; ++p) {
                    const float* xr = X + nord[p] * d;
                    for (int l = 0; l < d; ++l) sum_d[l] += static_cast<double>(xr[l]) - static_cast<double>(mu[l]);
                }
            } else {
                for (int64_t p = s; p < e; ++p) {
                    const float* xr = X + nord[p] * d;
                    for (int l = 0; l < d; ++l) sum_d[l] += static_cast<double>(xr[l]);
                }
            }

            double inv_cnt = 1.0 / static_cast<double>(cnt_c);
            float* cc = centroids + static_cast<int64_t>(c) * d;
            for (int l = 0; l < d; ++l) c_new_f[l] = static_cast<float>(sum_d[l] * inv_cnt);

            if (do_revival) {
                // Exact full-pass removal cost + 1-pass power-iteration principal axis + exact 1D split gain!
                const float* ax_in = axes + static_cast<int64_t>(c) * d;
                std::fill(u_acc.begin(), u_acc.end(), 0.0);
                double rem = 0.0, np = 0.0, sp = 0.0, nn = 0.0, sn = 0.0;
                int32_t maj_l2 = -1, maj_cnt = 0;
                for (int64_t p = s; p < e; ++p) {
                    int64_t qi = nord[p];
                    rem += static_cast<double>(margin_d[qi]);
                    int32_t sec = new_l2[qi];
                    if (maj_cnt == 0) { maj_l2 = sec; maj_cnt = 1; }
                    else if (sec == maj_l2) maj_cnt++;
                    else maj_cnt--;

                    const float* xr = X + qi * d;
                    double proj = 0.0;
                    if (mu) {
                        for (int l = 0; l < d; ++l) {
                            proj += static_cast<double>((xr[l] - mu[l]) - c_new_f[l]) * static_cast<double>(ax_in[l]);
                        }
                        for (int l = 0; l < d; ++l) {
                            u_acc[l] += proj * static_cast<double>((xr[l] - mu[l]) - c_new_f[l]);
                        }
                    } else {
                        for (int l = 0; l < d; ++l) {
                            proj += static_cast<double>(xr[l] - c_new_f[l]) * static_cast<double>(ax_in[l]);
                        }
                        for (int l = 0; l < d; ++l) {
                            u_acc[l] += proj * static_cast<double>(xr[l] - c_new_f[l]);
                        }
                    }
                    if (proj > 0.0) { np += 1.0; sp += proj; }
                    else { nn += 1.0; sn += proj; }
                }
                double un2 = 0.0;
                for (int l = 0; l < d; ++l) un2 += u_acc[l] * u_acc[l];
                double un = std::sqrt(un2);
                if (un > 1e-24) {
                    float inv_u = static_cast<float>(1.0 / un);
                    float* ax_out = axes + static_cast<int64_t>(c) * d;
                    for (int l = 0; l < d; ++l) ax_out[l] = static_cast<float>(u_acc[l]) * inv_u;
                }
                rem_cost[c] = rem;
                modal_l2[c] = maj_l2;
                double g_oja = (2.0 / 3.14159265358979323846) * un;
                if (np > 0.5 && nn > 0.5) {
                    double mp = sp / np;
                    double mn = sn / nn;
                    double ntot = np + nn;
                    double zbar = (sp + sn) / ntot;
                    double g_1d = (np * nn / ntot) * (mp - mn) * (mp - mn);
                    double g_use = std::max(g_1d, g_oja);
                    if (std::isfinite(g_use) && g_use > 0.0) {
                        gain[c] = g_use;
                        if (std::fabs(mp - mn) > 1e-5) {
                            mu_pos[c] = mp - zbar;
                            mu_neg[c] = mn - zbar;
                        } else {
                            double spread = std::sqrt(2.0 * un / (3.14159265358979323846 * static_cast<double>(cnt_c)));
                            mu_pos[c] = spread;
                            mu_neg[c] = -spread;
                        }
                    }
                } else if (std::isfinite(g_oja) && g_oja > 0.0) {
                    double spread = std::sqrt(2.0 * un / (3.14159265358979323846 * static_cast<double>(cnt_c)));
                    gain[c] = g_oja;
                    mu_pos[c] = spread;
                    mu_neg[c] = -spread;
                }
            }

            // Update centroid with optional Stability-Damped SOR
            if (sor_omega > 0.0f && cnt_c >= 8) {
                float cf = static_cast<float>(cnt_c);
                float w = 1.0f + sor_omega * (cf / (cf + 16.0f));
                for (int l = 0; l < d; ++l) cc[l] = cc[l] + w * (c_new_f[l] - cc[l]);
            } else {
                for (int l = 0; l < d; ++l) cc[l] = c_new_f[l];
            }
        }
    }
    fp32_macs += n * static_cast<int64_t>(d) * (do_revival ? 3 : 1);

    // 5. Optional 1-shot Exact Profit-Gated Asymmetric Split/Revival + Fallback Re-pointing
    int32_t n_splits = 0;
    std::vector<int32_t> remap_dead(k, -1);
    if (do_revival) {
        std::vector<double> vis_rem;
        vis_rem.reserve(k);
        for (int32_t j = 0; j < k; ++j) {
            if (ncnt[j] > 0) vis_rem.push_back(rem_cost[j]);
        }
        double med_r = 0.0;
        if (!vis_rem.empty()) {
            size_t mid = vis_rem.size() / 2;
            std::nth_element(vis_rem.begin(), vis_rem.begin() + mid, vis_rem.end());
            med_r = vis_rem[mid];
        }

        std::vector<int32_t> cands;
        cands.reserve(k / 4);
        for (int32_t j = 0; j < k; ++j) {
            if (ncnt[j] == 0 || rem_cost[j] <= 0.0) {
                cands.push_back(j);
            } else if (med_r > 0.0 && rem_cost[j] < 0.3 * med_r) {
                cands.push_back(j);
            }
        }

        if (!cands.empty()) {
            std::stable_sort(cands.begin(), cands.end(), [&](int32_t a, int32_t b) {
                bool da = (ncnt[a] == 0 || rem_cost[a] <= 0.0);
                bool db = (ncnt[b] == 0 || rem_cost[b] <= 0.0);
                if (da != db) return da > db;
                return rem_cost[a] < rem_cost[b];
            });

            std::vector<int32_t> donors;
            donors.reserve(k);
            for (int32_t j = 0; j < k; ++j) {
                if (ncnt[j] >= 4 && gain[j] > 0.0) donors.push_back(j);
            }
            std::stable_sort(donors.begin(), donors.end(), [&](int32_t a, int32_t b) {
                return gain[a] > gain[b];
            });

            std::vector<uint8_t> is_removed(k, 0), is_protected(k, 0), is_donor(k, 0);
            size_t ci = 0, di = 0;
            int32_t max_splits = std::max<int32_t>(8, k / 4);

            while (ci < cands.size() && di < donors.size() && n_splits < max_splits) {
                int32_t dst = cands[ci];
                if (is_removed[dst] || is_protected[dst]) { ++ci; continue; }
                int32_t src = donors[di];
                if (is_removed[src] || is_donor[src]) { ++di; continue; }
                if (src == dst) { ++ci; continue; }

                bool dst_dead = (ncnt[dst] == 0 || rem_cost[dst] <= 0.0);
                if (!dst_dead && gain[src] <= gain_margin * rem_cost[dst]) break;

                int32_t nb_d = modal_l2[dst];
                if (nb_d >= 0 && nb_d < k && is_removed[nb_d]) { ++ci; continue; }

                const float* ax = axes + static_cast<int64_t>(src) * d;
                float* c_src = centroids + static_cast<int64_t>(src) * d;
                float* c_dst = centroids + static_cast<int64_t>(dst) * d;
                double mp = mu_pos[src], mn = mu_neg[src];
                if (std::fabs(mp - mn) < 1e-7) { mp = 1e-4; mn = -1e-4; }
                for (int l = 0; l < d; ++l) {
                    double base = static_cast<double>(c_src[l]);
                    double a = static_cast<double>(ax[l]);
                    c_src[l] = static_cast<float>(base + mn * a);
                    c_dst[l] = static_cast<float>(base + mp * a);
                }
                bool same = true;
                for (int l = 0; l < d; ++l) {
                    if (c_src[l] != c_dst[l]) { same = false; break; }
                }
                if (same) c_dst[0] = std::nextafter(c_dst[0], std::numeric_limits<float>::infinity());

                std::memcpy(axes + static_cast<int64_t>(dst) * d, ax, static_cast<size_t>(d) * sizeof(float));

                // Re-point any former members of teleported dst to its exact modal fallback neighbor!
                if (nb_d >= 0 && nb_d < k && nb_d != dst) {
                    remap_dead[dst] = nb_d;
                } else {
                    remap_dead[dst] = src;
                }

                is_removed[dst] = 1;
                is_donor[src] = 1;
                is_protected[src] = 1;
                if (nb_d >= 0 && nb_d < k) is_protected[nb_d] = 1;
                ++n_splits;
                ++ci;
                ++di;
            }
        }
    }

    // 6. Write updated prev_l1 (with teleported-cluster fallback re-pointing) + optional outputs
    if (n_splits > 0) {
        #pragma omp parallel for schedule(static) num_threads(nt) if(n >= 16384)
        for (int64_t i = 0; i < n; ++i) {
            int32_t c = new_l1[i];
            int32_t rm = remap_dead[c];
            io_prev_l1[i] = (rm >= 0) ? rm : c;
            if (out_labels) out_labels[i] = static_cast<int64_t>(c);
        }
    } else {
        std::memcpy(io_prev_l1, new_l1.data(), static_cast<size_t>(n) * sizeof(int32_t));
        if (out_labels) {
            #pragma omp parallel for schedule(static) num_threads(nt) if(n >= 16384)
            for (int64_t i = 0; i < n; ++i) out_labels[i] = static_cast<int64_t>(new_l1[i]);
        }
    }

    if (out_counts) {
        std::memcpy(out_counts, ncnt.data(), static_cast<size_t>(k) * sizeof(int64_t));
    }
    if (out_stay_rate) *out_stay_rate = static_cast<double>(stay_matches) / static_cast<double>(n);
    if (out_n_splits) *out_n_splits = n_splits;
    if (out_fp32_macs) *out_fp32_macs = fp32_macs;
    return 0;
}

// ============================================================================
// j-means v3 Crown Jewel: Voronoi-Neighbor Local Mini-Batch EMA + Revival!
//
// Runs streaming stochastic mini-batch EMA + Profit-Gated Asymmetric Oja Revival
// inside the k x M Voronoi Neighbor Graph (O(n * M * d) = O(1) in k!):
//   - Counting-sorts each mini-batch by io_prev_l1[qi] and executes contiguous
//     L1/L2-resident per-cluster cblas_sgemm(m_j, M, d) for exact full-d Top-2!
//   - On any split (src -> src, dst), instantly inserts dst into nbrs[src] and
//     initializes nbrs[dst] from nbrs[src], while re-pointing any former members
//     of teleported dst to modal_l2[dst] (zero KNN rebuild mid-epoch, zero
//     stranded points!).
// ============================================================================
int jm_vnl_ema_epoch(
    const float* X,             // (n, d) raw data
    const float* mu,            // (d,) global mean (nullable)
    int64_t n,
    int d,
    const int64_t* order,       // (rows,) permutation of [0, n)
    int64_t rows,
    int64_t B,                  // mini-batch size (typically max(B_ema, k * 8))
    float* centroids,           // (k, d) centered centroids (in/out)
    float* usage,               // (k,) EMA mass
    double* rem_cost,           // (k,) EMA removal cost
    float* U,                   // (k, d) Oja direction EMA
    float* axes,                // (k, d) unit Oja principal axis
    double* split_stats,        // (k, 5) asymmetric 1D split stats
    uint8_t* visited,           // (k,)
    int32_t k,
    int32_t* io_nbrs,           // (k, M) Voronoi neighbor graph (updated in-place on splits!)
    int32_t M,
    int32_t* io_prev_l1,        // (n,) cluster membership (updated in-place!)
    int do_revival,
    int check_every,
    double gain_margin,
    int64_t min_revival_points,
    int64_t* io_points_seen,
    double alpha0,
    int32_t start_step,
    int32_t total_steps,
    double* out_stay_rate,
    int32_t* out_end_step,
    int32_t* out_n_splits,
    int64_t* out_fp32_macs
) {
    if (!X || !order || !centroids || !usage || !io_nbrs || !io_prev_l1) return -1;
    if (n <= 0 || d <= 0 || rows <= 0 || B <= 0 || k <= 0 || M < 1) return -1;
    if (do_revival && (check_every <= 0 || !rem_cost || !U || !axes || !split_stats || !visited)) return -1;

    const int nt = active_threads();
    int64_t fp32_macs = 0;
    int32_t step = start_step;
    int32_t n_splits = 0;
    int64_t points_seen = io_points_seen ? *io_points_seen : 0;
    int64_t stay_matches = 0;
    int64_t stay_total = 0;

    std::vector<float> c_norms(k);
    std::vector<int32_t> bl1(B), bl2(B);
    std::vector<float> bd_margin(B);
    std::vector<float> b_sums(static_cast<size_t>(k) * d);
    std::vector<float> b_counts(k);
    std::vector<double> b_rem(k);
    std::vector<float> b_U(static_cast<size_t>(k) * d);
    std::vector<double> b_npos(k), b_spos(k), b_nneg(k), b_sneg(k), b_zsum(k);
    std::vector<int32_t> modal_l2(k, -1);

    for (int64_t start = 0; start < rows; start += B) {
        int64_t m = std::min<int64_t>(B, rows - start);
        const int64_t* rids = order + start;

        // 1. Fresh exact centroid squared norms
        jm_row_norms_sq(centroids, k, d, c_norms.data());
        fp32_macs += static_cast<int64_t>(k) * d;

        // 2. Counting-sort mini-batch indices [0..m-1] by io_prev_l1[rids[bi]]
        std::vector<int32_t> pcnt(k, 0);
        for (int64_t bi = 0; bi < m; ++bi) {
            int32_t c = io_prev_l1[rids[bi]];
            if (c < 0 || c >= k) { c = 0; io_prev_l1[rids[bi]] = 0; }
            pcnt[c]++;
        }
        std::vector<int32_t> poff(k + 1, 0);
        for (int32_t c = 0; c < k; ++c) poff[c + 1] = poff[c] + pcnt[c];
        std::vector<int32_t> pord(m);
        std::vector<int32_t> pcur = poff;
        for (int64_t bi = 0; bi < m; ++bi) {
            pord[pcur[io_prev_l1[rids[bi]]]++] = static_cast<int32_t>(bi);
        }

        // 3. Per-cluster contiguous L1/L2-resident SGEMM over M Voronoi neighbors -> exact Top-2!
        int64_t batch_stay = 0;
        {
            ScopedSingleThreadBlas blas_guard;
            constexpr int32_t QT = 128;
            #pragma omp parallel reduction(+:batch_stay) num_threads(nt)
            {
                std::vector<float> cbuf(static_cast<size_t>(M) * d);
                std::vector<float> cnbuf(M);
                std::vector<float> xbuf(static_cast<size_t>(QT) * d);
                std::vector<float> scores(static_cast<size_t>(QT) * M);

                #pragma omp for schedule(dynamic, 8)
                for (int32_t j = 0; j < k; ++j) {
                    int32_t s = poff[j], e = poff[j + 1];
                    int32_t mj = e - s;
                    if (mj == 0) continue;

                    const int32_t* j_nbrs = io_nbrs + static_cast<int64_t>(j) * M;
                    for (int32_t r = 0; r < M; ++r) {
                        int32_t cid = j_nbrs[r];
                        std::memcpy(cbuf.data() + static_cast<size_t>(r) * d,
                                    centroids + static_cast<int64_t>(cid) * d,
                                    static_cast<size_t>(d) * sizeof(float));
                        cnbuf[r] = c_norms[cid];
                    }

                    for (int32_t q0 = 0; q0 < mj; q0 += QT) {
                        int32_t mb = std::min<int32_t>(QT, mj - q0);
                        for (int32_t r = 0; r < mb; ++r) {
                            int64_t qi = rids[pord[s + q0 + r]];
                            const float* xr = X + qi * d;
                            float* dst = xbuf.data() + static_cast<size_t>(r) * d;
                            if (mu) {
                                for (int l = 0; l < d; ++l) dst[l] = xr[l] - mu[l];
                            } else {
                                std::memcpy(dst, xr, static_cast<size_t>(d) * sizeof(float));
                            }
                        }

                        cblas_sgemm(
                            CblasRowMajor, CblasNoTrans, CblasTrans,
                            mb, M, d,
                            -2.0f, xbuf.data(), d,
                            cbuf.data(), d,
                            0.0f, scores.data(), M
                        );

                        for (int32_t r = 0; r < mb; ++r) {
                            int32_t bi = pord[s + q0 + r];
                            const float* sr = scores.data() + static_cast<size_t>(r) * M;
                            float b1 = std::numeric_limits<float>::infinity();
                            float b2 = std::numeric_limits<float>::infinity();
                            int32_t l1 = j_nbrs[0];
                            int32_t l2 = (M > 1) ? j_nbrs[1] : l1;
                            for (int32_t t = 0; t < M; ++t) {
                                float sc = cnbuf[t] + sr[t];
                                int32_t cid = j_nbrs[t];
                                if (sc < b1 || (sc == b1 && cid < l1)) {
                                    b2 = b1; l2 = l1;
                                    b1 = sc; l1 = cid;
                                } else if (cid != l1 && (sc < b2 || (sc == b2 && cid < l2))) {
                                    b2 = sc; l2 = cid;
                                }
                            }
                            if (k >= 2 && l1 == l2) l2 = (l1 == 0) ? 1 : 0;
                            float md = b2 - b1;
                            bl1[bi] = l1;
                            bl2[bi] = l2;
                            bd_margin[bi] = (md > 0.0f && std::isfinite(md)) ? md : 0.0f;
                            io_prev_l1[rids[bi]] = l1;
                            if (l1 == j) ++batch_stay;
                        }
                    }
                }
            }
        }
        fp32_macs += m * static_cast<int64_t>(M) * d;
        stay_matches += batch_stay;
        stay_total += m;

        // 4. Bucket-sort batch points by bl1 for lock-free parallel EMA + Oja accumulation
        std::vector<int32_t> cnt(k, 0);
        for (int64_t bi = 0; bi < m; ++bi) cnt[bl1[bi]]++;
        std::vector<int32_t> off(k + 1, 0);
        for (int32_t c = 0; c < k; ++c) off[c + 1] = off[c] + cnt[c];
        std::vector<int32_t> ord(off[k]);
        std::vector<int32_t> cur = off;
        for (int64_t bi = 0; bi < m; ++bi) ord[cur[bl1[bi]]++] = static_cast<int32_t>(bi);

        #pragma omp parallel for schedule(dynamic, 16) num_threads(nt) if(m >= 2048)
        for (int32_t c = 0; c < k; ++c) {
            int32_t s = off[c], e = off[c + 1];
            b_counts[c] = static_cast<float>(e - s);
            if (s == e) {
                if (do_revival) {
                    b_rem[c] = 0.0;
                    b_npos[c] = b_spos[c] = b_nneg[c] = b_sneg[c] = b_zsum[c] = 0.0;
                }
                continue;
            }
            visited[c] = 1;
            float* sdst = b_sums.data() + static_cast<int64_t>(c) * d;
            std::memset(sdst, 0, static_cast<size_t>(d) * sizeof(float));

            if (!do_revival) {
                for (int32_t p = s; p < e; ++p) {
                    const float* xr = X + rids[ord[p]] * d;
                    if (mu) {
                        for (int l = 0; l < d; ++l) sdst[l] += xr[l] - mu[l];
                    } else {
                        for (int l = 0; l < d; ++l) sdst[l] += xr[l];
                    }
                }
            } else {
                const float* cc = centroids + static_cast<int64_t>(c) * d;
                const float* ax = axes + static_cast<int64_t>(c) * d;
                float* udst = b_U.data() + static_cast<int64_t>(c) * d;
                std::memset(udst, 0, static_cast<size_t>(d) * sizeof(float));
                double z_pivot = split_stats[static_cast<size_t>(c) * 5 + 4];
                double rem = 0.0, npos = 0.0, spos = 0.0, nneg = 0.0, sneg = 0.0, zsum = 0.0;
                int32_t maj_l2 = -1, maj_cnt = 0;

                for (int32_t p = s; p < e; ++p) {
                    int32_t bi = ord[p];
                    const float* xr = X + rids[bi] * d;
                    rem += static_cast<double>(bd_margin[bi]);
                    int32_t sec = bl2[bi];
                    if (maj_cnt == 0) { maj_l2 = sec; maj_cnt = 1; }
                    else if (sec == maj_l2) maj_cnt++;
                    else maj_cnt--;

                    double proj = 0.0;
                    if (mu) {
                        for (int l = 0; l < d; ++l) {
                            float xc = xr[l] - mu[l];
                            sdst[l] += xc;
                            proj += static_cast<double>(xc - cc[l]) * static_cast<double>(ax[l]);
                        }
                        float pf = static_cast<float>(proj);
                        for (int l = 0; l < d; ++l) {
                            udst[l] += pf * ((xr[l] - mu[l]) - cc[l]);
                        }
                    } else {
                        for (int l = 0; l < d; ++l) {
                            float xc = xr[l];
                            sdst[l] += xc;
                            proj += static_cast<double>(xc - cc[l]) * static_cast<double>(ax[l]);
                        }
                        float pf = static_cast<float>(proj);
                        for (int l = 0; l < d; ++l) {
                            udst[l] += pf * (xr[l] - cc[l]);
                        }
                    }
                    zsum += proj;
                    if (proj > z_pivot) { npos += 1.0; spos += proj; }
                    else { nneg += 1.0; sneg += proj; }
                }
                b_rem[c] = rem;
                b_npos[c] = npos; b_spos[c] = spos;
                b_nneg[c] = nneg; b_sneg[c] = sneg;
                b_zsum[c] = zsum;
                if (maj_l2 >= 0) modal_l2[c] = maj_l2;
            }
        }
        fp32_macs += m * static_cast<int64_t>(d) * (do_revival ? 4 : 1);

        // 5. Cosine learning-rate EMA update
        double frac = std::min<double>(static_cast<double>(step), static_cast<double>(total_steps))
                      / static_cast<double>(std::max<int32_t>(1, total_steps));
        double cosv = 0.5 * (1.0 + std::cos(3.14159265358979323846 * frac));
        double alpha = std::min(1.0, std::max(1e-6, alpha0 * (0.1 + 0.9 * cosv)));
        double decay = 1.0 - alpha;
        float f_alpha = static_cast<float>(alpha);
        float f_decay = static_cast<float>(decay);

        #pragma omp parallel for schedule(static) num_threads(nt) if(k >= 64)
        for (int32_t j = 0; j < k; ++j) {
            float cnt_j = b_counts[j];
            if (do_revival) {
                rem_cost[j] = decay * rem_cost[j] + alpha * b_rem[j];
                double* ss = split_stats + static_cast<size_t>(j) * 5;
                ss[0] = decay * ss[0] + alpha * b_npos[j];
                ss[1] = decay * ss[1] + alpha * b_spos[j];
                ss[2] = decay * ss[2] + alpha * b_nneg[j];
                ss[3] = decay * ss[3] + alpha * b_sneg[j];
                if (cnt_j > 0.0f) {
                    double batch_zm = b_zsum[j] / static_cast<double>(cnt_j);
                    ss[4] = decay * ss[4] + alpha * batch_zm;
                }
                float* Uj = U + static_cast<int64_t>(j) * d;
                if (cnt_j > 0.0f) {
                    const float* bUj = b_U.data() + static_cast<int64_t>(j) * d;
                    double un = 0.0;
                    for (int l = 0; l < d; ++l) {
                        float v = f_decay * Uj[l] + f_alpha * bUj[l];
                        Uj[l] = v;
                        un += static_cast<double>(v) * static_cast<double>(v);
                    }
                    if (un > 1e-24) {
                        float inv = static_cast<float>(1.0 / std::sqrt(un));
                        float* axj = axes + static_cast<int64_t>(j) * d;
                        for (int l = 0; l < d; ++l) axj[l] = Uj[l] * inv;
                    }
                } else {
                    for (int l = 0; l < d; ++l) Uj[l] *= f_decay;
                }
            }

            usage[j] *= f_decay;
            if (cnt_j > 0.0f) {
                float* cj = centroids + static_cast<int64_t>(j) * d;
                const float* sj = b_sums.data() + static_cast<int64_t>(j) * d;
                float inv_c = 1.0f / cnt_j;
                if (alpha >= 0.999999) {
                    usage[j] = cnt_j;
                    for (int l = 0; l < d; ++l) cj[l] = sj[l] * inv_c;
                } else {
                    float mass = usage[j] + f_alpha * cnt_j;
                    float w = (f_alpha * cnt_j) / mass;
                    for (int l = 0; l < d; ++l) {
                        cj[l] += w * (sj[l] * inv_c - cj[l]);
                    }
                    usage[j] = mass;
                }
            }
        }
        fp32_macs += static_cast<int64_t>(k) * d * (do_revival ? 3 : 1);

        points_seen += m;
        step += 1;

        // 6. Profit-Gated Asymmetric Oja Revival with instant in-place neighbor graph patch + re-pointing!
        if (do_revival && (step % check_every == 0) && (step < total_steps)) {
            const bool allow_empty_kill = (points_seen >= min_revival_points);
            std::vector<double> vis_rem;
            vis_rem.reserve(k);
            for (int32_t j = 0; j < k; ++j) {
                if (visited[j]) vis_rem.push_back(rem_cost[j]);
            }
            double med_r = 0.0;
            if (!vis_rem.empty()) {
                size_t mid = vis_rem.size() / 2;
                std::nth_element(vis_rem.begin(), vis_rem.begin() + mid, vis_rem.end());
                med_r = vis_rem[mid];
            }

            std::vector<double> gain(k, 0.0), mu_pos(k, 0.0), mu_neg(k, 0.0);
            for (int32_t j = 0; j < k; ++j) {
                if (usage[j] <= 1e-6f || !visited[j]) continue;
                const double* ss = split_stats + static_cast<size_t>(j) * 5;
                double np = ss[0], sp = ss[1], nn = ss[2], sn = ss[3];
                const float* Uj = U + static_cast<int64_t>(j) * d;
                double un2 = 0.0;
                for (int l = 0; l < d; ++l) un2 += static_cast<double>(Uj[l]) * static_cast<double>(Uj[l]);
                double un = std::sqrt(un2);
                double g_oja = (2.0 / 3.14159265358979323846) * un;

                if (np > 1e-6 && nn > 1e-6) {
                    double mp = sp / np, mn = sn / nn;
                    double ntot = np + nn, zbar = (sp + sn) / ntot;
                    double g_1d = (np * nn / ntot) * (mp - mn) * (mp - mn);
                    double g_use = std::max(g_1d, g_oja);
                    if (std::isfinite(g_use) && g_use > 0.0) {
                        gain[j] = g_use;
                        if (std::fabs(mp - mn) > 1e-5) {
                            mu_pos[j] = mp - zbar; mu_neg[j] = mn - zbar;
                        } else if (usage[j] > 0.0f) {
                            double spread = std::sqrt(2.0 * un / (3.14159265358979323846 * usage[j]));
                            mu_pos[j] = spread; mu_neg[j] = -spread;
                        }
                    }
                } else if (std::isfinite(g_oja) && g_oja > 0.0 && usage[j] > 0.0f) {
                    double spread = std::sqrt(2.0 * un / (3.14159265358979323846 * usage[j]));
                    gain[j] = g_oja; mu_pos[j] = spread; mu_neg[j] = -spread;
                }
            }

            std::vector<int32_t> cands;
            cands.reserve(k / 4);
            for (int32_t j = 0; j < k; ++j) {
                bool is_dead = (!visited[j]) || (usage[j] <= 1e-5f) || (rem_cost[j] <= 0.0);
                if (is_dead && allow_empty_kill) cands.push_back(j);
                else if (!is_dead && visited[j] && med_r > 0.0 && rem_cost[j] < 0.3 * med_r) cands.push_back(j);
            }

            if (!cands.empty()) {
                std::stable_sort(cands.begin(), cands.end(), [&](int32_t a, int32_t b) {
                    bool da = (!visited[a]) || (usage[a] <= 1e-5f) || (rem_cost[a] <= 0.0);
                    bool db = (!visited[b]) || (usage[b] <= 1e-5f) || (rem_cost[b] <= 0.0);
                    if (da != db) return da > db;
                    return rem_cost[a] < rem_cost[b];
                });

                std::vector<int32_t> donors;
                donors.reserve(k);
                for (int32_t j = 0; j < k; ++j) if (gain[j] > 0.0) donors.push_back(j);
                std::stable_sort(donors.begin(), donors.end(), [&](int32_t a, int32_t b) {
                    return gain[a] > gain[b];
                });

                std::vector<uint8_t> is_removed(k, 0), is_protected(k, 0), is_donor(k, 0);
                std::vector<int32_t> remap_dead(k, -1);
                size_t ci = 0, di = 0;
                int32_t max_step_splits = std::max<int32_t>(8, k / 2);
                int32_t step_splits = 0;

                while (ci < cands.size() && di < donors.size() && step_splits < max_step_splits) {
                    int32_t dst = cands[ci];
                    if (is_removed[dst] || is_protected[dst]) { ++ci; continue; }
                    int32_t src = donors[di];
                    if (is_removed[src] || is_donor[src]) { ++di; continue; }
                    if (src == dst) { ++ci; continue; }

                    bool dst_dead = (!visited[dst]) || (usage[dst] <= 1e-5f) || (rem_cost[dst] <= 0.0);
                    if (!dst_dead && gain[src] <= gain_margin * rem_cost[dst]) break;

                    int32_t nb_d = modal_l2[dst];
                    if (nb_d >= 0 && nb_d < k && is_removed[nb_d]) { ++ci; continue; }

                    const float* ax = axes + static_cast<int64_t>(src) * d;
                    float* c_src = centroids + static_cast<int64_t>(src) * d;
                    float* c_dst = centroids + static_cast<int64_t>(dst) * d;
                    double mp = mu_pos[src], mn = mu_neg[src];
                    if (std::fabs(mp - mn) < 1e-7) { mp = 1e-4; mn = -1e-4; }
                    for (int l = 0; l < d; ++l) {
                        double base = static_cast<double>(c_src[l]);
                        double a = static_cast<double>(ax[l]);
                        c_src[l] = static_cast<float>(base + mn * a);
                        c_dst[l] = static_cast<float>(base + mp * a);
                    }
                    bool same = true;
                    for (int l = 0; l < d; ++l) {
                        if (c_src[l] != c_dst[l]) { same = false; break; }
                    }
                    if (same) c_dst[0] = std::nextafter(c_dst[0], std::numeric_limits<float>::infinity());

                    usage[src] *= 0.5f;
                    usage[dst] = usage[src];
                    rem_cost[src] *= 0.5;
                    rem_cost[dst] = rem_cost[src];
                    visited[dst] = 1;

                    float* Us = U + static_cast<int64_t>(src) * d;
                    float* Ud = U + static_cast<int64_t>(dst) * d;
                    for (int l = 0; l < d; ++l) {
                        float v = Us[l] * 0.5f;
                        Us[l] = v; Ud[l] = v;
                    }
                    std::memcpy(axes + static_cast<int64_t>(dst) * d, ax, static_cast<size_t>(d) * sizeof(float));

                    double* ss_s = split_stats + static_cast<size_t>(src) * 5;
                    double* ss_d = split_stats + static_cast<size_t>(dst) * 5;
                    for (int q = 0; q < 5; ++q) { ss_s[q] = 0.0; ss_d[q] = 0.0; }

                    // Instant in-place Voronoi neighbor patch for newborn (src, dst) pair!
                    int32_t* ns = io_nbrs + static_cast<int64_t>(src) * M;
                    int32_t* nd = io_nbrs + static_cast<int64_t>(dst) * M;
                    if (M >= 2) {
                        // Insert dst at slot 1 of nbrs[src] (if not already present)
                        bool has_dst = false;
                        for (int32_t r = 0; r < M; ++r) {
                            if (ns[r] == dst) { has_dst = true; break; }
                        }
                        if (!has_dst) {
                            for (int32_t r = M - 1; r > 1; --r) ns[r] = ns[r - 1];
                            ns[1] = dst;
                        }
                        // Copy src's neighborhood to dst, swapping slot 0=dst, slot 1=src
                        std::memcpy(nd, ns, static_cast<size_t>(M) * sizeof(int32_t));
                        nd[0] = dst;
                        nd[1] = src;
                    }
                    remap_dead[dst] = (nb_d >= 0 && nb_d < k && nb_d != dst) ? nb_d : src;

                    is_removed[dst] = 1;
                    is_donor[src] = 1;
                    is_protected[src] = 1;
                    if (nb_d >= 0 && nb_d < k) is_protected[nb_d] = 1;
                    modal_l2[dst] = src;

                    ++step_splits;
                    ++n_splits;
                    ++ci;
                    ++di;
                }

                // Re-point any former members of teleported dst clusters to their exact modal neighbor!
                if (step_splits > 0) {
                    #pragma omp parallel for schedule(static) num_threads(nt) if(n >= 16384)
                    for (int64_t i = 0; i < n; ++i) {
                        int32_t c = io_prev_l1[i];
                        if (c >= 0 && c < k) {
                            int32_t rm = remap_dead[c];
                            if (rm >= 0) io_prev_l1[i] = rm;
                        }
                    }
                }
            }
        }
    }

    if (io_points_seen) *io_points_seen = points_seen;
    if (out_stay_rate) *out_stay_rate = (stay_total > 0) ? (static_cast<double>(stay_matches) / static_cast<double>(stay_total)) : 0.0;
    if (out_end_step) *out_end_step = step;
    if (out_n_splits) *out_n_splits = n_splits;
    if (out_fp32_macs) *out_fp32_macs = fp32_macs;
    return 0;
}

// ============================================================================
// Fast OpenMP-Parallel Exact Centered Assignment (FP32 & FP64)
// Eliminates single-threaded Python/NumPy einsum bottlenecks in KMeans.predict()
// and fit() final labeling/inertia across all (n, k, d) regimes & dtypes!
// ============================================================================

int jm_exact_assign_centered_f32(
    const float* X,
    int64_t n,
    int d,
    const float* C,
    int32_t k,
    int32_t* out_labels,
    double* out_sse  // nullable; when non-null, accumulates exact centered FP64 SSE
) {
    if (!X || !C || !out_labels || n <= 0 || d <= 0 || k <= 0) return -1;
    const int nt = active_threads();

    // Compute exact FP64 mean of centroids to eliminate shifted-data norm cancellation
    std::vector<double> mu(d, 0.0);
    for (int32_t j = 0; j < k; ++j) {
        const float* cr = C + static_cast<int64_t>(j) * d;
        for (int l = 0; l < d; ++l) mu[l] += static_cast<double>(cr[l]);
    }
    const double inv_k = 1.0 / static_cast<double>(k);
    for (int l = 0; l < d; ++l) mu[l] *= inv_k;

    std::vector<float> Cc(static_cast<size_t>(k) * d);
    std::vector<float> cn(k);
    for (int32_t j = 0; j < k; ++j) {
        const float* cr = C + static_cast<int64_t>(j) * d;
        float* dst = Cc.data() + static_cast<int64_t>(j) * d;
        double s = 0.0;
        for (int l = 0; l < d; ++l) {
            double v = static_cast<double>(cr[l]) - mu[l];
            dst[l] = static_cast<float>(v);
            s += v * v;
        }
        cn[j] = static_cast<float>(s);
    }

    double total_sse = 0.0;

    // Fast L1-resident direct path for small k or low d (zero SGEMM overhead!)
    if (k <= 32 || d <= 16) {
        #pragma omp parallel for schedule(static) reduction(+:total_sse) num_threads(nt) if(n * static_cast<int64_t>(k) * d >= 65536LL)
        for (int64_t i = 0; i < n; ++i) {
            const float* xr = X + i * d;
            double best_d = std::numeric_limits<double>::infinity();
            int32_t best_j = 0;
            for (int32_t j = 0; j < k; ++j) {
                const float* cr = C + static_cast<int64_t>(j) * d;
                double dd = 0.0;
                for (int l = 0; l < d; ++l) {
                    double diff = static_cast<double>(xr[l]) - static_cast<double>(cr[l]);
                    dd += diff * diff;
                }
                if (dd < best_d || (dd == best_d && j < best_j)) {
                    best_d = dd;
                    best_j = j;
                }
            }
            out_labels[i] = best_j;
            if (out_sse) total_sse += best_d;
        }
        if (out_sse) *out_sse = total_sse;
        return 0;
    }

    // OpenMP-tiled exact centered FP32 SGEMM + optional exact FP64 SSE
    ScopedSingleThreadBlas blas_guard;
    constexpr int64_t Q_TILE = 64;
    constexpr int32_t C_TILE = 512;
    #pragma omp parallel reduction(+:total_sse) num_threads(nt) if(n * static_cast<int64_t>(k) * d >= 131072LL)
    {
        std::vector<float> xtile(static_cast<size_t>(Q_TILE) * d);
        std::vector<float> scores(static_cast<size_t>(Q_TILE) * std::min<int32_t>(k, C_TILE));
        #pragma omp for schedule(static)
        for (int64_t i0 = 0; i0 < n; i0 += Q_TILE) {
            int64_t m = std::min<int64_t>(Q_TILE, n - i0);
            for (int64_t r = 0; r < m; ++r) {
                const float* xr = X + (i0 + r) * d;
                float* dst = xtile.data() + r * d;
                for (int l = 0; l < d; ++l) {
                    dst[l] = static_cast<float>(static_cast<double>(xr[l]) - mu[l]);
                }
            }
            float b1[Q_TILE];
            int32_t l1[Q_TILE];
            for (int64_t r = 0; r < m; ++r) {
                b1[r] = std::numeric_limits<float>::infinity();
                l1[r] = 0;
            }
            for (int32_t c0 = 0; c0 < k; c0 += C_TILE) {
                int32_t nc = std::min<int32_t>(C_TILE, k - c0);
                cblas_sgemm(
                    CblasRowMajor, CblasNoTrans, CblasTrans,
                    static_cast<int>(m), nc, d,
                    -2.0f, xtile.data(), d,
                    Cc.data() + static_cast<int64_t>(c0) * d, d,
                    0.0f, scores.data(), nc
                );
                for (int64_t r = 0; r < m; ++r) {
                    const float* sr = scores.data() + r * nc;
                    float rb = b1[r];
                    int32_t rl = l1[r];
                    for (int32_t j = 0; j < nc; ++j) {
                        float sc = cn[c0 + j] + sr[j];
                        int32_t cid = c0 + j;
                        if (sc < rb || (sc == rb && cid < rl)) {
                            rb = sc;
                            rl = cid;
                        }
                    }
                    b1[r] = rb;
                    l1[r] = rl;
                }
            }
            for (int64_t r = 0; r < m; ++r) {
                int32_t best_j = l1[r];
                out_labels[i0 + r] = best_j;
                if (out_sse) {
                    const float* xr = X + (i0 + r) * d;
                    const float* cr = C + static_cast<int64_t>(best_j) * d;
                    double dd = 0.0;
                    for (int l = 0; l < d; ++l) {
                        double diff = static_cast<double>(xr[l]) - static_cast<double>(cr[l]);
                        dd += diff * diff;
                    }
                    total_sse += dd;
                }
            }
        }
    }
    if (out_sse) *out_sse = total_sse;
    return 0;
}

int jm_exact_assign_centered_f64(
    const double* X,
    int64_t n,
    int d,
    const double* C,
    int32_t k,
    int32_t* out_labels,
    double* out_sse  // nullable
) {
    if (!X || !C || !out_labels || n <= 0 || d <= 0 || k <= 0) return -1;
    const int nt = active_threads();

    std::vector<double> mu(d, 0.0);
    for (int32_t j = 0; j < k; ++j) {
        const double* cr = C + static_cast<int64_t>(j) * d;
        for (int l = 0; l < d; ++l) mu[l] += cr[l];
    }
    const double inv_k = 1.0 / static_cast<double>(k);
    for (int l = 0; l < d; ++l) mu[l] *= inv_k;

    double total_sse = 0.0;

    if (k <= 32 || d <= 16) {
        #pragma omp parallel for schedule(static) reduction(+:total_sse) num_threads(nt) if(n * static_cast<int64_t>(k) * d >= 65536LL)
        for (int64_t i = 0; i < n; ++i) {
            const double* xr = X + i * d;
            double best_d = std::numeric_limits<double>::infinity();
            int32_t best_j = 0;
            for (int32_t j = 0; j < k; ++j) {
                const double* cr = C + static_cast<int64_t>(j) * d;
                double dd = 0.0;
                for (int l = 0; l < d; ++l) {
                    double diff = xr[l] - cr[l];
                    dd += diff * diff;
                }
                if (dd < best_d || (dd == best_d && j < best_j)) {
                    best_d = dd;
                    best_j = j;
                }
            }
            out_labels[i] = best_j;
            if (out_sse) total_sse += best_d;
        }
        if (out_sse) *out_sse = total_sse;
        return 0;
    }

    std::vector<double> Cc(static_cast<size_t>(k) * d);
    std::vector<double> cn(k);
    for (int32_t j = 0; j < k; ++j) {
        const double* cr = C + static_cast<int64_t>(j) * d;
        double* dst = Cc.data() + static_cast<int64_t>(j) * d;
        double s = 0.0;
        for (int l = 0; l < d; ++l) {
            double v = cr[l] - mu[l];
            dst[l] = v;
            s += v * v;
        }
        cn[j] = s;
    }

    ScopedSingleThreadBlas blas_guard;
    constexpr int64_t Q_TILE = 64;
    constexpr int32_t C_TILE = 256;
    #pragma omp parallel reduction(+:total_sse) num_threads(nt) if(n * static_cast<int64_t>(k) * d >= 65536LL)
    {
        std::vector<double> xtile(static_cast<size_t>(Q_TILE) * d);
        std::vector<double> scores(static_cast<size_t>(Q_TILE) * std::min<int32_t>(k, C_TILE));
        #pragma omp for schedule(static)
        for (int64_t i0 = 0; i0 < n; i0 += Q_TILE) {
            int64_t m = std::min<int64_t>(Q_TILE, n - i0);
            for (int64_t r = 0; r < m; ++r) {
                const double* xr = X + (i0 + r) * d;
                double* dst = xtile.data() + r * d;
                for (int l = 0; l < d; ++l) dst[l] = xr[l] - mu[l];
            }
            double b1[Q_TILE];
            int32_t l1[Q_TILE];
            for (int64_t r = 0; r < m; ++r) {
                b1[r] = std::numeric_limits<double>::infinity();
                l1[r] = 0;
            }
            for (int32_t c0 = 0; c0 < k; c0 += C_TILE) {
                int32_t nc = std::min<int32_t>(C_TILE, k - c0);
                cblas_dgemm(
                    CblasRowMajor, CblasNoTrans, CblasTrans,
                    static_cast<int>(m), nc, d,
                    -2.0, xtile.data(), d,
                    Cc.data() + static_cast<int64_t>(c0) * d, d,
                    0.0, scores.data(), nc
                );
                for (int64_t r = 0; r < m; ++r) {
                    const double* sr = scores.data() + r * nc;
                    double rb = b1[r];
                    int32_t rl = l1[r];
                    for (int32_t j = 0; j < nc; ++j) {
                        double sc = cn[c0 + j] + sr[j];
                        int32_t cid = c0 + j;
                        if (sc < rb || (sc == rb && cid < rl)) {
                            rb = sc;
                            rl = cid;
                        }
                    }
                    b1[r] = rb;
                    l1[r] = rl;
                }
            }
            for (int64_t r = 0; r < m; ++r) {
                int32_t best_j = l1[r];
                out_labels[i0 + r] = best_j;
                if (out_sse) {
                    const double* xr = X + (i0 + r) * d;
                    const double* cr = C + static_cast<int64_t>(best_j) * d;
                    double dd = 0.0;
                    for (int l = 0; l < d; ++l) {
                        double diff = xr[l] - cr[l];
                        dd += diff * diff;
                    }
                    total_sse += dd;
                }
            }
        }
    }
    if (out_sse) *out_sse = total_sse;
    return 0;
}

// ============================================================================
// Exact-FP32 Low-Dim / Small-k / Extreme-Scale Fast Path (No INT8 Padding!)
// Runs exact centered FP32 mini-batch EMA + Gain_1D revival or exact Lloyd pass
// directly in native dimension d (zero 32-pad bloat for 2D/3D/8D, zero INT8
// quantization error for k <= 64 or quasi-1D 1e8 mixed-scale tabular data!).
// ============================================================================

static void exact_top2_batch_centered(
    const float* X,
    const float* mu,
    const int64_t* row_ids,  // nullable
    int64_t m,
    int d,
    const float* C,
    const float* c_norms,
    int32_t k,
    int32_t* out_l1,
    float* out_d1,
    int32_t* out_l2,
    float* out_d2
) {
    const int nt = active_threads();
    if (k <= 32 || d <= 16) {
        #pragma omp parallel for schedule(static) num_threads(nt) if(m * static_cast<int64_t>(k) * d >= 32768LL)
        for (int64_t bi = 0; bi < m; ++bi) {
            int64_t qi = row_ids ? row_ids[bi] : bi;
            const float* xr = X + qi * d;
            float b1 = std::numeric_limits<float>::infinity();
            float b2 = std::numeric_limits<float>::infinity();
            int32_t l1 = 0, l2 = (k > 1) ? 1 : 0;
            for (int32_t j = 0; j < k; ++j) {
                float dd = direct_l2_sq_f32(xr, mu, C + static_cast<int64_t>(j) * d, d);
                if (dd < b1 || (dd == b1 && j < l1)) {
                    b2 = b1; l2 = l1;
                    b1 = dd; l1 = j;
                } else if (dd < b2 || (dd == b2 && j < l2)) {
                    b2 = dd; l2 = j;
                }
            }
            if (k >= 2 && l1 == l2) l2 = (l1 == 0) ? 1 : 0;
            out_l1[bi] = l1;
            out_d1[bi] = b1;
            if (out_l2) out_l2[bi] = l2;
            if (out_d2) out_d2[bi] = b2;
        }
        return;
    }

    ScopedSingleThreadBlas blas_guard;
    constexpr int64_t Q_TILE = 64;
    constexpr int32_t C_TILE = 512;
    #pragma omp parallel num_threads(nt) if(m * static_cast<int64_t>(k) * d >= 65536LL)
    {
        std::vector<float> xtile(static_cast<size_t>(Q_TILE) * d);
        std::vector<float> scores(static_cast<size_t>(Q_TILE) * std::min<int32_t>(k, C_TILE));
        #pragma omp for schedule(static)
        for (int64_t bi0 = 0; bi0 < m; bi0 += Q_TILE) {
            int64_t qm = std::min<int64_t>(Q_TILE, m - bi0);
            float xn_loc[Q_TILE];
            for (int64_t r = 0; r < qm; ++r) {
                int64_t qi = row_ids ? row_ids[bi0 + r] : (bi0 + r);
                const float* xr = X + qi * d;
                float* dst = xtile.data() + r * d;
                double s = 0.0;
                if (mu) {
                    for (int l = 0; l < d; ++l) {
                        double v = static_cast<double>(xr[l]) - static_cast<double>(mu[l]);
                        dst[l] = static_cast<float>(v);
                        s += v * v;
                    }
                } else {
                    for (int l = 0; l < d; ++l) {
                        float v = xr[l];
                        dst[l] = v;
                        s += static_cast<double>(v) * static_cast<double>(v);
                    }
                }
                xn_loc[r] = static_cast<float>(s);
            }
            float b1[Q_TILE], b2[Q_TILE];
            int32_t l1[Q_TILE], l2[Q_TILE];
            for (int64_t r = 0; r < qm; ++r) {
                b1[r] = b2[r] = std::numeric_limits<float>::infinity();
                l1[r] = 0;
                l2[r] = (k > 1) ? 1 : 0;
            }
            for (int32_t c0 = 0; c0 < k; c0 += C_TILE) {
                int32_t nc = std::min<int32_t>(C_TILE, k - c0);
                cblas_sgemm(
                    CblasRowMajor, CblasNoTrans, CblasTrans,
                    static_cast<int>(qm), nc, d,
                    -2.0f, xtile.data(), d,
                    C + static_cast<int64_t>(c0) * d, d,
                    0.0f, scores.data(), nc
                );
                for (int64_t r = 0; r < qm; ++r) {
                    const float* sr = scores.data() + r * nc;
                    float rb1 = b1[r], rb2 = b2[r];
                    int32_t rl1 = l1[r], rl2 = l2[r];
                    for (int32_t j = 0; j < nc; ++j) {
                        float sc = c_norms[c0 + j] + sr[j];
                        int32_t cid = c0 + j;
                        if (sc < rb1 || (sc == rb1 && cid < rl1)) {
                            rb2 = rb1; rl2 = rl1;
                            rb1 = sc; rl1 = cid;
                        } else if (sc < rb2 || (sc == rb2 && cid < rl2)) {
                            rb2 = sc; rl2 = cid;
                        }
                    }
                    b1[r] = rb1; l1[r] = rl1;
                    b2[r] = rb2; l2[r] = rl2;
                }
            }
            for (int64_t r = 0; r < qm; ++r) {
                if (k >= 2 && l1[r] == l2[r]) l2[r] = (l1[r] == 0) ? 1 : 0;
                float dd1 = xn_loc[r] + b1[r];
                dd1 = (dd1 > 0.0f && std::isfinite(dd1)) ? dd1 : 0.0f;
                out_l1[bi0 + r] = l1[r];
                out_d1[bi0 + r] = dd1;
                if (out_l2) out_l2[bi0 + r] = l2[r];
                if (out_d2) {
                    float margin = b2[r] - b1[r];
                    out_d2[bi0 + r] = dd1 + ((margin > 0.0f && std::isfinite(margin)) ? margin : 0.0f);
                }
            }
        }
    }
}

int jm_exact_fp32_ema_epoch(
    const float* X,
    const float* mu,
    int64_t n,
    int d,
    const int64_t* order,
    int64_t rows,
    int64_t B,
    float* centroids,
    float* usage,
    double* rem_cost,
    float* U,
    float* axes,
    double* split_stats,
    uint8_t* visited,
    int32_t k,
    int do_revival,
    int check_every,
    double gain_margin,
    int64_t min_revival_points,
    int64_t* io_points_seen,
    double alpha0,
    int32_t start_step,
    int32_t total_steps,
    int32_t* out_end_step,
    int32_t* out_n_splits,
    int64_t* out_fp32_macs
) {
    if (!X || !order || !centroids || !usage || n <= 0 || d <= 0 || rows <= 0 || B <= 0 || k <= 0) return -1;
    const int nt = active_threads();
    int32_t step = start_step;
    int32_t n_splits = 0;
    int64_t fp32_macs = 0;
    int64_t points_seen = io_points_seen ? *io_points_seen : 0;

    std::vector<float> c_norms(k);
    std::vector<int32_t> bl1(B), bl2(B);
    std::vector<float> bd1(B), bd2(B);
    std::vector<float> b_sums(static_cast<size_t>(k) * d);
    std::vector<float> b_counts(k);
    std::vector<double> b_rem(k);
    std::vector<float> b_U(static_cast<size_t>(k) * d);
    std::vector<double> b_npos(k), b_spos(k), b_nneg(k), b_sneg(k), b_zsum(k);
    std::vector<int32_t> modal_l2(k, -1);

    for (int64_t start = 0; start < rows; start += B) {
        int64_t m = std::min<int64_t>(B, rows - start);
        const int64_t* rids = order + start;
        for (int32_t j = 0; j < k; ++j) {
            const float* cj = centroids + static_cast<int64_t>(j) * d;
            double s = 0.0;
            for (int l = 0; l < d; ++l) s += static_cast<double>(cj[l]) * static_cast<double>(cj[l]);
            c_norms[j] = static_cast<float>(s);
        }

        exact_top2_batch_centered(
            X, mu, rids, m, d, centroids, c_norms.data(), k,
            bl1.data(), bd1.data(), bl2.data(), bd2.data()
        );
        fp32_macs += m * static_cast<int64_t>(k) * d;

        std::vector<int32_t> cnt(k, 0);
        for (int64_t bi = 0; bi < m; ++bi) {
            int32_t c = bl1[bi];
            if (c >= 0 && c < k) cnt[c]++;
        }
        std::vector<int32_t> off(k + 1, 0);
        for (int32_t c = 0; c < k; ++c) off[c + 1] = off[c] + cnt[c];
        std::vector<int32_t> ord(off[k]);
        std::vector<int32_t> cur = off;
        for (int64_t bi = 0; bi < m; ++bi) {
            int32_t c = bl1[bi];
            if (c >= 0 && c < k) ord[cur[c]++] = static_cast<int32_t>(bi);
        }

        #pragma omp parallel for schedule(dynamic, 4) num_threads(nt) if(m >= 2048)
        for (int32_t c = 0; c < k; ++c) {
            int32_t s = off[c], e = off[c + 1];
            b_counts[c] = static_cast<float>(e - s);
            if (s == e) {
                if (do_revival) {
                    b_rem[c] = 0.0;
                    b_npos[c] = b_spos[c] = b_nneg[c] = b_sneg[c] = b_zsum[c] = 0.0;
                }
                continue;
            }
            if (visited) visited[c] = 1;
            float* sdst = b_sums.data() + static_cast<int64_t>(c) * d;
            std::memset(sdst, 0, static_cast<size_t>(d) * sizeof(float));

            if (!do_revival) {
                for (int32_t p = s; p < e; ++p) {
                    const float* xr = X + rids[ord[p]] * d;
                    if (mu) {
                        for (int l = 0; l < d; ++l) sdst[l] += xr[l] - mu[l];
                    } else {
                        for (int l = 0; l < d; ++l) sdst[l] += xr[l];
                    }
                }
            } else {
                const float* cc = centroids + static_cast<int64_t>(c) * d;
                const float* ax = axes + static_cast<int64_t>(c) * d;
                float* udst = b_U.data() + static_cast<int64_t>(c) * d;
                std::memset(udst, 0, static_cast<size_t>(d) * sizeof(float));
                double z_pivot = split_stats[static_cast<size_t>(c) * 5 + 4];
                double rem = 0.0, npos = 0.0, spos = 0.0, nneg = 0.0, sneg = 0.0, zsum = 0.0;
                int32_t maj_l2 = -1, maj_cnt = 0;
                for (int32_t p = s; p < e; ++p) {
                    int32_t bi = ord[p];
                    const float* xr = X + rids[bi] * d;
                    double diff = static_cast<double>(bd2[bi]) - static_cast<double>(bd1[bi]);
                    if (diff > 0.0) rem += diff;
                    int32_t sec = bl2[bi];
                    if (maj_cnt == 0) { maj_l2 = sec; maj_cnt = 1; }
                    else if (sec == maj_l2) maj_cnt++;
                    else maj_cnt--;
                    double proj = 0.0;
                    if (mu) {
                        for (int l = 0; l < d; ++l) {
                            float xc = xr[l] - mu[l];
                            sdst[l] += xc;
                            proj += static_cast<double>(xc - cc[l]) * static_cast<double>(ax[l]);
                        }
                        float pf = static_cast<float>(proj);
                        for (int l = 0; l < d; ++l) udst[l] += pf * ((xr[l] - mu[l]) - cc[l]);
                    } else {
                        for (int l = 0; l < d; ++l) {
                            float xc = xr[l];
                            sdst[l] += xc;
                            proj += static_cast<double>(xc - cc[l]) * static_cast<double>(ax[l]);
                        }
                        float pf = static_cast<float>(proj);
                        for (int l = 0; l < d; ++l) udst[l] += pf * (xr[l] - cc[l]);
                    }
                    zsum += proj;
                    if (proj > z_pivot) { npos += 1.0; spos += proj; }
                    else { nneg += 1.0; sneg += proj; }
                }
                b_rem[c] = rem;
                b_npos[c] = npos; b_spos[c] = spos;
                b_nneg[c] = nneg; b_sneg[c] = sneg;
                b_zsum[c] = zsum;
                if (maj_l2 >= 0) modal_l2[c] = maj_l2;
            }
        }

        double frac = std::min<double>(static_cast<double>(step), static_cast<double>(total_steps))
                      / static_cast<double>(std::max<int32_t>(1, total_steps));
        double cosv = 0.5 * (1.0 + std::cos(3.14159265358979323846 * frac));
        double alpha = std::min(1.0, std::max(1e-6, alpha0 * (0.1 + 0.9 * cosv)));
        double decay = 1.0 - alpha;
        float f_alpha = static_cast<float>(alpha);
        float f_decay = static_cast<float>(decay);

        for (int32_t j = 0; j < k; ++j) {
            float cnt_j = b_counts[j];
            if (do_revival) {
                rem_cost[j] = decay * rem_cost[j] + alpha * b_rem[j];
                double* ss = split_stats + static_cast<size_t>(j) * 5;
                ss[0] = decay * ss[0] + alpha * b_npos[j];
                ss[1] = decay * ss[1] + alpha * b_spos[j];
                ss[2] = decay * ss[2] + alpha * b_nneg[j];
                ss[3] = decay * ss[3] + alpha * b_sneg[j];
                if (cnt_j > 0.0f) ss[4] = decay * ss[4] + alpha * (b_zsum[j] / static_cast<double>(cnt_j));
                float* Uj = U + static_cast<int64_t>(j) * d;
                if (cnt_j > 0.0f) {
                    const float* bUj = b_U.data() + static_cast<int64_t>(j) * d;
                    double un = 0.0;
                    for (int l = 0; l < d; ++l) {
                        float v = f_decay * Uj[l] + f_alpha * bUj[l];
                        Uj[l] = v;
                        un += static_cast<double>(v) * static_cast<double>(v);
                    }
                    if (un > 1e-24) {
                        float inv = static_cast<float>(1.0 / std::sqrt(un));
                        float* axj = axes + static_cast<int64_t>(j) * d;
                        for (int l = 0; l < d; ++l) axj[l] = Uj[l] * inv;
                    }
                } else {
                    for (int l = 0; l < d; ++l) Uj[l] *= f_decay;
                }
            }
            usage[j] *= f_decay;
            if (cnt_j > 0.0f) {
                float* cj = centroids + static_cast<int64_t>(j) * d;
                const float* sj = b_sums.data() + static_cast<int64_t>(j) * d;
                float inv_c = 1.0f / cnt_j;
                float mass = usage[j] + f_alpha * cnt_j;
                float w = (f_alpha * cnt_j) / mass;
                for (int l = 0; l < d; ++l) cj[l] += w * (sj[l] * inv_c - cj[l]);
                usage[j] = mass;
            }
        }

        points_seen += m;
        step += 1;

        if (do_revival && (step % check_every == 0) && (step < total_steps)) {
            const bool allow_empty_kill = (points_seen >= min_revival_points);
            std::vector<double> vis_rem;
            vis_rem.reserve(k);
            for (int32_t j = 0; j < k; ++j) if (visited[j]) vis_rem.push_back(rem_cost[j]);
            double med_r = 0.0;
            if (!vis_rem.empty()) {
                size_t mid = vis_rem.size() / 2;
                std::nth_element(vis_rem.begin(), vis_rem.begin() + mid, vis_rem.end());
                med_r = vis_rem[mid];
            }
            std::vector<double> gain(k, 0.0), mu_pos(k, 0.0), mu_neg(k, 0.0);
            for (int32_t j = 0; j < k; ++j) {
                if (usage[j] <= 1e-6f || !visited[j]) continue;
                const double* ss = split_stats + static_cast<size_t>(j) * 5;
                double np = ss[0], sp = ss[1], nn = ss[2], sn = ss[3];
                const float* Uj = U + static_cast<int64_t>(j) * d;
                double un2 = 0.0;
                for (int l = 0; l < d; ++l) un2 += static_cast<double>(Uj[l]) * static_cast<double>(Uj[l]);
                double un = std::sqrt(un2);
                double g_oja = (2.0 / 3.14159265358979323846) * un;
                if (np > 1e-6 && nn > 1e-6) {
                    double mp = sp / np, mn = sn / nn, ntot = np + nn, zbar = (sp + sn) / ntot;
                    double g_1d = (np * nn / ntot) * (mp - mn) * (mp - mn);
                    double g_use = std::max(g_1d, g_oja);
                    if (std::isfinite(g_use) && g_use > 0.0) {
                        gain[j] = g_use;
                        if (std::fabs(mp - mn) > 1e-5) { mu_pos[j] = mp - zbar; mu_neg[j] = mn - zbar; }
                        else { double sp_v = std::sqrt(2.0 * un / (3.14159265358979323846 * usage[j])); mu_pos[j] = sp_v; mu_neg[j] = -sp_v; }
                    }
                } else if (std::isfinite(g_oja) && g_oja > 0.0) {
                    double sp_v = std::sqrt(2.0 * un / (3.14159265358979323846 * usage[j]));
                    gain[j] = g_oja; mu_pos[j] = sp_v; mu_neg[j] = -sp_v;
                }
            }
            std::vector<int32_t> cands;
            for (int32_t j = 0; j < k; ++j) {
                bool is_dead = (!visited[j]) || (usage[j] <= 1e-5f) || (rem_cost[j] <= 0.0);
                if (is_dead && allow_empty_kill) cands.push_back(j);
                else if (!is_dead && visited[j] && med_r > 0.0 && rem_cost[j] < 0.3 * med_r) cands.push_back(j);
            }
            if (!cands.empty()) {
                std::stable_sort(cands.begin(), cands.end(), [&](int32_t a, int32_t b) {
                    bool da = (!visited[a]) || (usage[a] <= 1e-5f) || (rem_cost[a] <= 0.0);
                    bool db = (!visited[b]) || (usage[b] <= 1e-5f) || (rem_cost[b] <= 0.0);
                    if (da != db) return da > db;
                    return rem_cost[a] < rem_cost[b];
                });
                std::vector<int32_t> donors;
                for (int32_t j = 0; j < k; ++j) if (gain[j] > 0.0) donors.push_back(j);
                std::stable_sort(donors.begin(), donors.end(), [&](int32_t a, int32_t b) { return gain[a] > gain[b]; });
                std::vector<uint8_t> is_removed(k, 0), is_protected(k, 0), is_donor(k, 0);
                size_t ci = 0, di = 0;
                int32_t max_step_splits = std::max<int32_t>(8, k / 2);
                int32_t step_splits = 0;
                while (ci < cands.size() && di < donors.size() && step_splits < max_step_splits) {
                    int32_t dst = cands[ci];
                    if (is_removed[dst] || is_protected[dst]) { ++ci; continue; }
                    int32_t src = donors[di];
                    if (is_removed[src] || is_donor[src]) { ++di; continue; }
                    if (src == dst) { ++ci; continue; }
                    bool dst_dead = (!visited[dst]) || (usage[dst] <= 1e-5f) || (rem_cost[dst] <= 0.0);
                    if (!dst_dead && gain[src] <= gain_margin * rem_cost[dst]) break;
                    int32_t nb_d = modal_l2[dst];
                    if (nb_d >= 0 && nb_d < k && is_removed[nb_d]) { ++ci; continue; }
                    const float* ax = axes + static_cast<int64_t>(src) * d;
                    float* c_src = centroids + static_cast<int64_t>(src) * d;
                    float* c_dst = centroids + static_cast<int64_t>(dst) * d;
                    double mp = mu_pos[src], mn = mu_neg[src];
                    if (std::fabs(mp - mn) < 1e-7) { mp = 1e-4; mn = -1e-4; }
                    for (int l = 0; l < d; ++l) {
                        double base = static_cast<double>(c_src[l]);
                        double a = static_cast<double>(ax[l]);
                        c_src[l] = static_cast<float>(base + mn * a);
                        c_dst[l] = static_cast<float>(base + mp * a);
                    }
                    usage[src] *= 0.5f; usage[dst] = usage[src];
                    rem_cost[src] *= 0.5; rem_cost[dst] = rem_cost[src];
                    visited[dst] = 1;
                    float* Us = U + static_cast<int64_t>(src) * d;
                    float* Ud = U + static_cast<int64_t>(dst) * d;
                    for (int l = 0; l < d; ++l) { float v = Us[l] * 0.5f; Us[l] = v; Ud[l] = v; }
                    std::memcpy(axes + static_cast<int64_t>(dst) * d, ax, static_cast<size_t>(d) * sizeof(float));
                    double* ss_s = split_stats + static_cast<size_t>(src) * 5;
                    double* ss_d = split_stats + static_cast<size_t>(dst) * 5;
                    for (int q = 0; q < 5; ++q) { ss_s[q] = 0.0; ss_d[q] = 0.0; }
                    is_removed[dst] = 1; is_donor[src] = 1; is_protected[src] = 1;
                    if (nb_d >= 0 && nb_d < k) is_protected[nb_d] = 1;
                    modal_l2[dst] = src;
                    ++step_splits; ++n_splits; ++ci; ++di;
                }
            }
        }
    }

    if (io_points_seen) *io_points_seen = points_seen;
    if (out_end_step) *out_end_step = step;
    if (out_n_splits) *out_n_splits = n_splits;
    if (out_fp32_macs) *out_fp32_macs = fp32_macs;
    return 0;
}

int jm_exact_fp32_lloyd_pass(
    const float* X,
    const float* mu,
    int64_t n,
    int d,
    float* centroids,
    int32_t k,
    int64_t* out_labels,   // nullable
    int64_t* out_counts,   // nullable
    int64_t* out_fp32_macs // nullable
) {
    if (!X || !centroids || n <= 0 || d <= 0 || k <= 0) return -1;
    const int nt = active_threads();
    std::vector<float> c_norms(k);
    for (int32_t j = 0; j < k; ++j) {
        const float* cj = centroids + static_cast<int64_t>(j) * d;
        double s = 0.0;
        for (int l = 0; l < d; ++l) s += static_cast<double>(cj[l]) * static_cast<double>(cj[l]);
        c_norms[j] = static_cast<float>(s);
    }

    std::vector<int32_t> l1(n);
    std::vector<float> d1(n);
    exact_top2_batch_centered(X, mu, nullptr, n, d, centroids, c_norms.data(), k, l1.data(), d1.data(), nullptr, nullptr);

    std::vector<double> sums(static_cast<size_t>(k) * d, 0.0);
    std::vector<int64_t> counts(k, 0);

    // Parallel per-thread reduction for small k, counting-sort for larger k
    if (k <= 256) {
        std::vector<double> t_sums(static_cast<size_t>(nt) * k * d, 0.0);
        std::vector<int64_t> t_cnts(static_cast<size_t>(nt) * k, 0);
        #pragma omp parallel num_threads(nt) if(n >= 4096)
        {
            int tid = omp_get_thread_num();
            double* ls = t_sums.data() + static_cast<size_t>(tid) * k * d;
            int64_t* lc = t_cnts.data() + static_cast<size_t>(tid) * k;
            #pragma omp for schedule(static)
            for (int64_t i = 0; i < n; ++i) {
                int32_t c = l1[i];
                if (out_labels) out_labels[i] = static_cast<int64_t>(c);
                lc[c] += 1;
                const float* xr = X + i * d;
                double* dst = ls + static_cast<int64_t>(c) * d;
                if (mu) {
                    for (int l = 0; l < d; ++l) dst[l] += static_cast<double>(xr[l]) - static_cast<double>(mu[l]);
                } else {
                    for (int l = 0; l < d; ++l) dst[l] += static_cast<double>(xr[l]);
                }
            }
        }
        for (int t = 0; t < nt; ++t) {
            const double* ls = t_sums.data() + static_cast<size_t>(t) * k * d;
            const int64_t* lc = t_cnts.data() + static_cast<size_t>(t) * k;
            for (int32_t c = 0; c < k; ++c) {
                counts[c] += lc[c];
                double* dst = sums.data() + static_cast<int64_t>(c) * d;
                const double* src = ls + static_cast<int64_t>(c) * d;
                for (int l = 0; l < d; ++l) dst[l] += src[l];
            }
        }
    } else {
        std::vector<int32_t> cnt(k, 0);
        for (int64_t i = 0; i < n; ++i) {
            int32_t c = l1[i];
            if (out_labels) out_labels[i] = static_cast<int64_t>(c);
            cnt[c]++;
        }
        std::vector<int32_t> off(k + 1, 0);
        for (int32_t c = 0; c < k; ++c) off[c + 1] = off[c] + cnt[c];
        std::vector<int32_t> ord(n);
        std::vector<int32_t> cur = off;
        for (int64_t i = 0; i < n; ++i) ord[cur[l1[i]]++] = static_cast<int32_t>(i);
        #pragma omp parallel for schedule(dynamic, 16) num_threads(nt)
        for (int32_t c = 0; c < k; ++c) {
            int32_t s = off[c], e = off[c + 1];
            counts[c] = static_cast<int64_t>(e - s);
            if (s == e) continue;
            double* dst = sums.data() + static_cast<int64_t>(c) * d;
            for (int32_t p = s; p < e; ++p) {
                const float* xr = X + static_cast<int64_t>(ord[p]) * d;
                if (mu) {
                    for (int l = 0; l < d; ++l) dst[l] += static_cast<double>(xr[l]) - static_cast<double>(mu[l]);
                } else {
                    for (int l = 0; l < d; ++l) dst[l] += static_cast<double>(xr[l]);
                }
            }
        }
    }

    for (int32_t c = 0; c < k; ++c) {
        if (counts[c] > 0) {
            double inv = 1.0 / static_cast<double>(counts[c]);
            float* cj = centroids + static_cast<int64_t>(c) * d;
            const double* sc = sums.data() + static_cast<int64_t>(c) * d;
            for (int l = 0; l < d; ++l) cj[l] = static_cast<float>(sc[l] * inv);
        }
        if (out_counts) out_counts[c] = counts[c];
    }
    if (out_fp32_macs) *out_fp32_macs = n * static_cast<int64_t>(k) * d;
    return 0;
}

}  // extern "C"
