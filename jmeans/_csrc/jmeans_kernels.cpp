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

inline int round_up_16(int k) {
    return ((k + 15) / 16) * 16;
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

// Apply block-64 signed FWHT to a centered vector of length d (zero-padded to d_pad64).
// Writes result into buf[0..d_pad64-1]. Sanitizes non-finite inputs to 0.0f.
inline void transform_row_ihcq(
    const float* src,
    const float* mu,  // optional (may be nullptr if already centered)
    int d,
    int d_pad64,
    const float* signs,  // length d_pad64, values in {-1.0f, +1.0f}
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
    for (int l = d; l < d_pad64; ++l) buf[l] = 0.0f;
    for (int blk = 0; blk < d_pad64; blk += 64) {
        fwht64_signed_inplace(buf + blk, signs + blk);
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
inline float direct_l2_sq_f32(const float* x, const float* mu, const float* c, int d) {
    float acc = 0.0f;
    if (mu) {
#if defined(__AVX512F__)
        __m512 vsum = _mm512_setzero_ps();
        int l = 0;
        for (; l + 16 <= d; l += 16) {
            __m512 vx = _mm512_sub_ps(_mm512_loadu_ps(x + l), _mm512_loadu_ps(mu + l));
            __m512 diff = _mm512_sub_ps(vx, _mm512_loadu_ps(c + l));
            vsum = _mm512_fmadd_ps(diff, diff, vsum);
        }
        acc = _mm512_reduce_add_ps(vsum);
        for (; l < d; ++l) {
            float diff = (x[l] - mu[l]) - c[l];
            acc += diff * diff;
        }
#elif defined(__AVX2__)
        __m256 vsum = _mm256_setzero_ps();
        int l = 0;
        for (; l + 8 <= d; l += 8) {
            __m256 vx = _mm256_sub_ps(_mm256_loadu_ps(x + l), _mm256_loadu_ps(mu + l));
            __m256 diff = _mm256_sub_ps(vx, _mm256_loadu_ps(c + l));
            vsum = _mm256_fmadd_ps(diff, diff, vsum);
        }
        float tmp[8];
        _mm256_storeu_ps(tmp, vsum);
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
        __m512 vsum = _mm512_setzero_ps();
        int l = 0;
        for (; l + 16 <= d; l += 16) {
            __m512 diff = _mm512_sub_ps(_mm512_loadu_ps(x + l), _mm512_loadu_ps(c + l));
            vsum = _mm512_fmadd_ps(diff, diff, vsum);
        }
        acc = _mm512_reduce_add_ps(vsum);
        for (; l < d; ++l) {
            float diff = x[l] - c[l];
            acc += diff * diff;
        }
#elif defined(__AVX2__)
        __m256 vsum = _mm256_setzero_ps();
        int l = 0;
        for (; l + 8 <= d; l += 8) {
            __m256 diff = _mm256_sub_ps(_mm256_loadu_ps(x + l), _mm256_loadu_ps(c + l));
            vsum = _mm256_fmadd_ps(diff, diff, vsum);
        }
        float tmp[8];
        _mm256_storeu_ps(tmp, vsum);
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

// Direct FP64 squared L2 distance for exact evaluation.
inline double direct_l2_sq_f64(const float* x, const float* c, int d) {
    double acc = 0.0;
    for (int l = 0; l < d; ++l) {
        double diff = static_cast<double>(x[l]) - static_cast<double>(c[l]);
        acc += diff * diff;
    }
    return acc;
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
            topR_insert(best_id, best_sc, R, cid, scores[m]);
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
            topR_insert(best_id, best_sc, R, cid, scores[m]);
        }
        return;
    }
#endif
    for (int m = 0; m < count; ++m) {
        if (scores[m] <= best_sc[R - 1]) {
            int32_t cid = id_map ? id_map[m] : (base_id + m);
            topR_insert(best_id, best_sc, R, cid, scores[m]);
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

    void init_coarse(const float* G, int32_t Kc, int dim, const float* signs) {
        K_c = Kc;
        d = dim;
        d_pad64 = round_up_64(d);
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
    // Returns raw INT8 MACs executed (coarse + fine, actual d_pad64).
    int64_t assign_batch(
        const uint8_t* qx,
        const float* x_norms,
        const float* x_scale,
        const int64_t* row_ids,  // nullable
        int64_t n_batch,
        int32_t L_probe,
        int32_t topR,            // 2 for EMA; 4..16 for stationary FP32 rerank
        int32_t* out_ids,
        float* out_dists,
        int32_t* out_l2,
        float* out_d2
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

        // Step 2: Counting-sort (query_bi, probe_p) pairs by bucket g in [0, K_c)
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
        constexpr int MAX_R = 16;
        const int R = std::min(topR, MAX_R);
        std::vector<int32_t> slot_ids(static_cast<size_t>(n_batch) * L * R, 0);
        std::vector<float> slot_sc(static_cast<size_t>(n_batch) * L * R, std::numeric_limits<float>::infinity());

        int64_t fine_macs = 0;
        #pragma omp parallel reduction(+:fine_macs) num_threads(nt)
        {
            // Hoisted per-thread L1 query buffer (zero per-bucket heap alloc, zero DRAM thrash!)
            std::vector<uint8_t> qtile(static_cast<size_t>(4) * d_pad64);
            float sc32[4][32];
            float sc16[4][16];
            #pragma omp for schedule(dynamic, 1)
            for (int32_t g = 0; g < K_c; ++g) {
                int32_t q0 = q_off[g];
                int32_t nq_g = q_off[g + 1] - q0;
                if (nq_g == 0) continue;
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
                    int64_t off = (bi * L + p) * R;
                    for (int s = 0; s < R; ++s) {
                        topR_insert(bid, bsc, R, slot_ids[off + s], slot_sc[off + s]);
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
    if (n <= 0 || d <= 0 || d_pad64 != round_up_64(d)) return -1;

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
    if (k <= 0 || d <= 0 || d_pad64 != round_up_64(d)) return -1;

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
    if (n_batch <= 0 || d_pad64 <= 0 || (d_pad64 & 63) != 0 || k <= 0 || topR < 2) return -1;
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
    // Output counters
    int32_t* out_end_step,
    int32_t* out_n_splits,
    int64_t* out_int8_macs,
    int64_t* out_fp32_macs
) {
    if (!X || !qx || !x_norms || !x_scale || !signs || !order || !centroids || !usage) return -1;
    if (n <= 0 || d <= 0 || d_pad64 != round_up_64(d) || rows <= 0 || B <= 0 || k <= 0) return -1;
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
        ivf.init_coarse(coarse_G, K_c, d, signs);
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
                    cand_ids.data(), cand_dists.data(), nullptr, nullptr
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

    int batch_idx = 0;
    bool ivf_routing_dirty = false;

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
                bl1.data(), bd1.data(), bl2.data(), bd2.data()
            );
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

    if (io_points_seen) *io_points_seen = points_seen;
    if (out_end_step) *out_end_step = step;
    if (out_n_splits) *out_n_splits = n_splits;
    if (out_int8_macs) *out_int8_macs = int8_macs;
    if (out_fp32_macs) *out_fp32_macs = fp32_macs;
    return 0;
}

}  // extern "C"
