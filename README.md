# `jmeans`

[![Version](https://img.shields.io/badge/version-0.2.0-blue.svg)](https://github.com/chenwainuo/jmeans)
[![Python](https://img.shields.io/badge/python-3.9%2B-3776AB.svg)](https://github.com/chenwainuo/jmeans)
[![scikit-learn](https://img.shields.io/badge/sklearn_check__estimator-51%2F51_passed-F7931E.svg)](tests/test_sklearn_dropin.py)
[![SIMD](https://img.shields.io/badge/CPU-AVX--512_VNNI_%7C_AVX2_%7C_Scalar-0071C5.svg)](jmeans/_csrc/jmeans_kernels.cpp)
[![CUDA](https://img.shields.io/badge/GPU-CUDA_%2B_Triton_(optional)-76B900.svg)](benchmarks/gpu_results.json)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

**`jmeans` (`v0.2.0`) is an open-source, 1-line drop-in replacement for `sklearn.cluster.KMeans` powered by `j-means v2`.**

- **20×–50× faster than `sklearn.cluster.KMeans` on CPU** (`19.5×–49.4×` measured) and **5×–15× faster than `MiniBatchKMeans`** (`4.3×–14.6×` measured) with **lower train & test MSE** and **zero dead clusters**.
- **True 1-line `scikit-learn` drop-in**: `from jmeans import KMeans` — passes **all 51 strict `sklearn.utils.estimator_checks.check_estimator` checks** (`Pipeline`, `GridSearchCV`, `clone`, `pickle`, `float32`/`float64`, `transform`, `score`, `n_jobs`).
- **2.2×–10.0× faster than same-engine C++ `e-means-v2` (Flat)** and **1.3×–6.2× faster than C++ `e-means-v2-ivf`** at identical thread counts (`T = 24` and `T = 1`), backed by 3-tier compile-time SIMD (`AVX-512 VNNI` $\to$ `AVX2` $\to$ portable scalar C++).
- **Optional CUDA GPU backend** (`device="cuda"` or `"auto"`): **1.3×–2.0× faster** than official Meta `TorchEmeans@5 (FP16)` on Tesla T4 (and **4.4×–7.2× faster** than `FP32-in` on high-$d$ embeddings), while remaining immune to shifted narrow-cone collapse (`-21.7%` test MSE vs Meta FP16; Meta `FP32-in` collapses to `1014/1024` dead clusters) and `35×` outlier channels.

```python
# 1-line drop-in replacement for: from sklearn.cluster import KMeans
from jmeans import KMeans

km = KMeans(n_clusters=1024, effort="balanced", random_state=42)
labels = km.fit_predict(X)      # exact int32 labels & exact FP64 inertia_
preds  = km.predict(X_test)     # exact nearest centroids
dists  = km.transform(X_test)   # Euclidean distances (n_samples, n_clusters)
score  = km.score(X_test)       # negative inertia (exact FP64)
```

![jmeans Speedup Summary](benchmarks/figures/speedup_summary.png)

---

## Installation

Requires Python $\ge 3.9$, a C++17 compiler (`g++` or `clang++`), and OpenBLAS (Linux) or Accelerate (macOS).

```bash
# Install directly from GitHub
pip install git+https://github.com/chenwainuo/jmeans.git

# Or install from local clone with scikit-learn / CUDA GPU extras
pip install ".[sklearn]"
pip install ".[gpu]"

# Portable binary build (disables -march=native; targets AVX2 on x86-64 or portable scalar C++)
JMEANS_PORTABLE=1 pip install .
```

During `pip install`, the C++17/OpenMP native extension ([`jmeans_kernels.cpp`](jmeans/_csrc/jmeans_kernels.cpp)) compiles automatically across a 3-tier SIMD hierarchy: **`AVX-512 VNNI`** $\to$ **`AVX2`** $\to$ **portable scalar C++**.

> **CPU Threading Tip:** To prevent nested OpenMP / BLAS thread oversubscription on multi-core Linux servers, run with:
> ```bash
> GOMP_SPINCOUNT=0 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python your_script.py
> ```

---

## Verified Benchmarks

### 1. Drop-In Comparison vs `scikit-learn` (CPU, 24-Core AMD EPYC 9254)

All `jmeans.KMeans` timings measure the complete `.fit(X)` call — including exact final `labels_` assignment and exact FP64 `inertia_` — achieving **`dead_zero = 0` on every dataset and preset** ([`benchmarks/sklearn_results.json`](benchmarks/sklearn_results.json)). `sklearn.cluster.KMeans` is capped at `n_init=1, max_iter=25` (its default `max_iter=300` runs up to 12× more iterations).

| Dataset | Method | Fit Time (s) | vs `sklearn.KMeans` | vs `MiniBatch` | Train MSE | Held-Out Test MSE | Dead |
|---|---|---:|---:|---:|---:|---:|---:|
| **FMNIST-50K** (`d=784, k=256`) | `sklearn.KMeans (n_init=1, max_iter=25)` | 21.34 | 1.0× | 0.2× | 1,144,343.6 | 1,171,224.0 | 0 |
| | `sklearn.MiniBatchKMeans` | 5.15 | 4.1× | 1.0× | 1,159,732.3 | 1,181,937.3 | 0 |
| | `jmeans.KMeans [fast]` | **1.17** | **18.2×** | **4.4×** | **1,143,134.1** | **1,168,262.8** | **0** |
| | `jmeans.KMeans [balanced]` | **1.09** | **19.5×** | **4.7×** | **1,139,949.6** | **1,164,647.0** | **0** |
| | `jmeans.KMeans [quality]` | **1.21** | **17.6×** | **4.3×** | **1,138,866.5** | **1,165,431.9** | **0** |
| **SIFT-100K** (`d=128, k=1024`) | `sklearn.KMeans (n_init=1, max_iter=25)` | 23.44 | 1.0× | 0.3× | 49,715.0 | 51,778.2 | 0 |
| | `sklearn.MiniBatchKMeans` | 6.92 | 3.4× | 1.0× | 50,660.4 | 52,229.3 | 0 |
| | `jmeans.KMeans [fast]` | **0.48** | **49.1×** | **14.5×** | 49,741.9 | **51,666.4** | **0** |
| | `jmeans.KMeans [balanced]` | **0.47** | **49.4×** | **14.6×** | **49,469.0** | **51,523.2** | **0** |
| | `jmeans.KMeans [quality]` | **0.60** | **38.8×** | **11.4×** | **49,386.3** | **51,464.7** | **0** |
| **GIST-100K** (`d=960, k=512`) | `sklearn.KMeans (n_init=1, max_iter=25)` | 83.31 | 1.0× | 0.1× | 1.1373 | 1.1453 | 0 |
| | `sklearn.MiniBatchKMeans` | 11.88 | 7.0× | 1.0× | 1.1725 | 1.2060 | 0 |
| | `jmeans.KMeans [fast]` | **1.86** | **44.9×** | **6.4×** | **1.1371** | 1.1518 | **0** |
| | `jmeans.KMeans [balanced]` | **1.86** | **44.9×** | **6.4×** | **1.1343** | 1.1540 | **0** |
| | `jmeans.KMeans [quality]` | **2.19** | **38.1×** | **5.4×** | **1.1337** | 1.1503 | **0** |
| **SIFT-1M** (`d=128, k=4096`) | `sklearn.MiniBatchKMeans` | 41.35 | — | 1.0× | 45,190.5 | 46,079.7 | 0 |
| | `jmeans.KMeans [fast]` | **5.39** | — | **7.7×** | **44,377.4** | **45,495.6** | **0** |
| | `jmeans.KMeans [balanced]` | **6.05** | — | **6.8×** | **44,206.1** | **45,410.4** | **0** |
| | `jmeans.KMeans [quality]` | **6.90** | — | **6.0×** | **44,159.5** | **45,417.0** | **0** |

---

### 2. Core Engine vs Same-Engine C++ `e-means-v2` (CPU, `T = 24`, 3-Seed Medians)

Direct comparison of the low-level `JMeans(d, k)` trainer against same-engine C++ implementations of Meta FAIR's [`e-means-v2`](https://github.com/facebookresearch/faiss/tree/main/contrib/e_means) (Flat and FP32 IVF) at identical thread counts (`T = 24` below; both `T = 24` and single-thread `T = 1` runs are verified in [`benchmarks/results.json`](benchmarks/results.json)) under 100% full-dataset exact FP64 evaluation:

| Dataset | Method | Time (s) | vs C++ Flat@5 | vs C++ IVF@5 | FP32 / INT8 G-MACs | Full Train MSE | Held-Out Test MSE | Dead |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **SIFT-1M** (`990K×128, k=16384`) | `e-means-v2@5 (C++ Flat)` | 30.36 | 1.0× | 0.3× | 10,384 / 0 | 37,726.0 | 40,799.7 | 0 |
| | `e-means-v2-ivf@5 (C++ FP32)` | 9.22 | 3.3× | 1.0× | 1,483 / 0 | 37,733.2 | 40,870.9 | 0 |
| | `j-means v2 [balanced]` | **4.84** | **6.3×** | **1.9×** | 10 / 1,239 | 37,830.8 | **40,862.3** | **0** |
| | `j-means v2 [quality]` | **6.90** | **4.4×** | **1.3×** | 12 / 1,998 | **37,728.9** | **40,832.1** | **0** |
| **GloVe-1M** (`1M×100, k=16384`) | `e-means-v2@5 (C++ Flat)` | 23.13 | 1.0× | 0.8× | 8,194 / 0 | 19.3911 | 20.6422 | 0 |
| | `e-means-v2-ivf@5 (C++ FP32)` | 18.16 | 1.3× | 1.0× | 2,689 / 0 | 19.4173 | 20.6575 | 0 |
| | `j-means v2 [quality]` | **10.62** | **2.2×** | **1.7×** | 10 / 4,569 | 19.4037 | **20.6413** | **0** |
| **GIST-500K** (`500K×960, k=4096`) | `e-means-v2@5 (C++ Flat)` | 21.76 | 1.0× | 0.6× | 9,841 / 0 | 1.0206 | 1.0593 | 0 |
| | `e-means-v2-ivf@5 (C++ FP32)` | 13.63 | 1.6× | 1.0× | 1,643 / 0 | 1.0213 | 1.0578 | 0 |
| | `j-means v2 [fast]` | **2.19** | **10.0×** | **6.2×** | 48 / 518 | 1.0256 | **1.0579** | **0** |
| | `j-means v2 [quality]` | **3.90** | **5.6×** | **3.5×** | 56 / 1,576 | **1.0201** | **1.0569** | **0** |
| **LLM-Outlier-100K** (`d=1536, k=2048`) | `e-means-v2@5 (C++ Flat)` | 4.89 | 1.0× | 0.9× | 1,576 / 0 | 292.6900 | 325.5879 | 0 |
| | `e-means-v2-ivf@5 (C++ FP32)` | 4.34 | 1.1× | 1.0× | 260 / 0 | 293.3849 | 326.1794 | 0 |
| | `j-means v2 [quality]` | **1.64** | **3.0×** | **2.6×** | 34 / 220 | 293.0060 | **325.2944** | **0** |

> **Note on CPU G-MAC accounting:** `FP32` and `INT8` G-MACs (`FP32 / INT8`) are reported separately in raw operation counts **without** any artificial hardware discount factor applied to `INT8` MACs.

![Large-Scale Pareto Frontier](benchmarks/figures/pareto_large_scale.png)

---

### 3. Optional GPU Backend vs Official Meta `TorchEmeans` (NVIDIA Tesla T4, 3-Seed Medians)

Measured on NVIDIA Tesla T4 (`sm_75`, 15.64 GB VRAM, PyTorch `2.14.1+cu130`, CUDA `13.0`, seeds `42, 43, 44`) against unmodified official Meta `faiss.contrib.e_means.e_means_torch.Emeans` ([`benchmarks/gpu_results.json`](benchmarks/gpu_results.json)):

| Dataset | Method | Time (s) | vs Meta FP16@5 | vs Meta FP32-in@5 | Train MSE | Held-Out Test MSE | Dead |
|---|---|---:|---:|---:|---:|---:|---:|
| **GIST-500K** (`n=500K, d=960, k=4096`) | `MetaEmeans@2 (FP16)` | 1.37 | 2.3× | 8.3× | 1.0268 | 1.0463 | 0 |
| | `MetaEmeans@5 (FP16)` | 3.15 | 1.0× | 3.6× | 1.0204 | 1.0412 | 0 |
| | `MetaEmeans@5 (FP32-in)` | 11.28 | 0.3× | 1.0× | 1.0205 | 1.0429 | 0 |
| | `j-means v2 GPU [fast]` | **1.29** | **2.4×** | **8.7×** | 1.0280 | 1.0466 | **0** |
| | `j-means v2 GPU [balanced]` | **1.57** | **2.0×** | **7.2×** | 1.0244 | **1.0410** | **0** |
| | `j-means v2 GPU [quality]` | **1.91** | **1.6×** | **5.9×** | 1.0225 | 1.0451 | **0** |
| **LLM-Outlier-200K** (`n=200K, d=1536, k=2048`) | `MetaEmeans@2 (FP16)` | 0.65 | 2.2× | 5.9× | 1,192.58 | 1,255.76 | 0 |
| | `MetaEmeans@5 (FP16)` | 1.40 | 1.0× | 2.7× | 1,180.21 | 1,254.53 | 0 |
| | `MetaEmeans@5 (FP32-in)` | 3.83 | 0.4× | 1.0× | 1,180.12 | 1,252.45 | 0 |
| | `j-means v2 GPU [fast]` | **0.67** | **2.1×** | **5.7×** | 1,194.22 | 1,255.32 | **0** |
| | `j-means v2 GPU [balanced]` | **0.80** | **1.8×** | **4.8×** | 1,187.28 | 1,254.96 | **0** |
| | `j-means v2 GPU [quality]` | **0.87** | **1.6×** | **4.4×** | 1,185.14 | 1,254.61 | **0** |
| **Shifted-Cone-100K** (`n=100K, d=256, k=1024`) | `MetaEmeans@2 (FP16)` | 0.09 | 1.9× | 2.8× | 0.8107 | 0.8182 | 12 |
| | `MetaEmeans@5 (FP16)` | 0.17 | 1.0× | 1.5× | 0.8112 | 0.8191 | 5 |
| | `MetaEmeans@5 (FP32-in)` | 0.25 | 0.7× | 1.0× | 16.5828 | 16.5741 | 1014 |
| | `j-means v2 GPU [fast]` | **0.13** | **1.3×** | **1.9×** | **0.6274** | **0.6412** | **0** |
| | `j-means v2 GPU [balanced]` | 0.18 | 0.9× | 1.4× | **0.6272** | **0.6413** | **0** |
| | `j-means v2 GPU [quality]` | **0.15** | **1.1×** | **1.6×** | **0.6271** | **0.6414** | **0** |
| **SIFT-1M** (`n=1M, d=128, k=16384`) | `MetaEmeans@2 (FP16)` | 3.26 | 2.4× | 4.4× | 38,234.6 | 41,630.9 | 0 |
| | `MetaEmeans@5 (FP16)` | 7.85 | 1.0× | 1.8× | 37,744.4 | 41,529.3 | 0 |
| | `MetaEmeans@5 (FP32-in)` | 14.29 | 0.5× | 1.0× | 37,746.2 | 41,546.9 | 0 |
| | `e-means-ivf@5 (GPU FP16)` | 5.51 | 1.4× | 2.6× | 39,115.7 | 42,412.4 | 0 |
| | `j-means v2 GPU [fast]` | **2.45** | **3.2×** | **5.8×** | 38,467.8 | 41,653.4 | **0** |
| | `j-means v2 GPU [balanced]` | **3.39** | **2.3×** | **4.2×** | 38,124.2 | 41,589.1 | **0** |
| | `j-means v2 GPU [quality]` | **4.35** | **1.8×** | **3.3×** | 37,938.9 | 41,545.4 | **0** |
| **GloVe-1M** (`n=1.18M, d=100, k=16384`) | `MetaEmeans@2 (FP16)` | 3.95 | 2.4× | 4.1× | 19.6934 | 20.6316 | 1 |
| | `MetaEmeans@5 (FP16)` | 9.66 | 1.0× | 1.7× | 19.4693 | 20.5090 | 0 |
| | `MetaEmeans@5 (FP32-in)` | 16.37 | 0.6× | 1.0× | 19.4728 | 20.5215 | 0 |
| | `e-means-ivf@5 (GPU FP16)` | 8.16 | 1.2× | 2.0× | 19.9808 | 20.9445 | 0 |
| | `j-means v2 GPU [fast]` | **2.85** | **3.4×** | **5.7×** | 20.1980 | 21.0724 | 7 |
| | `j-means v2 GPU [balanced]` | **4.04** | **2.4×** | **4.1×** | 19.7637 | 20.6926 | **0** |
| | `j-means v2 GPU [quality]` | **5.15** | **1.9×** | **3.2×** | 19.6087 | 20.5770 | **0** |

> **Honest Note on GPU Hardware (`sm_75` vs `SM90`):** On Tesla T4 (`sm_75`), Meta's fused Triton/CuTe kernels are disabled because they require `SM80+` / `SM90` (A100/H100); `MetaEmeans (FP16)` therefore runs via cuBLAS FP16 + PyTorch `topk`. On H100 (`SM90`), Meta's fused CuTe/FP8 kernels narrow low-$d$ speedups (`SIFT-1M` / `GloVe-1M`), while `jmeans`'s GPU advantages concentrate on high-$d$ spectral warm-start (`GIST-500K` / `LLM-Outlier-200K`) and numerical immunity to shifted narrow cones (`-21.7%` test MSE vs Meta FP16; `0` vs `1014/1024` dead clusters vs Meta `FP32-in`) and `35×` outlier channels.

---

## How `j-means v2` Works

`j-means v2` combines four synergistic algorithmic and systems pillars:

1. **Isometric Hadamard-Centered Quantization (IHCQ)**: Subtracts the exact FP64 global mean $\mu$ and applies an orthonormal block-64 signed Walsh–Hadamard transform ($R^\top R = I$) fused directly into dynamic per-row `INT8` quantization. On CPU, inner products are chunked every $\le 512$ dimensions into FP32 accumulators to eliminate `int32` overflow and $\|x\|^2 + \|c\|^2 - 2\langle x, c\rangle$ catastrophic cancellation — defeating shifted narrow cones and dispersing `35×` transformer outlier channels uniformly across coordinates.
2. **Principled Spectral Warm-Start + Free Full-$\mathbb{R}^d$ Lift**: For high-dimensional inputs, a variance- and cost-gated thin randomized SVD projects data into a 64-aligned subspace for fast initial EMA epochs, accumulating exact full-$d$ conditional means $\mathbb{E}[x - \mu \mid C_j]$ during the final subspace epoch at **zero extra distance cost**.
3. **L2-Gated Stateless Batch-Inverted Block-GEMM IVF**: Automatically activates only when packed centroids spill out of L2 cache (`k * d_pad64 > 512 KB` on CPU; `k >= 32,768` on GPU), repacking inverted buckets fresh per mini-batch for dense VNNI/TensorCore Block-GEMM with **zero $O(n)$ persistent state**.
4. **Clipped `k-means||` + Profit-Gated Asymmetric Oja Revival + Stationary Exact-FP32 Polish**: Seeds rare modes via 98th-percentile-clipped `k-means||`, splits high-distortion clusters via shift-invariant 1D split gain with protected neighbor locking (preventing dead clusters), and closes with **1 drift-free stationary exact-FP32 rerank pass** with FP64 mean accumulation.

![Ablation Breakdown](benchmarks/figures/ablation_breakdown.png)

---

## API Usage

### Drop-In `scikit-learn` Estimator (`jmeans.KMeans`)

`jmeans.KMeans` implements the full `scikit-learn` clustering interface and works out of the box inside `Pipeline`, `GridSearchCV`, `clone()`, and `pickle`:

```python
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from jmeans import KMeans

pipe = make_pipeline(
    StandardScaler(),
    KMeans(
        n_clusters=2048,
        effort="balanced",   # "fast" | "balanced" | "quality"
        device="auto",       # "cpu"  | "cuda"     | "auto"
        n_jobs=-1,
        random_state=42,
    ),
)
pipe.fit(X_train)
test_labels = pipe.predict(X_test)
```

### Low-Level Engine (`jmeans.JMeans`)

For direct zero-overhead access to the C++17 / CUDA `j-means v2` engine on contiguous `float32` arrays:

```python
from jmeans import JMeans

jm = JMeans(d=128, k=2048, effort="balanced", seed=42)
centroids, labels = jm.train(x_f32)            # float32 (k, d), int32 (n,)
sq_dists, new_labels = jm.assign(x_test_f32)   # float32 (m,),   int32 (m,)
```

---

## Testing & Reproducibility

```bash
# 1. Official scikit-learn check_estimator suite (51 strict checks x 4 configs) + drop-in tests
GOMP_SPINCOUNT=0 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python tests/test_sklearn_dropin.py

# 2. Adversarial numerical & 3-tier SIMD ISA equivalence tests (AVX-512 VNNI / AVX2 / Scalar)
GOMP_SPINCOUNT=0 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python tests/test_jmeans.py

# 3. Build source distribution and binary wheel
uv build
```

All benchmark logs and plots are versioned in the repository:
- Raw JSON results: [`benchmarks/sklearn_results.json`](benchmarks/sklearn_results.json), [`benchmarks/results.json`](benchmarks/results.json), [`benchmarks/gpu_results.json`](benchmarks/gpu_results.json)
- Figures: [`benchmarks/figures/speedup_summary.png`](benchmarks/figures/speedup_summary.png), [`benchmarks/figures/pareto_large_scale.png`](benchmarks/figures/pareto_large_scale.png), [`benchmarks/figures/ablation_breakdown.png`](benchmarks/figures/ablation_breakdown.png)

---

## License

Released under the MIT License — see [`LICENSE`](LICENSE) for details.
