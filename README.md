# `jmeans`

[![Version](https://img.shields.io/badge/version-0.3.2-blue.svg)](https://github.com/chenwainuo/jmeans)
[![Interactive Paper](https://img.shields.io/badge/paper-Interactive_Playground_%26_Report-059669.svg)](https://chenwainuo.github.io/jmeans/)
[![Python](https://img.shields.io/badge/python-3.9%2B-3776AB.svg)](https://github.com/chenwainuo/jmeans)
[![scikit-learn](https://img.shields.io/badge/sklearn_check__estimator-51%2F51_passed-F7931E.svg)](tests/test_sklearn_dropin.py)
[![SIMD](https://img.shields.io/badge/CPU-AVX--512_VNNI_%7C_AVX2_%7C_Scalar-0071C5.svg)](jmeans/_csrc/jmeans_kernels.cpp)
[![CUDA](https://img.shields.io/badge/GPU-CUDA_%2B_Triton_(optional)-76B900.svg)](benchmarks/gpu_results.json)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

**`jmeans` (`v0.3.2`) is an open-source, 1-line drop-in replacement for `sklearn.cluster.KMeans` powered by the `j-means v3` algorithmic engine (building directly on Meta FAIR's `e-means`).**

> **Interactive Research Paper & Live Browser Playground:** [**https://chenwainuo.github.io/jmeans/**](https://chenwainuo.github.io/jmeans/) — try `Lloyd k-means` vs. `e-means` vs. `j-means v3` live in your browser, explore the algorithm, and print/save as PDF.

![How k-means, e-means & j-means v3 Sort Clusters Step-by-Step](benchmarks/figures/clustering_steps.gif)

- **51×–227× faster than `sklearn.cluster.KMeans` on CPU** (`50.9×–176.3×` at `balanced`, up to `226.6×` at `fast`) and **8×–27× faster than `MiniBatchKMeans`** (`8.2×–26.8×` measured) with **zero dead clusters** (`dead = 0`).
- **True 1-line `scikit-learn` drop-in**: `from jmeans import KMeans` — passes **all 51 strict `sklearn.utils.estimator_checks.check_estimator` checks** (`Pipeline`, `GridSearchCV`, `clone`, `pickle`, `float32`/`float64`, `transform`, `score`, `n_jobs`).
- **Algorithmic $O(nkd) \to O(nMd)$ breakthrough (`j-means v3`)**: **9.1×–24.1× faster** than same-engine C++ `e-means-v2@5` (Flat), **7.3×–14.8× faster** than C++ `e-means-v2-ivf@5`, and **2.5×–4.2× faster** than `j-means v2` at `effort="balanced"`, while cutting **hardware-independent raw MACs by 9.5×–55.1×** (up to **93.6×** in `fast` mode) with **zero dead clusters across all 8 datasets**.
- **100.000% mathematically exact out-of-sample `assign()` / `predict()` — `6.3×–9.2×` faster on high-$d$ embeddings** (`0` mismatches vs exact FP64 brute force across 150,000+ vectors; `99.5%–99.94%` of full-$d$ centroid evaluations mathematically pruned; `4.7×–27.0×` fewer FLOPs) via **Exact All-$k$ Pythagorean & Cauchy–Schwarz Spectral Cascading (`PSCS`)** with interval-guarded lower bounds and FP64 near-tie resolution (zero shortlist approximation, zero accuracy sacrifice!).
- **Optional CUDA GPU backend** (`device="cuda"` or `"auto"`, `v2` engine): **1.6×–3.4× faster** than official Meta `TorchEmeans@5 (FP16)` on large real datasets (`GIST-500K`, `SIFT-1M`, `GloVe-1M`) and **3.2×–8.7× faster** than `FP32-in` on Tesla T4, while remaining immune to synthetic shifted narrow-cone collapse (`0.9×–1.3×` runtime, `-21.7%` test MSE vs Meta FP16; Meta `FP32-in` collapses to `1014/1024` dead clusters) and `35×` outlier channels (`0` dead clusters across all CPU runs and `balanced`/`quality` GPU presets).

```python
# 1-line drop-in replacement for: from sklearn.cluster import KMeans
from jmeans import KMeans

km = KMeans(n_clusters=1024, effort="balanced", random_state=42)
labels = km.fit_predict(X)      # exact int32 labels & exact FP64 inertia_
preds  = km.predict(X_test)     # 100% mathematically exact (Exact All-k PSCS on high-d f32; exact C++ otherwise)
dists  = km.transform(X_test)   # Euclidean distances (n_samples, n_clusters)
score  = km.score(X_test)       # negative inertia (exact FP64)
```

![jmeans v3 Speedup Summary](benchmarks/figures/speedup_summary.png)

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

![Clustering Wall-Clock Speed Race: k-means vs. e-means vs. j-means v3](benchmarks/figures/speed_race.gif)

### 1. Drop-In Comparison vs `scikit-learn` & C++ `e-means-v2` (CPU, 24-Core AMD EPYC 9254)

All `jmeans.KMeans` timings measure the complete `.fit(X)` call — including final `labels_` assignment and exact FP64 `inertia_` — achieving **`dead_zero = 0` on every dataset and preset** ([`benchmarks/sklearn_results.json`](benchmarks/sklearn_results.json)). `sklearn.cluster.KMeans` is capped at `n_init=1, max_iter=25` (its default `max_iter=300` runs up to 12× more iterations).

| Dataset | Method | Fit Time (s) | vs `sklearn.KMeans` | vs `MiniBatch` | vs C++ `e-means@5` | Train MSE | Held-Out Test MSE | Dead |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **FMNIST-50K** (`d=784, k=256`) | `sklearn.KMeans (n_init=1, max_iter=25)` | 12.82 | 1.0× | 0.3× | 0.03× | 1,144,342.9 | 1,171,228.6 | 0 |
| | `sklearn.MiniBatchKMeans` | 3.71 | 3.5× | 1.0× | 0.1× | 1,159,732.3 | 1,181,937.3 | 0 |
| | `e-means-v2@5 (C++)` | 0.41 | 31.2× | 9.0× | 1.0× | 1,138,361.2 | 1,165,477.6 | 0 |
| | `jmeans.KMeans [fast]` | **0.20** | **64.2×** | **18.6×** | **2.1×** | **1,141,940.3** | **1,166,715.2** | **0** |
| | `jmeans.KMeans [balanced]` | **0.25** | **50.9×** | **14.7×** | **1.6×** | **1,140,094.4** | **1,165,542.7** | **0** |
| | `jmeans.KMeans [quality]` | **0.25** | **51.1×** | **14.8×** | **1.6×** | **1,139,899.0** | **1,165,376.7** | **0** |
| **SIFT-100K** (`d=128, k=1024`) | `sklearn.KMeans (n_init=1, max_iter=25)` | 18.10 | 1.0× | 0.2× | 0.02× | 49,713.1 | 51,778.9 | 0 |
| | `sklearn.MiniBatchKMeans` | 3.20 | 5.7× | 1.0× | 0.1× | 50,660.4 | 52,229.3 | 0 |
| | `e-means-v2@5 (C++)` | 0.44 | 41.1× | 7.3× | 1.0× | 49,415.8 | 51,535.9 | 0 |
| | `jmeans.KMeans [fast]` | **0.12** | **151.8×** | **26.8×** | **3.7×** | 49,760.7 | **51,671.2** | **0** |
| | `jmeans.KMeans [balanced]` | **0.17** | **106.2×** | **18.8×** | **2.6×** | **49,635.7** | **51,603.7** | **0** |
| | `jmeans.KMeans [quality]` | **0.21** | **84.5×** | **14.9×** | **2.1×** | **49,508.0** | **51,493.6** | **0** |
| **GIST-100K** (`d=960, k=512`) | `sklearn.KMeans (n_init=1, max_iter=25)` | 71.00 | 1.0× | 0.1× | 0.01× | 1.1373 | 1.1453 | 0 |
| | `sklearn.MiniBatchKMeans` | 8.37 | 8.5× | 1.0× | 0.1× | 1.1725 | 1.2060 | 0 |
| | `e-means-v2@5 (C++)` | 1.20 | 58.9× | 7.0× | 1.0× | 1.1342 | 1.1500 | 0 |
| | `jmeans.KMeans [fast]` | **0.31** | **226.6×** | **26.7×** | **3.8×** | **1.1365** | 1.1531 | **0** |
| | `jmeans.KMeans [balanced]` | **0.40** | **176.3×** | **20.8×** | **3.0×** | **1.1338** | 1.1680 | **0** |
| | `jmeans.KMeans [quality]` | **0.38** | **186.8×** | **22.0×** | **3.2×** | **1.1336** | 1.1679 | **0** |
| **SIFT-1M** (`d=128, k=4096`) | `sklearn.MiniBatchKMeans` | 18.26 | — | 1.0× | 0.4× | 45,190.5 | 46,079.7 | 0 |
| | `e-means-v2@5 (C++)` | 7.75 | — | 2.4× | 1.0× | 44,169.7 | 45,404.8 | 0 |
| | `jmeans.KMeans [fast]` | **1.91** | — | **9.6×** | **4.1×** | **44,472.0** | **45,495.5** | **0** |
| | `jmeans.KMeans [balanced]` | **2.20** | — | **8.3×** | **3.5×** | **44,379.4** | **45,497.1** | **0** |
| | `jmeans.KMeans [quality]` | **2.22** | — | **8.2×** | **3.5×** | **44,274.7** | **45,458.4** | **0** |

---

### 2. Core Engine: `j-means v3` vs `j-means v2` vs Same-Engine C++ `e-means-v2` (CPU, `T = 24`, 3-Seed Medians)

Direct comparison of the low-level `JMeans(d, k)` trainer against `j-means v2` (`0.2.0`) and same-engine C++ implementations of Meta FAIR's [`e-means-v2`](https://github.com/facebookresearch/faiss/tree/main/contrib/e_means) (Flat and FP32 IVF) at identical thread counts (`T = 24` below; single-thread `T = 1` runs also verified in [`benchmarks/results.json`](benchmarks/results.json)) under 100% full-dataset exact FP64 evaluation:

| Dataset | Method | Time (s) | vs Flat@5 | vs IVF@5 | vs `v2 [bal]` | FP32 / INT8 G-MACs | Raw MAC Cut | Full Train MSE | Held-Out Test MSE | Dead |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **SIFT-1M** (`990K×128, k=16384`) | `e-means-v2@2 (C++ Flat)` | 10.87 | 2.8× | 0.8× | 0.4× | 4,154 / 0 | 2.5× | 38,218.8 | 41,029.0 | 0 |
| | `e-means-v2@5 (C++ Flat)` | 30.36 | 1.0× | 0.3× | 0.2× | 10,384 / 0 | 1.0× | 37,726.0 | 40,799.7 | 0 |
| | `e-means-v2-ivf@2 (C++ FP32)` | 4.50 | 6.7× | 2.0× | 1.1× | 598 / 0 | 17.4× | 38,225.7 | 41,038.7 | 0 |
| | `e-means-v2-ivf@5 (C++ FP32)` | 9.22 | 3.3× | 1.0× | 0.5× | 1,483 / 0 | 7.0× | 37,733.2 | 40,870.9 | 0 |
| | `j-means v2 [balanced]` | 4.84 | 6.3× | 1.9× | 1.0× | 10 / 1,239 | 8.3× | 37,830.8 | 40,862.3 | 0 |
| | **`j-means v3 [fast]`** | **0.90** | **33.8×** | **10.3×** | **5.4×** | 13 / 190 | **51.3×** | 38,318.7 | 41,019.8 | **0** |
| | **`j-means v3 [balanced]`** | **1.26** | **24.1×** | **7.3×** | **3.8×** | 20 / 363 | **27.1×** | 38,141.6 | 40,984.3 | **0** |
| | **`j-means v3 [quality]`** | **1.64** | **18.5×** | **5.6×** | **2.9×** | 33 / 522 | **18.7×** | 37,947.3 | 40,907.0 | **0** |
| **GloVe-1M** (`1M×100, k=16384`) | `e-means-v2@2 (C++ Flat)` | 10.91 | 2.1× | 1.7× | 0.7× | 3,278 / 0 | 2.5× | 19.6427 | 20.7864 | 0 |
| | `e-means-v2@5 (C++ Flat)` | 23.13 | 1.0× | 0.8× | 0.3× | 8,194 / 0 | 1.0× | 19.3911 | 20.6422 | 0 |
| | `e-means-v2-ivf@2 (C++ FP32)` | 8.42 | 2.7× | 2.2× | 0.9× | 1,079 / 0 | 7.6× | 19.6694 | 20.7993 | 0 |
| | `e-means-v2-ivf@5 (C++ FP32)` | 18.16 | 1.3× | 1.0× | 0.4× | 2,689 / 0 | 3.0× | 19.4173 | 20.6575 | 0 |
| | `j-means v2 [balanced]` | 7.23 | 3.2× | 2.5× | 1.0× | 8 / 2,837 | 2.9× | 19.4549 | 20.6620 | 0 |
| | **`j-means v3 [fast]`** | **1.24** | **18.7×** | **14.7×** | **5.8×** | 12 / 371 | **21.4×** | 19.6845 | 20.7933 | **0** |
| | **`j-means v3 [balanced]`** | **1.71** | **13.5×** | **10.6×** | **4.2×** | 17 / 850 | **9.5×** | 19.5915 | 20.7418 | **0** |
| | **`j-means v3 [quality]`** | **2.99** | **7.7×** | **6.1×** | **2.4×** | 30 / 1,615 | **5.0×** | 19.4744 | 20.6842 | **0** |
| **GIST-500K** (`500K×960, k=4096`) | `e-means-v2@2 (C++ Flat)` | 9.95 | 2.2× | 1.4× | 0.3× | 3,937 / 0 | 2.5× | 1.0281 | 1.0616 | 0 |
| | `e-means-v2@5 (C++ Flat)` | 21.76 | 1.0× | 0.6× | 0.1× | 9,841 / 0 | 1.0× | 1.0206 | 1.0593 | 0 |
| | `e-means-v2-ivf@2 (C++ FP32)` | 6.44 | 3.4× | 2.1× | 0.5× | 666 / 0 | 14.8× | 1.0288 | 1.0624 | 0 |
| | `e-means-v2-ivf@5 (C++ FP32)` | 13.63 | 1.6× | 1.0× | 0.2× | 1,643 / 0 | 6.0× | 1.0213 | 1.0578 | 0 |
| | `j-means v2 [balanced]` | 2.94 | 7.4× | 4.6× | 1.0× | 52 / 1,046 | 9.0× | 1.0214 | 1.0575 | 0 |
| | **`j-means v3 [fast]`** | **0.73** | **29.8×** | **18.7×** | **4.0×** | 67 / 38 | **93.6×** | 1.0268 | **1.0591** | **0** |
| | **`j-means v3 [balanced]`** | **0.92** | **23.7×** | **14.8×** | **3.2×** | 107 / 71 | **55.1×** | 1.0231 | **1.0581** | **0** |
| | **`j-means v3 [quality]`** | **1.83** | **11.9×** | **7.4×** | **1.6×** | 162 / 84 | **40.0×** | 1.0224 | **1.0575** | **0** |
| **LLM-Outlier-100K** *(synthetic, `1536d, k=2048`)* | `e-means-v2@2 (C++ Flat)` | 2.76 | 1.8× | 1.6× | 0.5× | 631 / 0 | 2.5× | 297.4762 | 326.2083 | 0 |
| | `e-means-v2@5 (C++ Flat)` | 4.89 | 1.0× | 0.9× | 0.3× | 1,576 / 0 | 1.0× | 292.6900 | 325.5879 | 0 |
| | `e-means-v2-ivf@2 (C++ FP32)` | 2.09 | 2.3× | 2.1× | 0.6× | 109 / 0 | 14.5× | 297.7278 | 326.0338 | 0 |
| | `e-means-v2-ivf@5 (C++ FP32)` | 4.34 | 1.1× | 1.0× | 0.3× | 260 / 0 | 6.1× | 293.3849 | 326.1794 | 0 |
| | `j-means v2 [balanced]` | 1.33 | 3.7× | 3.3× | 1.0× | 32 / 140 | 9.2× | 293.9436 | 326.0469 | 0 |
| | **`j-means v3 [fast]`** | **0.42** | **11.5×** | **10.2×** | **3.1×** | 19 / 20 | **40.2×** | 296.0484 | 326.0021 | **0** |
| | **`j-means v3 [balanced]`** | **0.54** | **9.1×** | **8.0×** | **2.5×** | 32 / 27 | **26.9×** | 293.9257 | **325.0458** | **0** |
| | **`j-means v3 [quality]`** | **0.60** | **8.1×** | **7.2×** | **2.2×** | 50 / 27 | **20.7×** | 293.7740 | **325.0376** | **0** |

> **Iso-MSE fairness note:** Comparing at equal-or-lower held-out test MSE, `j-means v3` is **8.6×–12.1× faster** than C++ Flat `e-means@2` (**3.6×–5.0×** vs IVF@2) on `SIFT-1M`, **5.0×–6.4× faster** than Flat `e-means@{2,3}` (**4.9×** vs IVF@2) on `GloVe-1M`, **29.8× faster** than Flat `e-means@5` on `GIST-500K`, and **9.1× faster** than Flat `e-means@5` on synthetic `LLM-Outlier-100K`. On low-$d$ `SIFT-1M`/`GloVe-1M`, 5-epoch exact Flat `e-means@5` still edges out `v3 [quality]` by `0.20%–0.26%` held-out test MSE at 7.7×–18.5× higher runtime.

> **Single-threaded (`T = 1`) algorithmic proof:** On 1 CPU core with zero threading advantage, `j-means v3 [balanced]` runs **6.4× faster** than C++ `e-means-v2@5` (`0.94s` vs `6.06s`, **9.6× fewer raw MACs**) and **2.8× faster** than `j-means v2` (`2.61s`) on `LLM-Outlier-50K (d=1536, k=512)`, and **3.8× faster** than Flat@5 (`0.73s` vs `2.78s`) on `SIFT-100K (k=1024)`.
>
> **Note on CPU G-MAC accounting:** `FP32` and `INT8` G-MACs (`FP32 / INT8`) are reported separately in raw operation counts **without** any artificial hardware discount factor applied to `INT8` MACs.

![Large-Scale Pareto Frontier](benchmarks/figures/pareto_large_scale.png)

---

### 3. 100% Mathematically Exact Out-of-Sample Inference (`Exact All-k PSCS` `assign()` / `predict()`)

For high-dimensional `float32` inputs (`d >= 256`), `j-means v3` (`v0.3.2`) caches the FP64-QR-orthonormalized spectral basis $P \in \mathbb{R}^{d \times d_1}$ from training and runs **Exact All-$k$ Pythagorean & Cauchy–Schwarz Spectral Cascading (`PSCS`)** — **no shortlist approximation**. It computes exact FP32 subspace distances across **ALL $k$ centroids** via tiny $d_1$-wide SGEMM, combines them with interval-guarded orthogonal-residual lower bounds $\text{LB}(x, c_j) \le \|x - c_j\|^2$ (eliminating $O(\sqrt{\epsilon})$ residual-norm rounding leakage), seeds the upper bound from the 4 tightest-LB centroids, and evaluates full-$d$ distances *only* on mathematically surviving candidates (resolving any $<10\text{ ppm}$ near-tie in exact FP64). Result: **100.000% bit-exact agreement with FP64 brute force (`0` mismatches)** while pruning **99.5%–99.94%** of all full-$d$ evaluations:

| Dataset (Held-Out Queries, `T=24` 5-run median) | Exact FP32 SGEMM | `Exact All-k PSCS` | Speedup | FLOP Cut | Mismatches vs FP64 Brute | Full-$d$ Evals Pruned |
|---|---:|---:|---:|---:|---:|---:|
| **GIST-500K** (`10K q, d=960, k=4096, d₁=64`) | 86.1 ms | **13.6 ms** | **6.3×** | **11.9×** | **0 / 10,000 (100.000%)** | **99.82%** (`7.5 / 4096` evals) |
| **LLM-Outlier-100K** (`10K q, d=1536, k=2048, d₁=32`) | 70.1 ms | **7.6 ms** | **9.2×** | **27.0×** | **0 / 10,000 (100.000%)** | **99.94%** (`1.25 / 2048` evals) |
| **FMNIST-50K** (`6K q, d=784, k=512, d₁=64`) | 8.5 ms | **3.5 ms** | **2.4×** | **4.7×** | **0 / 6,000 (100.000%)** | **99.53%** (`2.4 / 512` evals) |

*(Also verified `0` mismatches vs FP64 brute force on 50,000 `GIST-500K` + 100,000 `LLM-Outlier-100K` training rows and adversarial duplicates/midpoints/pure-subspace/`+1e5`-shifted stress tests; `sklearn.KMeans.predict()` had `1–2 / 10,000` FP32 rounding mismatches on the same queries.)*

---

### 4. Optional GPU Backend vs Official Meta `TorchEmeans` (NVIDIA Tesla T4, 3-Seed Medians)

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

## How `j-means v3` Works (Plain-English SWE Guide)

Think of clustering `1,000,000` vectors into `16,384` groups like **assigning 1 million houses to 16,384 post offices**:

- **Standard `k-means` (`sklearn`)**: On every pass (25–300 passes), checks **every house against every single post office** (`1M × 16,384` = 16 billion checks per pass).
- **`e-means` (Meta FAIR)**: Updates post offices on the fly in mini-batches and moves unused post offices to crowded neighborhoods, cutting 25–300 passes down to ~5. **Flat `e-means` still checks all 16,384 post offices per pass (and even IVF `e-means` repeats global IVF search on every epoch).**
- **`j-means v3`**: Cuts **both** *how many post offices you check* **and** *how expensive each check is*, using 4 straightforward engineering ideas:

```text
Input X (n × d)
   │
   ├─► [1. Smart Seeding + Cheap 8-bit Prep]   Spread outlier spikes, quantize to INT8 (4× less RAM traffic)
   │        (if d >= 256: compress to 32–64 key dims first — skip full-d global scans completely!)
   │
   ├─► [2. Balanced Adaptive-IVF Global Pass]  Route each point via ~64 coarse "ZIP-code" buckets;
   │        split oversized hub buckets & skip far buckets early; record each point's cluster ID (4 B/pt)
   │
   ├─► [3. Local Neighbor-Graph Polish (VNL)]  Build each centroid's 32–64 nearest neighbors (~10 ms);
   │        group points contiguously by cluster ID -> exact FP32 BLAS matmul on ONLY local neighbors!
   │
   └─► [4. 100% Exact predict() (All-k PSCS)]  Compute exact 32–64D lower bounds across ALL k centroids;
                                               mathematically prune 99.5%–99.94% of full-d checks (0 mismatches vs FP64).
```

1. **ZIP-Code Routing Instead of Scanning Everything (Hub-Splitting Adaptive-IVF)**
   - Rather than comparing a point against all `16,384` centroids, `v3` groups centroids into ~`64` coarse regions first and only searches the nearest few regions.
   - **Balancing fix**: Real data (like word embeddings) has "mega-city" hub buckets that pack 3× more centroids and stall one CPU core while the other 23 sit idle. `v3` automatically splits oversized buckets in half, slices big buckets into 128-query work chunks across OpenMP threads, and short-circuits runner-up buckets whenever the top bucket is already much closer.

2. **Stop Re-Checking the Whole Country (Voronoi-Neighbor Local Refinement — `VNL`)**
   - After 1–2 global passes, a house in Seattle will never jump to a post office in Miami — it only shifts between the ~32–48 post offices next door.
   - `v3` records each point's current cluster ID (`4 bytes/point`), finds each centroid's **32–64 nearest neighbor centroids** (~10 ms), **reorders points into contiguous per-cluster arrays** (100% CPU cache-friendly — no random memory gathers), and runs exact FP32 BLAS matrix multiplies against *only* those local neighbors.
   - **Edge case handled**: If an unused cluster gets moved ("teleported") mid-pass during revival, earlier points still holding its old ID would point across the map. `v3` runs a `< 1 ms` backward redirect sweep at the end of the global pass to repoint them cleanly to their original local neighbor (`0` dead clusters guaranteed).
   - **Result**: Refinement cost drops from `O(n × k)` to **`O(n × 48)` — completely independent of how large `k` gets.**

3. **Cheap 8-Bit Comparisons That Don't Break on Weird Data (`IHCQ`)**
   - During the global pass, vectors are compressed from 32-bit floats to 8-bit integers (`4×` less memory bandwidth, using AVX-512 VNNI / AVX2).
   - Naive `INT8` fails on LLM embeddings (where 1–2 channels are 35× larger than the rest) or shifted data (where `||x - c||²` loses float precision). `v3` subtracts the global mean first and applies a fast, reversible add/subtract mixing pass (signed Walsh–Hadamard) that spreads spike energy evenly across all dimensions before quantizing.

4. **Skip Full-Width Work on Wide Vectors (`Compact Spectral Warm-Start` + `PSCS` Inference)**
   - For high-dimensional vectors (`d = 784–1536`), `v3` runs the global pass in a compact `32`–`64` dim projection, averages the original full-width points per cluster to jump back to full precision for free, and goes straight into exact `VNL` — **never quantizing or globally scanning all 1,536 dimensions**.
   - At inference (`predict()` / `assign()`), `v3` (`v0.3.2`) evaluates exact subspace distances against **all $k$ centroids** in that tiny 32/64-dim sketch and applies an interval-guarded Pythagorean + Cauchy–Schwarz lower bound with FP64 near-tie resolution to **mathematically prune 99.5%–99.94% of full-width distance checks** at **100.000% exact agreement with FP64 brute force** (`0` mismatches, `6.3×–9.2×` faster on `GIST-500K` & `LLM-Outlier`, `2.4×` on `FMNIST-50K`, zero accuracy sacrifice).

![j-means v3 Algorithmic Ablation Ladder](benchmarks/figures/ablation_breakdown.png)

---

## What Has Been Built (Project Summary)

| Area | What's Done & Verified |
|---|---|
| **Core C++17 / OpenMP Engine** | Zero-dependency native C++17 extension ([`jmeans_kernels.cpp`](jmeans/_csrc/jmeans_kernels.cpp)) compiling warning-free (`-Wall -Wextra -Werror`) across 3 automatic SIMD tiers: **`AVX-512 VNNI`** $\to$ **`AVX2`** $\to$ **portable Scalar C++**. |
| **1-Line `scikit-learn` Drop-In** | Full [`jmeans.KMeans`](jmeans/sklearn_api.py) estimator supporting `fit`, `predict`, `fit_predict`, `transform`, `score`, `Pipeline`, `GridSearchCV`, `clone()`, `pickle`, `float32`/`float64`, and `n_jobs`. Passes **all 51 strict `sklearn` `check_estimator` checks × 4 configs** ([`test_sklearn_dropin.py`](tests/test_sklearn_dropin.py)). |
| **`v2` $\to$ `v3` Algorithmic Leap (`v0.3.2`)** | Added `VNL` ($O(nkd) \to O(nMd)$ local refinement + exact chronological teleport remap), hub-splitting adaptive-margin IVF with work-chunked threading, block-32/64 compact spectral warm-start, **100%-exact All-$k$ `PSCS`** inference (`0` mismatches vs FP64 brute force, `99.5%–99.94%` pruned, `6.3×–9.2×` faster), OpenMP C++ centered `float32`/`float64` `predict()`, and an automatic zero-padding exact-FP32 fast path for low-$d$ (`d < 24`), small-$k$ (`k <= 64`), and `1e8` mixed-scale tabular inputs (`eff_dim < 3.0`) — delivering **51×–227× over `sklearn.KMeans`**, **5×–29.8× iso-MSE over C++ `e-means-v2`**, and `dead = 0` everywhere on CPU. |
| **Prior Art & Attribution** | Builds directly on Meta FAIR's [`e-means`](https://e-means.github.io/) (Bessa et al. 2026) EMA + scaling laws; extends neighbor-pruned clustering (Wang et al. CVPR 2012; Deng & Zhao ICDE 2018; Yinyang ICML 2015) with cluster-contiguous BLAS `sgemm` + chronological teleport remap, dynamic hub splitting (SPANN, NeurIPS 2021), and randomized Hadamard / orthogonal-residual bounds (FJLT 2006; QuIP#/QuaRot 2024; RaBitQ SIGMOD 2024). *(Distinct from Hansen & Mladenović's 2001 J-Means local-search heuristic.)* |
| **Optional CUDA GPU Backend** | PyTorch + Triton + cuBLAS Tensor Core engine ([`jmeans_gpu.py`](jmeans/jmeans_gpu.py)) verified on NVIDIA Tesla T4 against official Meta `TorchEmeans` (**1.3×–2.4× faster** than Meta FP16, **4.1×–7.2× faster** than Meta FP32-in, immune to shifted-cone collapse). |
| **Reproducible Benchmarks, Visuals & CI** | Full 3-seed CPU benchmarks ([`results.json`](benchmarks/results.json)), `sklearn` drop-in suite ([`sklearn_results.json`](benchmarks/sklearn_results.json)), GPU logs ([`gpu_results.json`](benchmarks/gpu_results.json)), two animated GIFs + three figures, installable `v0.3.2` wheel (`uv build`), 6 adversarial C++/ISA test groups (including 100% FP64 exactness assertions), and green GitHub Actions CI on Python 3.10 & 3.12. |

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

For direct zero-overhead access to the C++17 / CUDA `j-means v3` engine on contiguous `float32` arrays:

```python
from jmeans import JMeans

jm = JMeans(d=128, k=2048, effort="balanced", seed=42)
centroids, labels = jm.train(x_f32)            # float32 (k, d), int64 (n,)
sq_dists, new_labels = jm.assign(x_test_f32)   # float32 (m,),   int64 (m,)
```

---

## Testing & Reproducibility

```bash
# 1. Official scikit-learn check_estimator suite (51 strict checks x 4 configs) + drop-in tests
GOMP_SPINCOUNT=0 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python tests/test_sklearn_dropin.py

# 2. Adversarial numerical, v3 (VNL/PSCS/block-32) & 3-tier SIMD ISA equivalence tests
GOMP_SPINCOUNT=0 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python tests/test_jmeans.py

# 3. Regenerate plots & animated GIFs from verified data
python benchmarks/plot_results.py
python benchmarks/make_clustering_gif.py
python benchmarks/make_speed_gif.py

# 4. Build source distribution and binary wheel
uv build
```

All benchmark logs and visual assets are versioned in the repository:
- Raw JSON results: [`benchmarks/sklearn_results.json`](benchmarks/sklearn_results.json), [`benchmarks/results.json`](benchmarks/results.json), [`benchmarks/gpu_results.json`](benchmarks/gpu_results.json)
- Figures & Animations: [`benchmarks/figures/clustering_steps.gif`](benchmarks/figures/clustering_steps.gif), [`benchmarks/figures/speed_race.gif`](benchmarks/figures/speed_race.gif), [`benchmarks/figures/speedup_summary.png`](benchmarks/figures/speedup_summary.png), [`benchmarks/figures/pareto_large_scale.png`](benchmarks/figures/pareto_large_scale.png), [`benchmarks/figures/ablation_breakdown.png`](benchmarks/figures/ablation_breakdown.png)

---

## License

Released under the MIT License — see [`LICENSE`](LICENSE) for details.
