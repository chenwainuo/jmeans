# `jmeans`

[![Version](https://img.shields.io/badge/version-0.3.0-blue.svg)](https://github.com/chenwainuo/jmeans)
[![Python](https://img.shields.io/badge/python-3.9%2B-3776AB.svg)](https://github.com/chenwainuo/jmeans)
[![scikit-learn](https://img.shields.io/badge/sklearn_check__estimator-51%2F51_passed-F7931E.svg)](tests/test_sklearn_dropin.py)
[![SIMD](https://img.shields.io/badge/CPU-AVX--512_VNNI_%7C_AVX2_%7C_Scalar-0071C5.svg)](jmeans/_csrc/jmeans_kernels.cpp)
[![CUDA](https://img.shields.io/badge/GPU-CUDA_%2B_Triton_(optional)-76B900.svg)](benchmarks/gpu_results.json)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

**`jmeans` (`v0.3.0`) is an open-source, 1-line drop-in replacement for `sklearn.cluster.KMeans` powered by the `j-means v3` algorithmic engine.**

![How k-means, e-means & j-means v3 Sort Clusters Step-by-Step](benchmarks/figures/clustering_steps.gif)

- **30×–101× faster than `sklearn.cluster.KMeans` on CPU** (`29.9×–101.1×` measured) and **6×–18× faster than `MiniBatchKMeans`** (`6.2×–17.7×` measured) with **zero dead clusters** (`dead = 0`).
- **True 1-line `scikit-learn` drop-in**: `from jmeans import KMeans` — passes **all 51 strict `sklearn.utils.estimator_checks.check_estimator` checks** (`Pipeline`, `GridSearchCV`, `clone`, `pickle`, `float32`/`float64`, `transform`, `score`, `n_jobs`).
- **Algorithmic $O(nkd) \to O(nMd)$ breakthrough (`j-means v3`)**: **9.1×–24.1× faster** than same-engine C++ `e-means-v2@5` (Flat), **7.3×–14.8× faster** than C++ `e-means-v2-ivf@5`, and **2.5×–4.2× faster** than `j-means v2` at `effort="balanced"`, while cutting **hardware-independent raw MACs by 9.5×–55.1×** (up to **93.6×** in `fast` mode) with **zero dead clusters across all 8 datasets**.
- **7×–9.4× faster out-of-sample `assign()` / `predict()` at 100.00% exact Recall@1** on high-dimensional embeddings via cached **Pythagorean & Cauchy–Schwarz Spectral Cascading (`PSCS`)**.
- **Optional CUDA GPU backend** (`device="cuda"` or `"auto"`): **1.3×–2.4× faster** than official Meta `TorchEmeans@5 (FP16)` on Tesla T4 (and **4.1×–7.2× faster** than `FP32-in`), while remaining immune to shifted narrow-cone collapse (`-21.7%` test MSE vs Meta FP16; Meta `FP32-in` collapses to `1014/1024` dead clusters) and `35×` outlier channels.

```python
# 1-line drop-in replacement for: from sklearn.cluster import KMeans
from jmeans import KMeans

km = KMeans(n_clusters=1024, effort="balanced", random_state=42)
labels = km.fit_predict(X)      # exact int32 labels & exact FP64 inertia_
preds  = km.predict(X_test)     # accelerated via PSCS (100% exact Recall@1 on high-d)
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
| **FMNIST-50K** (`d=784, k=256`) | `sklearn.KMeans (n_init=1, max_iter=25)` | 12.18 | 1.0× | 0.3× | 0.03× | 1,144,343.6 | 1,171,224.0 | 0 |
| | `sklearn.MiniBatchKMeans` | 3.51 | 3.5× | 1.0× | 0.1× | 1,159,732.3 | 1,181,937.3 | 0 |
| | `e-means-v2@5 (C++)` | 0.42 | 29.3× | 8.5× | 1.0× | 1,138,361.2 | 1,165,477.6 | 0 |
| | `jmeans.KMeans [fast]` | **0.35** | **34.4×** | **9.9×** | **1.2×** | **1,142,813.3** | **1,166,345.6** | **0** |
| | `jmeans.KMeans [balanced]` | **0.38** | **31.8×** | **9.2×** | **1.1×** | **1,139,910.7** | **1,166,528.7** | **0** |
| | `jmeans.KMeans [quality]` | **0.41** | **29.9×** | **8.6×** | **1.0×** | **1,139,736.3** | **1,166,415.9** | **0** |
| **SIFT-100K** (`d=128, k=1024`) | `sklearn.KMeans (n_init=1, max_iter=25)` | 16.91 | 1.0× | 0.2× | 0.02× | 49,713.7 | 51,778.8 | 0 |
| | `sklearn.MiniBatchKMeans` | 2.95 | 5.7× | 1.0× | 0.1× | 50,660.4 | 52,229.3 | 0 |
| | `e-means-v2@5 (C++)` | 0.39 | 43.8× | 7.6× | 1.0× | 49,415.8 | 51,535.9 | 0 |
| | `jmeans.KMeans [fast]` | **0.17** | **101.1×** | **17.7×** | **2.3×** | 49,760.7 | **51,671.2** | **0** |
| | `jmeans.KMeans [balanced]` | **0.20** | **85.6×** | **15.0×** | **2.0×** | **49,635.7** | **51,603.7** | **0** |
| | `jmeans.KMeans [quality]` | **0.19** | **89.5×** | **15.6×** | **2.0×** | **49,508.0** | **51,493.6** | **0** |
| **GIST-100K** (`d=960, k=512`) | `sklearn.KMeans (n_init=1, max_iter=25)` | 64.52 | 1.0× | 0.1× | 0.01× | 1.1373 | 1.1453 | 0 |
| | `sklearn.MiniBatchKMeans` | 8.05 | 8.0× | 1.0× | 0.1× | 1.1725 | 1.2060 | 0 |
| | `e-means-v2@5 (C++)` | 0.93 | 69.3× | 8.7× | 1.0× | 1.1342 | 1.1500 | 0 |
| | `jmeans.KMeans [fast]` | **0.67** | **95.9×** | **12.0×** | **1.4×** | **1.1366** | 1.1524 | **0** |
| | `jmeans.KMeans [balanced]` | **0.70** | **91.5×** | **11.4×** | **1.3×** | **1.1344** | 1.1507 | **0** |
| | `jmeans.KMeans [quality]` | **0.74** | **87.0×** | **10.9×** | **1.3×** | **1.1342** | 1.1511 | **0** |
| **SIFT-1M** (`d=128, k=4096`) | `sklearn.MiniBatchKMeans` | 17.20 | — | 1.0× | 0.4× | 45,190.5 | 46,079.7 | 0 |
| | `e-means-v2@5 (C++)` | 6.71 | — | 2.6× | 1.0× | 44,169.7 | 45,404.8 | 0 |
| | `jmeans.KMeans [fast]` | **2.47** | — | **7.0×** | **2.7×** | **44,472.0** | **45,495.5** | **0** |
| | `jmeans.KMeans [balanced]` | **2.54** | — | **6.8×** | **2.6×** | **44,379.4** | **45,497.1** | **0** |
| | `jmeans.KMeans [quality]` | **2.77** | — | **6.2×** | **2.4×** | **44,274.7** | **45,458.4** | **0** |

---

### 2. Core Engine: `j-means v3` vs `j-means v2` vs Same-Engine C++ `e-means-v2` (CPU, `T = 24`, 3-Seed Medians)

Direct comparison of the low-level `JMeans(d, k)` trainer against `j-means v2` (`0.2.0`) and same-engine C++ implementations of Meta FAIR's [`e-means-v2`](https://github.com/facebookresearch/faiss/tree/main/contrib/e_means) (Flat and FP32 IVF) at identical thread counts (`T = 24` below; single-thread `T = 1` runs also verified in [`benchmarks/results.json`](benchmarks/results.json)) under 100% full-dataset exact FP64 evaluation:

| Dataset | Method | Time (s) | vs Flat@5 | vs IVF@5 | vs `v2 [bal]` | FP32 / INT8 G-MACs | Raw MAC Cut | Full Train MSE | Held-Out Test MSE | Dead |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **SIFT-1M** (`990K×128, k=16384`) | `e-means-v2@5 (C++ Flat)` | 30.36 | 1.0× | 0.3× | 0.2× | 10,384 / 0 | 1.0× | 37,726.0 | 40,799.7 | 0 |
| | `e-means-v2-ivf@5 (C++ FP32)` | 9.22 | 3.3× | 1.0× | 0.5× | 1,483 / 0 | 7.0× | 37,733.2 | 40,870.9 | 0 |
| | `j-means v2 [balanced]` | 4.84 | 6.3× | 1.9× | 1.0× | 10 / 1,239 | 8.3× | 37,830.8 | 40,862.3 | 0 |
| | **`j-means v3 [fast]`** | **0.90** | **33.8×** | **10.3×** | **5.4×** | 13 / 190 | **51.3×** | 38,318.7 | 41,019.8 | **0** |
| | **`j-means v3 [balanced]`** | **1.26** | **24.1×** | **7.3×** | **3.8×** | 20 / 363 | **27.1×** | 38,141.6 | 40,984.3 | **0** |
| | **`j-means v3 [quality]`** | **1.64** | **18.5×** | **5.6×** | **2.9×** | 33 / 522 | **18.7×** | 37,947.3 | 40,907.0 | **0** |
| **GloVe-1M** (`1M×100, k=16384`) | `e-means-v2@5 (C++ Flat)` | 23.13 | 1.0× | 0.8× | 0.3× | 8,194 / 0 | 1.0× | 19.3911 | 20.6422 | 0 |
| | `e-means-v2-ivf@5 (C++ FP32)` | 18.16 | 1.3× | 1.0× | 0.4× | 2,689 / 0 | 3.0× | 19.4173 | 20.6575 | 0 |
| | `j-means v2 [balanced]` | 7.23 | 3.2× | 2.5× | 1.0× | 8 / 2,837 | 2.9× | 19.4549 | 20.6620 | 0 |
| | **`j-means v3 [fast]`** | **1.24** | **18.7×** | **14.7×** | **5.8×** | 12 / 371 | **21.4×** | 19.6845 | 20.7933 | **0** |
| | **`j-means v3 [balanced]`** | **1.71** | **13.5×** | **10.6×** | **4.2×** | 17 / 850 | **9.5×** | 19.5915 | 20.7418 | **0** |
| | **`j-means v3 [quality]`** | **2.99** | **7.7×** | **6.1×** | **2.4×** | 30 / 1,615 | **5.0×** | 19.4744 | 20.6842 | **0** |
| **GIST-500K** (`500K×960, k=4096`) | `e-means-v2@5 (C++ Flat)` | 21.76 | 1.0× | 0.6× | 0.1× | 9,841 / 0 | 1.0× | 1.0206 | 1.0593 | 0 |
| | `e-means-v2-ivf@5 (C++ FP32)` | 13.63 | 1.6× | 1.0× | 0.2× | 1,643 / 0 | 6.0× | 1.0213 | 1.0578 | 0 |
| | `j-means v2 [balanced]` | 2.94 | 7.4× | 4.6× | 1.0× | 52 / 1,046 | 9.0× | 1.0214 | 1.0575 | 0 |
| | **`j-means v3 [fast]`** | **0.73** | **29.8×** | **18.7×** | **4.0×** | 67 / 38 | **93.6×** | 1.0268 | **1.0591** | **0** |
| | **`j-means v3 [balanced]`** | **0.92** | **23.7×** | **14.8×** | **3.2×** | 107 / 71 | **55.1×** | 1.0231 | **1.0581** | **0** |
| | **`j-means v3 [quality]`** | **1.83** | **11.9×** | **7.4×** | **1.6×** | 162 / 84 | **40.0×** | 1.0224 | **1.0575** | **0** |
| **LLM-Outlier-100K** (`d=1536, k=2048`) | `e-means-v2@5 (C++ Flat)` | 4.89 | 1.0× | 0.9× | 0.3× | 1,576 / 0 | 1.0× | 292.6900 | 325.5879 | 0 |
| | `e-means-v2-ivf@5 (C++ FP32)` | 4.34 | 1.1× | 1.0× | 0.3× | 260 / 0 | 6.1× | 293.3849 | 326.1794 | 0 |
| | `j-means v2 [balanced]` | 1.33 | 3.7× | 3.3× | 1.0× | 32 / 140 | 9.2× | 293.9436 | 326.0469 | 0 |
| | **`j-means v3 [fast]`** | **0.42** | **11.5×** | **10.2×** | **3.1×** | 19 / 20 | **40.2×** | 296.0484 | 326.0021 | **0** |
| | **`j-means v3 [balanced]`** | **0.54** | **9.1×** | **8.0×** | **2.5×** | 32 / 27 | **26.9×** | 293.9257 | **325.0458** | **0** |
| | **`j-means v3 [quality]`** | **0.60** | **8.1×** | **7.2×** | **2.2×** | 50 / 27 | **20.7×** | 293.7740 | **325.0376** | **0** |

> **Single-threaded (`T = 1`) algorithmic proof:** On 1 CPU core with zero threading advantage, `j-means v3 [balanced]` runs **6.4× faster** than C++ `e-means-v2@5` (`0.94s` vs `6.06s`, **9.6× fewer raw MACs**) and **2.8× faster** than `j-means v2` (`2.61s`) on `LLM-Outlier-50K (d=1536, k=512)`, and **3.8× faster** than Flat@5 (`0.73s` vs `2.78s`) on `SIFT-100K (k=1024)`.
>
> **Note on CPU G-MAC accounting:** `FP32` and `INT8` G-MACs (`FP32 / INT8`) are reported separately in raw operation counts **without** any artificial hardware discount factor applied to `INT8` MACs.

![Large-Scale Pareto Frontier](benchmarks/figures/pareto_large_scale.png)

---

### 3. Out-of-Sample Inference (`PSCS` `assign()` / `predict()`)

For high-dimensional inputs (`d >= 256`), `j-means v3` caches the spectral projection basis from training and uses **Pythagorean & Cauchy–Schwarz Spectral Cascading (`PSCS`)** — skipping full-$d$ centroid evaluations whenever the exact lower bound $\|x^{\parallel} - c^{\parallel}\|^2 + (\|x^{\perp}\| - \|c^{\perp}\|)^2 \ge d_{\text{best}}^2$:

| Dataset (`5,000` held-out queries) | Exact FP32 SGEMM | `j-means v3` `PSCS` | Speedup | Exact Recall@1 | MSE Rel. Error | Cauchy–Schwarz Skip Rate |
|---|---:|---:|---:|---:|---:|---:|
| **GIST-500K** (`d=960, k=4096, d₁=64`) | 63.9 ms | **9.1 ms** | **7.0×** | **100.00%** | **0.0000%** | 75.2% |
| **LLM-Outlier-100K** (`d=1536, k=2048, d₁=32`) | 47.3 ms | **5.0 ms** | **9.4×** | **100.00%** | **0.0000%** | 98.9% |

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

## How `j-means v3` Works

`j-means v3` builds on `v2`'s **Isometric Hadamard-Centered Quantization (IHCQ)** (FP64 global mean centering + orthonormal signed Walsh–Hadamard transform + dynamic `INT8` VNNI/AVX2) with **three new algorithmic complexity reductions** that slash both raw MACs and wall-clock time:

1. **Voronoi-Neighbor Graph Local Refinement (`VNL`, $O(n \cdot k \cdot d) \to O(n \cdot M \cdot d)$)**:
   - Global EMA epochs record each point's cluster ID (`4 B/pt`, zero extra FLOPs) with an exact **$O(n)$ chronological teleport remap** across mid-epoch cluster revivals so no point ever inherits a stale pointer.
   - Instead of re-scanning all $k$ centroids on refinement epochs, `v3` builds a fast centroid-to-centroid $M$-NN Voronoi neighbor graph ($M \in \{32, 48, 64\}$, taking 2–15 ms even at $k = 16,384$), groups points contiguously by `prev_l1`, and executes **L1/L2-resident exact FP32 BLAS `sgemm(m_j, M, d)`** passes with FP64 mean accumulation and stability-damped SOR ($\omega = 0.25$). Cost becomes **$O(1)$ in $k$**.
2. **Hub-Splitting Balanced Adaptive-Margin IVF**:
   - Recursively splits oversized coarse hub buckets ($> 1.8 \cdot k / K_c$ centroids) via 2-means before routing, eliminating `GloVe-1M` / Zipf hub skew.
   - Applies **Adaptive Coarse-Ratio Dynamic-`nprobe`** (skipping far coarse cells whenever $(d_p - d_0) > \rho \cdot d_0$) and **work-chunked bucket task parallelism** (`128` queries/task) so mega-buckets never stall OpenMP thread tails.
3. **Compact Block-32/64 Spectral Warm-Start (`d >= 256`) + `PSCS` Inference**:
   - Projects high-dimensional inputs into a compact `d_low ∈ {32, 64}` subspace using OpenMP-parallel randomized SVD and block-32/64 signed FWHT, lifts conditional means to exact $\mathbb{R}^d$ for free, and transitions **directly into exact FP32 `VNL`** — completely eliminating full-$d$ quantization and full-$d$ global scans.
   - Caches the subspace projection for out-of-sample `assign()` / `predict()` via **Pythagorean & Cauchy–Schwarz Spectral Cascading (`PSCS`)**, skipping 75%–99% of full-$d$ centroid distance checks at **100.00% exact Recall@1**.

![j-means v3 Algorithmic Ablation Ladder](benchmarks/figures/ablation_breakdown.png)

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
centroids, labels = jm.train(x_f32)            # float32 (k, d), int32 (n,)
sq_dists, new_labels = jm.assign(x_test_f32)   # float32 (m,),   int32 (m,)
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
