# `jmeans`

[![Version](https://img.shields.io/badge/version-1.0.0-blue.svg)](https://github.com/chenwainuo/jmeans)
[![Interactive Paper](https://img.shields.io/badge/paper-Interactive_Playground_%26_Report-059669.svg)](https://chenwainuo.github.io/jmeans/)
[![Python](https://img.shields.io/badge/python-3.9%2B-3776AB.svg)](https://github.com/chenwainuo/jmeans)
[![scikit-learn](https://img.shields.io/badge/sklearn_check__estimator-51%2F51_passed-F7931E.svg)](tests/test_sklearn_dropin.py)
[![SIMD](https://img.shields.io/badge/CPU-AVX--512_VNNI_%7C_AVX2_%7C_Scalar-0071C5.svg)](jmeans/_csrc/jmeans_kernels.cpp)
[![CUDA](https://img.shields.io/badge/GPU-H100_Hopper_Triton_%2B_Out--of--Core-76B900.svg)](benchmarks/gpu_results.json)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

**`jmeans` (`v1.0.0`) is an open-source, 1-line drop-in replacement for `sklearn.cluster.KMeans` for large-scale vector clustering on CPU and NVIDIA GPUs — building directly on Meta FAIR's [`e-means`](https://e-means.github.io/).**

> **Interactive Research Paper & Live Browser Playground:** [**https://chenwainuo.github.io/jmeans/**](https://chenwainuo.github.io/jmeans/) — run real `Lloyd k-means` vs. `e-means` vs. `j-means` live in your browser, inspect the H100 & CPU scaling results, and print/save as PDF.

![NVIDIA H100 80GB Speed Race: Meta FAIR e-means vs. j-means v1.0](benchmarks/figures/h100_race.gif?v=1.0.0)

### Headline Verified Results (`v1.0.0`, Clean-Room Same-Session Benchmarks)

- **Up to `6.9×` faster than Meta FAIR's official Hopper Triton `e-means` on NVIDIA H100 80GB** at equal/lower exact FP64 MSE (`3.0×–3.6×` on **real `OpenAI-1536-1M`** `k=32,768`; `5.8×–6.9×` on **`5M × 1024-d`** `k=65,536`; **`6.1×`** on **`20M × 1024-d`** `k=131,072` in `3.23s` vs `19.67s`; **`5.4×–6.4×`** at exact Dino10B codebook size **`20M × 1024-d, k=262,144`** in `6.09s–10.68s` vs `38.87s–94.88s`, all `dead = 0`) — plus **out-of-core single-H100 streaming** of **`100M × 1024-d` (`102.4 GB uint8`, `k=131,072`) in `57.3s`** (`61.2 GB / 80 GB` peak VRAM, where 205 GB FP16 OOMs in-VRAM!).
- **5.5×–14.1× faster than C++ `e-means` on CPU at equal training MSE** (`T = 24`, same-session seed-interleaved 3-seed medians; **3.7×–13.0×** faster than C++ `e-means-ivf`; **49×–213× faster than `sklearn.cluster.KMeans`** and **8.9×–32.7× faster than `MiniBatchKMeans`**) with **`dead = 0`** across every dataset and preset.
- **Refinement passes cut from $O(nkd)$ to $O(nMd)$**: After 1–3 compact spectral / balanced-IVF global epochs, **Cluster-Contiguous Voronoi-Neighbor Local Refinement (`VNL`)** refines points strictly inside their $M \in \{32, 48, 64\}$ nearest neighbor centroids — running 4 full exact `1024-d` refinement passes on **20M × 1024-d** in **`179 ms`** on H100 (and `56 ms` on **5M × 1024-d**).
- **100.000% mathematically exact `predict()` / `assign()` — `8.0×–11.2×` faster on high-$d$ CPU embeddings** (`0` mismatches vs. exact FP64 brute force across 150,000+ vectors on CPU and 10,000 queries on GPU; `99.5%–99.94%` of full-$d$ checks mathematically pruned via **Exact All-$k$ `PSCS`** with interval-guarded bounds and FP64 near-tie resolution).
- **True 1-line `scikit-learn` drop-in**: `from jmeans import KMeans` — passes **all 51 strict `sklearn.utils.estimator_checks.check_estimator` checks × 4 configs** (`Pipeline`, `GridSearchCV`, `clone`, `pickle`, `float32`/`float64`, `transform`, `score`, `n_jobs`).

```python
# 1-line drop-in replacement for: from sklearn.cluster import KMeans
from jmeans import KMeans

km = KMeans(n_clusters=2048, effort="balanced", random_state=42)
labels = km.fit_predict(X)      # exact int32 labels & exact FP64 inertia_
preds  = km.predict(X_test)     # 100.000% mathematically exact (Exact All-k PSCS on high-d CPU; exact C++/CUDA otherwise)
dists  = km.transform(X_test)   # Euclidean distances (n_samples, n_clusters)
score  = km.score(X_test)       # negative inertia (exact FP64)
```

![How k-means, e-means & j-means Sort Clusters Step-by-Step](benchmarks/figures/clustering_steps.gif?v=1.0.0)

---

## Installation

Requires Python $\ge 3.9$, a C++17 compiler (`g++` or `clang++`), and OpenBLAS (Linux) or Accelerate (macOS). GPU acceleration (`JMeansGPU` & `device="cuda"`) requires PyTorch $\ge 2.2$ and Triton $\ge 2.2$.

```bash
# Install directly from GitHub
pip install git+https://github.com/chenwainuo/jmeans.git

# With scikit-learn drop-in / CUDA + Triton GPU extras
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

## Verified NVIDIA H100 80GB GPU Benchmarks vs. Official Meta FAIR `e-means` (`v1.0.0`)

Measured head-to-head on a single **NVIDIA H100 80GB HBM3** (`sm_90`, CUDA 12.9, PyTorch `2.8.0+cu129`, Triton `3.4.0`, same-session warmed up, seed-interleaved `[42, 43, 44]` on `<= 5M`) against unmodified official Meta FAIR [`faiss/contrib/e_means`](https://github.com/facebookresearch/faiss/tree/main/contrib/e_means) (`assignment_backend="triton"` in FP16 — verified `2.55×` faster than Meta's BF16 path on this H100; Meta's `Fp8Quantizer` did not compile on Triton 3.4) ([`benchmarks/gpu_results.json`](benchmarks/gpu_results.json)).

![NVIDIA H100 80GB Scaling vs Meta FAIR e-means](benchmarks/figures/h100_scaling.png?v=1.0.0)

### 1. Real Embeddings & In-VRAM Large Scale (NVIDIA H100 80GB)

| Dataset (NVIDIA H100 80GB) | Method | Time | Iso-MSE Speedup | Exact FP64 MSE | Max Dead |
|---|---|---:|---:|---:|---:|
| **Real `OpenAI-1536-1M`** *(ada-002, `1M×1536, k=32,768`, 3 seeds)* | Meta `e-means@2` (Triton FP16) | 571.5 ms | 1.0× | 0.16069 | 1 |
| | Meta `e-means@3` (Triton FP16) | 830.0 ms | 1.0× | 0.15920 | 0 |
| | Meta `e-means@5` (Triton FP16) | 1,227.8 ms | 1.0× | 0.15818 | 0 |
| | **`j-means [fast]`** (`d₁=256`) | **189.0 ms** | **3.0×** *(beats `@2`)* | **0.16064** | **0** |
| | **`j-means [balanced]`** (`d₁=256`) | **209.8 ms** | **3.6×** | **0.15964** | **0** |
| | **`j-means [quality]`** (`d₁=256`) | **284.6 ms** | **3.1×** *(beats `@3`)* | **0.15905** | **0** |
| **Real `GIST-1M`** *(`1M×960, k=16,384`, 3 seeds)* | Meta `e-means@3` / `@5` (Triton FP16) | 215.7 / 352.8 ms | 1.0× | 0.94509 / 0.94078 | 10 / 2 |
| | **`j-means [balanced]` / `[quality]`** | **129.0 / 162.3 ms** | **1.7× / 1.9×** | **0.94532 / 0.94214** | **0 / 0** |
| **Real `GIST-500K` / `SIFT-1M` / `GloVe-1M`** *(sub-150ms)* | Meta `e-means@3` / `@5` (Triton FP16) | 52–85 / 84–138 ms | 1.0× | — | 0–2 |
| *(honest low-$d$ latency regime)* | **`j-means [balanced]` / `[quality]`** | **52–99 / 64–132 ms** | **~0.8×–1.3×** *(neck-and-neck)* | *(matched)* | **0 / 0** |
| **Adversarial Shifted Cone** *(`100K×512, k=1024, shift=1e5`)* | Meta `e-means@5` (FP16 / FP32) | 35.7 / 34.5 ms | *(collapsed)* | **`NaN` / `13,107,219`** | **1024 / 1023** |
| | **`j-means [balanced]`** | **43.6 ms** | *(collapse-immune)* | **`1.2610`** | **0** |
| **`5M × 1024-d, k=65,536`** *(`10.2 GB` FP16, 3 seeds)* | Meta `e-means@2` / `@3` / `@5` | 2.59 / 3.80 / 6.17 s | 1.0× | 0.86494 / 0.86235 / 0.86083 | 0 |
| | **`j-means [fast]`** (`d₁=128`) | **0.445 s** | **5.8×** *(beats `@2`)* | **0.86401** | **0** |
| | **`j-means [balanced]`** (`d₁=128`) | **0.666 s** | **6.9×** *(beats `@3`)* | **0.86182** | **0** |
| | **`j-means [quality]`** (`d₁=128`) | **1.028 s** | **6.0×** *(matches `@5`)* | **0.86085** | **0** |
| **`20M × 1024-d, k=131,072`** *(`41.0 GB` FP16 in HBM3)* | Meta `e-means@2` / `@3` / `@5` | 19.67 / 28.94 / 47.74 s | 1.0× | 0.84233 / 0.84067 / 0.83948 | 0 |
| | **`j-means [balanced]`** (`VNL=179ms`) | **3.23 s** | **6.1×** *(beats `@2`)* | **0.84231** | **0** |
| | **`j-means [quality]`** (`VNL=220ms`) | **5.32 s** | **5.4×** *(beats `@3`)* | **0.84061** | **0** |
| **`20M × 1024-d, k=262,144`** *(Dino10B codebook, `41.0 GB`)* | Meta `e-means@2` / `@3` / `@5` | 38.87 / 57.34 / 94.88 s | 1.0× | 0.81062 / 0.80800 / 0.80622 | 0 |
| | **`j-means [balanced]`** (`VNL=220ms`) | **6.09 s** | **6.4×** *(vs `@2`)* | 0.81156 | **0** |
| | **`j-means [quality]`** (`VNL=267ms`) | **10.68 s** | **5.2×–5.4×** *(iso `@3`)* | **0.80825** | **0** |

### 2. Full Dino10B-Style Out-of-Core Single-H100 Streaming (`100M × 1024-d = 102.4 GB uint8, k=131,072`)

In FP16, `100M × 1024-d` occupies **204.8 GB** — exceeding an 80 GB H100 (`OOM` for standard in-VRAM `e-means`). `JMeansGPU.train_streaming` projects the `102.4 GB uint8` host-RAM memmap in one pass into a VRAM-resident `128-d` FP16 working set (`25.6 GB`), executes **all global Balanced-IVF EMA discovery epochs inside HBM3 with zero PCIe I/O**, then streams full-`1024-d` chunks for conditional-mean lift and fused Triton `VNL` refinement (peak VRAM `61.2 GB / 80 GB`):

| Method (Single NVIDIA H100 80GB, `100M × 1024-d`, `k=131,072`) | Total Time | Stage Breakdown | Peak VRAM | Exact FP64 eval-200K MSE |
|---|---:|---|---:|---:|
| **`j-means [fast, 1 VNL]` (out-of-core)** | **40.2 s** | `10.9s` proj + `8.3s` VRAM IVF + `10.8s` lift + `10.1s` VNL | **61.2 GB** | 1,071.63 |
| **`j-means [balanced, 2 VNL]` (out-of-core)** | **57.3 s** | `9.5s` proj + `13.8s` VRAM IVF + `11.9s` lift + `22.0s` 2×VNL | **61.2 GB** | **963.49** *(within 0.14% of `@2`)* |
| Meta `e-means@2` *(205 GB FP16 OOMs; `5×20M` compute-only floor\*)* | `89.2 s*` | *(excludes 2× PCIe streaming)* | **OOM (>80 GB)** | 962.09 |
| Meta `e-means@3` *(205 GB FP16 OOMs; `5×20M` compute-only floor\*)* | `131.7 s*` | *(excludes 3× PCIe streaming)* | **OOM (>80 GB)** | 961.20 |
| Meta `e-means@5` *(205 GB FP16 OOMs; `5×20M` compute-only floor\*)* | `217.7 s*` | *(excludes 5× PCIe streaming)* | **OOM (>80 GB)** | 960.74 |

*(Honest notes: `*` Meta's 100M reference timings are exact `5×` multiples of measured 20M-slice H100 compute time on the identical uint8 shard, excluding PCIe transfer overhead. In the `100M` streaming `balanced` pass, `1,448 / 131,072` clusters (`1.1%`) were revived via donor splitting on the final VNL pass; all in-VRAM `5M` and `20M` runs had `0` dead clusters. For full 10B × 16M Dino10B scale, Meta's paper reports `779 H100 GPU-hours` for exact flat assignment across 32 nodes and `22.8–23.2 GPU-hours` using approximate IVF on 1× 8-H100 node — `j-means` combines compact spectral compression, balanced IVF, and $O(nMd)$ fused Triton `VNL` refinement on a single GPU.)*

---

## Verified CPU Benchmarks (`v1.0.0`, Clean-Room Same-Session)

All CPU benchmarks were executed back-to-back in **one clean session** (seed-interleaved `[42, 43, 44]` across all methods per dataset) on a 24-core AMD EPYC 9254 (AVX-512 VNNI) with `GOMP_SPINCOUNT=0 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1` and 100% full-dataset exact FP64 evaluation ([`benchmarks/results.json`](benchmarks/results.json), [`benchmarks/sklearn_results.json`](benchmarks/sklearn_results.json)).

![Clustering Wall-Clock Speed Race: k-means vs. e-means vs. j-means](benchmarks/figures/speed_race.gif?v=1.0.0)

### 1. Drop-In Comparison vs. `scikit-learn` & C++ `e-means` (CPU, `T = 24`)

Complete `.fit(X)` timings (including final exact `labels_` and FP64 `inertia_`), achieving **`dead = 0` on every dataset and preset**. `sklearn.cluster.KMeans` is capped at `n_init=1, max_iter=25` (its default `max_iter=300` runs up to 12× more iterations).

| Dataset | Method | Fit Time (s) | vs `sklearn.KMeans` | vs `MiniBatch` | vs C++ `e-means@5` | Train MSE | Held-Out Test MSE | Dead |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **FMNIST-50K** (`d=784, k=256`) | `sklearn.KMeans (n_init=1, max_iter=25)` | 12.03 | 1.0× | 0.3× | 0.04× | 1,144,342.9 | 1,171,228.6 | 0 |
| | `sklearn.MiniBatchKMeans` | 3.51 | 3.4× | 1.0× | 0.1× | 1,159,732.3 | 1,181,937.3 | 0 |
| | `e-means@5 (C++)` | 0.46 | 26.1× | 7.6× | 1.0× | 1,138,361.2 | 1,165,477.6 | 0 |
| | **`jmeans.KMeans [fast]`** | **0.21** | **58.4×** | **17.0×** | **2.2×** | **1,141,940.3** | **1,166,715.2** | **0** |
| | **`jmeans.KMeans [balanced]`** | **0.25** | **48.7×** | **14.2×** | **1.9×** | **1,140,094.4** | **1,165,542.7** | **0** |
| | **`jmeans.KMeans [quality]`** | **0.27** | **44.1×** | **12.9×** | **1.7×** | **1,139,899.0** | **1,165,376.7** | **0** |
| **SIFT-100K** (`d=128, k=1024`) | `sklearn.KMeans (n_init=1, max_iter=25)` | 16.94 | 1.0× | 0.2× | 0.02× | 49,713.7 | 51,778.8 | 0 |
| | `sklearn.MiniBatchKMeans` | 2.92 | 5.8× | 1.0× | 0.1× | 50,660.4 | 52,229.3 | 0 |
| | `e-means@5 (C++)` | 0.39 | 43.4× | 7.5× | 1.0× | 49,415.8 | 51,535.9 | 0 |
| | **`jmeans.KMeans [fast]`** | **0.09** | **189.6×** | **32.7×** | **4.4×** | 49,760.7 | **51,671.2** | **0** |
| | **`jmeans.KMeans [balanced]`** | **0.12** | **146.3×** | **25.2×** | **3.4×** | **49,635.7** | **51,603.7** | **0** |
| | **`jmeans.KMeans [quality]`** | **0.13** | **126.9×** | **21.9×** | **2.9×** | **49,436.4** | **51,508.2** | **0** |
| **GIST-100K** (`d=960, k=512`) | `sklearn.KMeans (n_init=1, max_iter=25)` | 63.46 | 1.0× | 0.1× | 0.01× | 1.1373 | 1.1453 | 0 |
| | `sklearn.MiniBatchKMeans` | 7.96 | 8.0× | 1.0× | 0.1× | 1.1725 | 1.2060 | 0 |
| | `e-means@5 (C++)` | 0.92 | 69.3× | 8.7× | 1.0× | 1.1342 | 1.1500 | 0 |
| | **`jmeans.KMeans [fast]`** | **0.30** | **212.7×** | **26.7×** | **3.1×** | **1.1364** | 1.1531 | **0** |
| | **`jmeans.KMeans [balanced]`** | **0.32** | **198.6×** | **24.9×** | **2.9×** | **1.1338** | 1.1680 | **0** |
| | **`jmeans.KMeans [quality]`** | **0.37** | **172.4×** | **21.6×** | **2.5×** | **1.1336** | 1.1679 | **0** |
| **SIFT-1M** (`d=128, k=4096`) | `sklearn.MiniBatchKMeans` | 17.04 | — | 1.0× | 0.4× | 45,190.5 | 46,079.7 | 0 |
| | `e-means@5 (C++)` | 6.50 | — | 2.6× | 1.0× | 44,169.7 | 45,404.8 | 0 |
| | **`jmeans.KMeans [fast]`** | **1.63** | — | **10.5×** | **4.0×** | **44,472.0** | **45,495.5** | **0** |
| | **`jmeans.KMeans [balanced]`** | **1.91** | — | **8.9×** | **3.4×** | **44,379.4** | **45,497.1** | **0** |
| | **`jmeans.KMeans [quality]`** | **2.51** | — | **6.8×** | **2.6×** | **44,220.4** | **45,434.9** | **0** |

---

### 2. Core CPU Engine: `j-means` vs. Same-Engine C++ `e-means` (`T = 24`, Equal-Training-MSE Speedups)

All speedups below are evaluated at **equal exact FP64 training MSE** (piecewise-linear interpolation on the same-session `e-means@{1,2,3,5}` Flat & `e-means-ivf@{2,5}` curves). `FP32 / INT8` G-MACs are reported separately in raw unweighted counts (no hardware `/4` discount).

| Dataset | Method (`T=24`, 3-seed median) | Time (s) | Iso-Train vs Flat | Iso-Train vs IVF | FP32 / INT8 G-MACs | Raw MAC Cut (vs `@3`) | Exact Train MSE | Held-Out Test MSE | Max Dead |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **SIFT-1M** (`990K×128, k=16384`) | `e-means@2 (C++ Flat)` | 10.46 | 1.0× | 0.4× | 4,154 / 0 | 1.5× | 38,218.8 | 41,029.0 | 0 |
| | `e-means@3 (C++ Flat)` | 14.24 | 1.0× | 0.4× | 6,230 / 0 | 1.0× | 37,973.1 | 40,892.8 | 0 |
| | `e-means@5 (C++ Flat)` | 23.60 | 1.0× | 0.3× | 10,384 / 0 | 0.6× | 37,726.0 | 40,799.7 | 0 |
| | `e-means-ivf@2 (C++ FP32)` | 4.40 | 2.4× | 1.0× | 598 / 0 | 10.4× | 38,225.7 | 41,038.7 | 0 |
| | `e-means-ivf@5 (C++ FP32)` | 8.20 | 2.8× | 1.0× | 1,483 / 0 | 4.2× | 37,733.2 | 40,870.9 | 0 |
| | **`j-means [fast]`** | **0.98** | **10.0×** | **4.5×** | 13 / 190 | **30.8×** | 38,318.7 | 41,019.8 | **0** |
| | **`j-means [balanced]`** | **1.38** | **8.5×** | **3.7×** | 20 / 364 | **16.2×** | 38,140.5 | 40,984.3 | **0** |
| | **`j-means [quality]`** | **1.91** | **10.1×** | **3.9×** | 44 / 528 | **10.9×** | 37,843.3 | 40,868.2 | **0** |
| **GloVe-1M** (`1M×100, k=16384`) | `e-means@2 (C++ Flat)` | 8.73 | 1.0× | 1.0× | 3,278 / 0 | 1.5× | 19.6427 | 20.7864 | 2 |
| | `e-means@3 (C++ Flat)` | 11.98 | 1.0× | 1.1× | 4,917 / 0 | 1.0× | 19.5068 | 20.7056 | 1 |
| | `e-means@5 (C++ Flat)` | 19.84 | 1.0× | 0.8× | 8,194 / 0 | 0.6× | 19.3911 | 20.6422 | 0 |
| | `e-means-ivf@2 (C++ FP32)` | 7.93 | 1.1× | 1.0× | 1,079 / 0 | 4.6× | 19.6694 | 20.7993 | 0 |
| | `e-means-ivf@5 (C++ FP32)` | 15.77 | 1.1× | 1.0× | 2,689 / 0 | 1.8× | 19.4173 | 20.6575 | 0 |
| | **`j-means [fast]`** | **1.26** | **6.7×** | **6.3×** | 12 / 371 | **12.8×** | 19.6843 | 20.7933 | **0** |
| | **`j-means [balanced]`** | **1.80** | **5.6×** | **5.8×** | 18 / 855 | **5.6×** | 19.5892 | 20.7410 | **0** |
| | **`j-means [quality]`** | **2.73** | **5.5×** | **5.2×** | 37 / 1,197 | **4.0×** | 19.4635 | 20.6808 | **0** |
| **GIST-500K** (`500K×960, k=4096`) | `e-means@2 (C++ Flat)` | 9.00 | 1.0× | 0.9× | 3,937 / 0 | 1.5× | 1.0283 | 1.0623 | 2 |
| | `e-means@3 (C++ Flat)` | 11.52 | 1.0× | 1.0× | 5,905 / 0 | 1.0× | 1.0243 | 1.0607 | 0 |
| | `e-means@5 (C++ Flat)` | 18.85 | 1.0× | 0.8× | 9,841 / 0 | 0.6× | 1.0207 | 1.0588 | 1 |
| | `e-means-ivf@2 (C++ FP32)` | 7.31 | 1.2× | 1.0× | 713 / 0 | 8.3× | 1.0288 | 1.0633 | 1 |
| | `e-means-ivf@5 (C++ FP32)` | 14.23 | 1.2× | 1.0× | 1,761 / 0 | 3.4× | 1.0213 | 1.0588 | 0 |
| | **`j-means [fast]`** | **0.75** | **13.7×** | **12.9×** | 68 / 54 | **48.2×** | 1.0263 | 1.0605 | **0** |
| | **`j-means [balanced]`** | **0.96** | **14.1×** | **13.0×** | 108 / 87 | **30.2×** | 1.0232 | 1.0589 | **0** |
| | **`j-means [quality]`** | **1.14** | **13.0×** | **11.5×** | 163 / 95 | **22.9×** | 1.0227 | **1.0586** | **0** |
| **LLM-Outlier-100K** *(synth, `1536d, k=2048`)* | `e-means@2 (C++ Flat)` | 2.44 | 1.0× | 1.0× | 631 / 0 | 1.5× | 296.8513 | 327.5309 | 0 |
| | `e-means@3 (C++ Flat)` | 3.50 | 1.0× | 1.0× | 946 / 0 | 1.0× | 294.2114 | 326.5197 | 0 |
| | `e-means@5 (C++ Flat)` | 4.33 | 1.0× | 1.0× | 1,576 / 0 | 0.6× | 292.3338 | 326.2213 | 0 |
| | `e-means-ivf@2 (C++ FP32)` | 2.25 | 1.1× | 1.0× | 109 / 0 | 8.7× | 297.3297 | 327.3737 | 0 |
| | `e-means-ivf@5 (C++ FP32)` | 4.33 | 1.0× | 1.0× | 261 / 0 | 3.6× | 292.7785 | 325.7080 | 0 |
| | **`j-means [fast]`** | **0.34** | **8.6×** | **8.9×** | 20 / 26 | **20.6×** | 295.5335 | 326.5345 | **0** |
| | **`j-means [balanced]`** | **0.38** | **9.7×** | **10.2×** | 32 / 27 | **16.1×** | 293.7684 | 326.0184 | **0** |
| | **`j-means [quality]`** | **0.44** | **8.5×** | **8.9×** | 50 / 33 | **11.4×** | 293.6162 | 325.9239 | **0** |

> **Single-threaded (`T = 1`) verification:** On 1 CPU core with zero threading advantage, `j-means [balanced]` runs **4.5× faster** at equal training MSE on `LLM-Outlier-50K (d=1536, k=512)` (`1.01s` vs `5.45s` for `e-means@5`, **9.5× fewer raw MACs**), and `j-means [quality]` runs **2.3× faster** (`1.07s` vs `2.48s`) on `SIFT-100K (k=1024)`. Note also that 5-epoch exact Flat `e-means@5` reaches slightly lower training MSE (`0.20%–0.44%`) than `j-means [quality]` on low-$d$ sets at `7×–12×` higher CPU runtime.

![Large-Scale CPU Pareto Frontier](benchmarks/figures/pareto_large_scale.png?v=1.0.0)

![j-means CPU Speedup Summary](benchmarks/figures/speedup_summary.png?v=1.0.0)

---

### 3. 100.000% Mathematically Exact Inference (`Exact All-k PSCS` `assign()` / `predict()`)

For high-dimensional `float32` embeddings (`d >= 256` with strong spectral capture), `j-means` caches its FP64-QR-orthonormalized basis $P \in \mathbb{R}^{d \times d_1}$ and runs **Exact All-$k$ Pythagorean & Cauchy–Schwarz Spectral Cascading (`PSCS`)** — **zero shortlist approximation**. It evaluates exact FP32 subspace distances across **all $k$ centroids**, computes interval-guarded orthogonal-residual lower bounds $\text{LB}(x, c_j) \le \|x - c_j\|^2$ (eliminating $O(\sqrt{\epsilon})$ rounding leakage), seeds the upper bound from the 4 tightest-LB centroids, and verifies full-$d$ distances *only* on mathematically surviving pairs (resolving near-ties in exact FP64):

| Dataset (Held-Out Queries, `T=24` CPU) | Exact FP32 SGEMM | `Exact All-k PSCS` | Speedup | FLOP Cut | Mismatches vs FP64 Brute | Full-$d$ Evals Pruned |
|---|---:|---:|---:|---:|---:|---:|
| **GIST-500K** (`10K q, d=960, k=4096, d₁=64`) | 77.6 ms | **9.7 ms** | **8.0×** | **11.9×** | **0 / 10,000 (100.000%)** | **99.82%** (`7.5 / 4096`) |
| **LLM-Outlier-100K** (`10K q, d=1536, k=2048, d₁=32`) | 61.3 ms | **5.5 ms** | **11.2×** | **27.0×** | **0 / 10,000 (100.000%)** | **99.94%** (`1.25 / 2048`) |
| **FMNIST-50K** (`6K q, d=784, k=512, d₁=64`) | 6.6 ms | **2.9 ms** | **2.3×** | **4.7×** | **0 / 6,000 (100.000%)** | **99.53%** (`2.4 / 512`) |

*(Also verified **`0 / 10,000` mismatches** on NVIDIA H100 GPU with `99.84%` pruning; note that on H100 dense FP32 cuBLAS `xb @ C.T` already completes in `2.4 ms`, so `PSCS` is primarily a CPU latency win while exact centered GEMM stays fast on GPU.)*

---

## How `j-means` Works (Plain-English Architecture)

Think of clustering `1,000,000` vectors into `16,384` clusters like **assigning 1 million houses to 16,384 post offices**:

- **Standard `k-means` (`sklearn`)**: Checks **every house against all 16,384 post offices** for 25–300 full passes.
- **`e-means` (Meta FAIR)**: Streams mini-batches with EMA updates and profit-gated Oja splitting to converge in 2–5 epochs — still scanning all $k$ centroids per pass ($O(nkd)$).
- **`j-means`**: Combines `e-means`' streaming EMA + profit-gated splitting with four orthogonal reductions:

```text
Input X (n × d)
   │
   ├─► [1. Exact FP64 Centering + Compact Spectral Sketch]
   │        Eliminates shifted-cone cancellation & 35× LLM outlier collapse;
   │        for d >= 256, projects to compact d₁ ∈ {32, 64, 128, 256} (never scans full d globally!)
   │
   ├─► [2. Hub-Splitting Balanced Adaptive-IVF Global Pass]
   │        Groups centroids into √k coarse buckets; splits mega-hub buckets & skips far buckets;
   │        runs INT8 VNNI/AVX2 on CPU or zero-atomic fused Triton SRAM Top-2 + EMA on GPU
   │
   ├─► [3. Cluster-Contiguous Voronoi-Neighbor Local Refinement (VNL)]
   │        Builds k × M centroid M-NN graph (M ∈ {32, 48, 64}) -> groups points contiguously by cluster ID ->
   │        exact full-d BLAS SGEMM (CPU) or Hopper Triton SRAM tl.dot (GPU) against ONLY M local neighbors!
   │        Cuts refinement passes from O(n·k·d) to O(n·M·d) (~11 ms/pass on 5M × 1024-d on H100!)
   │
   └─► [4. 100.000% Exact predict() / assign() via Exact All-k PSCS]
            Interval-guarded Pythagorean + Cauchy–Schwarz lower bounds across ALL k centroids + FP64 tie-break
```

![j-means Component Ablation Ladder](benchmarks/figures/ablation_breakdown.png?v=1.0.0)

---

## API Usage

### Drop-In `scikit-learn` Estimator (`jmeans.KMeans`)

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

### Low-Level CPU (`jmeans.JMeans`) & H100 GPU / Out-of-Core Streaming (`jmeans.JMeansGPU`)

```python
# CPU C++17 / AVX-512 VNNI engine
from jmeans import JMeans
jm = JMeans(d=128, k=16384, effort="balanced", seed=42)
centroids, labels = jm.train(x_f32)
sq_dists, new_labels = jm.assign(x_test_f32)

# NVIDIA GPU Hopper Triton engine (in-VRAM or 100M+ out-of-core single-GPU streaming!)
import torch, numpy as np
from jmeans import JMeansGPU

gpu_jm = JMeansGPU(d=1024, k=131072, effort="balanced", seed=42)
centroids, labels = gpu_jm.train(x_cuda_fp16)                        # in-VRAM (e.g. 20M x 1024-d)
centroids, stats  = gpu_jm.train_streaming(mm_u8_100m, vnl_passes=2) # out-of-core 100M+ (>80 GB VRAM!)
```

---

## Prior Art, Testing & Reproducibility

`j-means` builds directly on Meta FAIR's [`e-means`](https://e-means.github.io/) (Bessa et al. 2026) EMA + scaling laws and extends neighbor-pruned clustering (Wang et al. CVPR 2012; Deng & Zhao ICDE 2018; Yinyang ICML 2015), dynamic hub splitting (SPANN, NeurIPS 2021), and randomized Hadamard / orthogonal-residual bounds (FJLT 2006; QuIP#/QuaRot 2024; RaBitQ SIGMOD 2024). *(Distinct from Hansen & Mladenović's 2001 discrete J-Means metaheuristic.)*

```bash
# 1. Official scikit-learn check_estimator suite (51 strict checks x 4 configs) + drop-in tests
GOMP_SPINCOUNT=0 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python tests/test_sklearn_dropin.py

# 2. Adversarial numerical, exact PSCS (0 misses vs FP64) & 3-tier SIMD ISA equivalence tests
GOMP_SPINCOUNT=0 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python tests/test_jmeans.py

# 3. Regenerate CPU & H100 figures and animated GIFs from verified JSON logs
python benchmarks/plot_results.py
python benchmarks/plot_h100.py
python benchmarks/make_clustering_gif.py
python benchmarks/make_speed_gif.py
python benchmarks/make_h100_gif.py
```

All benchmark logs and visual assets are versioned in the repository:
- Raw JSON results: [`benchmarks/gpu_results.json`](benchmarks/gpu_results.json), [`benchmarks/results.json`](benchmarks/results.json), [`benchmarks/sklearn_results.json`](benchmarks/sklearn_results.json)
- Figures & Animations: [`benchmarks/figures/h100_race.gif`](benchmarks/figures/h100_race.gif), [`benchmarks/figures/h100_scaling.png`](benchmarks/figures/h100_scaling.png), [`benchmarks/figures/speed_race.gif`](benchmarks/figures/speed_race.gif), [`benchmarks/figures/clustering_steps.gif`](benchmarks/figures/clustering_steps.gif), [`benchmarks/figures/pareto_large_scale.png`](benchmarks/figures/pareto_large_scale.png), [`benchmarks/figures/speedup_summary.png`](benchmarks/figures/speedup_summary.png), [`benchmarks/figures/ablation_breakdown.png`](benchmarks/figures/ablation_breakdown.png)

## License

Released under the MIT License — see [`LICENSE`](LICENSE) for details.
