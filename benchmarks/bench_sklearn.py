"""Head-to-head CPU benchmark: jmeans.KMeans vs sklearn.cluster.KMeans & MiniBatchKMeans.

Measures real wall-clock fit time, held-out test MSE (exact FP64), and dead
clusters on identical datasets with the exact same scikit-learn API.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import h5py
import numpy as np
from sklearn.cluster import KMeans as SklearnKMeans, MiniBatchKMeans

from jmeans import KMeans as JMeansKMeans
from jmeans.eval_utils import exact_mse_and_stats as evaluate_centroids

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
OUT_PATH = Path(__file__).resolve().parent / "sklearn_results.json"


def load_h5(name: str, max_train: int | None = None, seed: int = 0):
    with h5py.File(DATA_DIR / name, "r") as f:
        tr = f["train"][:]
        te = f["test"][:]
    if max_train is not None and len(tr) > max_train:
        rng = np.random.default_rng(seed)
        tr = tr[rng.choice(len(tr), size=max_train, replace=False)]
    return np.ascontiguousarray(tr, dtype=np.float32), np.ascontiguousarray(te, dtype=np.float32)


def main():
    specs = [
        ("FMNIST-50K (d=784, k=256)", lambda: load_h5("fashion-mnist-784-euclidean.hdf5", max_train=50_000), 256, True),
        ("SIFT-100K (d=128, k=1024)", lambda: load_h5("sift-128-euclidean.hdf5", max_train=100_000), 1024, True),
        ("GIST-100K (d=960, k=512)", lambda: load_h5("gist-960-euclidean.hdf5", max_train=100_000), 512, True),
        ("SIFT-1M (d=128, k=4096)", lambda: load_h5("sift-128-euclidean.hdf5"), 4096, False),
    ]

    results = {}
    for name, loader, k, run_full_sklearn in specs:
        xtr, xte = loader()
        print(f"\n=== {name} (train={xtr.shape}, test={xte.shape}) ===", flush=True)
        entry = {"n": int(xtr.shape[0]), "d": int(xtr.shape[1]), "k": k, "methods": {}}

        if run_full_sklearn:
            # Cap sklearn at 1 init (n_init=1, max_iter=25) to match standard fast usage
            # (sklearn default max_iter=300 is even slower)
            sk = SklearnKMeans(n_clusters=k, n_init=1, max_iter=25, random_state=42)
            t0 = time.perf_counter()
            sk.fit(xtr)
            dt = time.perf_counter() - t0
            ev_tr = evaluate_centroids(xtr, sk.cluster_centers_.astype(np.float32))
            ev_te = evaluate_centroids(xte, sk.cluster_centers_.astype(np.float32))
            entry["methods"]["sklearn.KMeans (n_init=1, max_iter=25)"] = {
                "time": dt, "train_mse": ev_tr["mse"], "test_mse": ev_te["mse"],
                "dead_zero": ev_tr["dead_zero"], "n_iter": int(sk.n_iter_),
            }
            print(f"  sklearn.KMeans (25it)   | {dt:6.2f}s | tr={ev_tr['mse']:10.2f} | te={ev_te['mse']:10.2f} | dead={ev_tr['dead_zero']}", flush=True)

        mb = MiniBatchKMeans(n_clusters=k, batch_size=max(4096, k), max_iter=100, n_init=1, random_state=42)
        t0 = time.perf_counter()
        mb.fit(xtr)
        dt = time.perf_counter() - t0
        ev_tr = evaluate_centroids(xtr, mb.cluster_centers_.astype(np.float32))
        ev_te = evaluate_centroids(xte, mb.cluster_centers_.astype(np.float32))
        entry["methods"]["sklearn.MiniBatchKMeans"] = {
            "time": dt, "train_mse": ev_tr["mse"], "test_mse": ev_te["mse"],
            "dead_zero": ev_tr["dead_zero"],
        }
        print(f"  sklearn.MiniBatchKMeans | {dt:6.2f}s | tr={ev_tr['mse']:10.2f} | te={ev_te['mse']:10.2f} | dead={ev_tr['dead_zero']}", flush=True)

        for eff in ("fast", "balanced", "quality"):
            jm = JMeansKMeans(n_clusters=k, effort=eff, random_state=42)
            t0 = time.perf_counter()
            jm.fit(xtr)
            dt = time.perf_counter() - t0
            ev_tr = evaluate_centroids(xtr, jm.cluster_centers_.astype(np.float32))
            ev_te = evaluate_centroids(xte, jm.cluster_centers_.astype(np.float32))
            entry["methods"][f"jmeans.KMeans [{eff}]"] = {
                "time": dt, "train_mse": ev_tr["mse"], "test_mse": ev_te["mse"],
                "dead_zero": ev_tr["dead_zero"],
            }
            print(f"  jmeans.KMeans [{eff:8s}] | {dt:6.2f}s | tr={ev_tr['mse']:10.2f} | te={ev_te['mse']:10.2f} | dead={ev_tr['dead_zero']}", flush=True)

        results[name] = entry

    with open(OUT_PATH, "w") as f:
        json.dump(results, f, indent=2)
    print("\nSaved:", OUT_PATH)


if __name__ == "__main__":
    main()
