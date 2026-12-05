"""Comprehensive tests for the scikit-learn drop-in jmeans.KMeans estimator."""

from __future__ import annotations

import pickle

import numpy as np
from sklearn.base import clone
from sklearn.cluster import KMeans as SklearnKMeans
from sklearn.datasets import make_blobs
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.utils.estimator_checks import check_estimator

from jmeans import KMeans


def test_official_sklearn_check_estimator():
    for km in [
        KMeans(n_clusters=3, random_state=42),
        KMeans(random_state=42),
        KMeans(n_clusters=4, effort="fast", random_state=7),
        KMeans(n_clusters=4, effort="quality", random_state=7),
    ]:
        results = check_estimator(km, on_fail="raise")
        assert len(results) >= 40
    print(f"[PASS] Official sklearn check_estimator ({len(results)} strict checks x 4 configs)")


def test_pipeline_gridsearch_clone_pickle():
    X, _ = make_blobs(n_samples=600, n_features=32, centers=8, random_state=42)
    pipe = Pipeline([
        ("scale", StandardScaler()),
        ("km", KMeans(n_clusters=8, effort="balanced", random_state=42)),
    ])
    dists = pipe.fit_transform(X)
    assert dists.shape == (600, 8)
    assert np.all(dists >= 0.0)
    preds = pipe.predict(X)
    assert preds.dtype == np.int32 and preds.shape == (600,)
    assert np.array_equal(preds, pipe.named_steps["km"].labels_)

    # GridSearchCV uses estimator.score(X)
    gs = GridSearchCV(
        KMeans(random_state=42),
        param_grid={"n_clusters": [4, 8], "effort": ["fast", "balanced"]},
        cv=2,
    )
    gs.fit(X)
    assert gs.best_params_["n_clusters"] == 8

    # Clone & pickle round-trip
    km_fitted = pipe.named_steps["km"]
    km_cloned = clone(km_fitted)
    assert km_cloned.get_params() == km_fitted.get_params()
    assert not hasattr(km_cloned, "cluster_centers_")

    km_reloaded = pickle.loads(pickle.dumps(km_fitted))
    assert np.array_equal(km_reloaded.predict(X), km_fitted.predict(X))
    assert np.allclose(km_reloaded.transform(X), km_fitted.transform(X))
    assert abs(km_reloaded.score(X) - km_fitted.score(X)) < 1e-10
    print("[PASS] Pipeline, GridSearchCV, clone(), and pickle round-trip")


def test_exact_transform_score_shifted_dtypes_and_njobs():
    rng = np.random.default_rng(123)
    X64 = 1000.0 + 0.05 * rng.standard_normal((500, 64))
    X32 = X64.astype(np.float32)

    for X, tol in [(X64, 1e-10), (X32, 1e-4)]:
        km = KMeans(n_clusters=10, effort="balanced", random_state=42, n_jobs=2)
        km.fit(X)
        assert km.cluster_centers_.dtype == X.dtype
        assert km.labels_.dtype == np.int32
        assert np.array_equal(km.labels_, km.predict(X))
        assert abs(km.inertia_ + km.score(X)) <= 1e-6 * max(1.0, km.inertia_)

        # Verify transform() matches exact brute-force FP64 Euclidean distance
        dists = km.transform(X)
        assert dists.dtype == X.dtype
        diff = X.astype(np.float64)[:, None, :] - km.cluster_centers_.astype(np.float64)[None, :, :]
        ref_d = np.sqrt(np.sum(diff * diff, axis=2))
        rel_err = np.max(np.abs(dists.astype(np.float64) - ref_d)) / max(1.0, float(np.max(ref_d)))
        assert rel_err < tol, f"transform() rel_err={rel_err} for {X.dtype}"

    # Verify accuracy matches sklearn.cluster.KMeans on well-separated blobs
    Xb, _ = make_blobs(n_samples=2000, n_features=64, centers=16, cluster_std=0.5, random_state=0)
    Xb = Xb.astype(np.float32)
    sk = SklearnKMeans(n_clusters=16, n_init="auto", random_state=0).fit(Xb)
    jm = KMeans(n_clusters=16, effort="balanced", random_state=0).fit(Xb)
    assert jm.inertia_ <= sk.inertia_ * 1.05, f"jmeans inertia {jm.inertia_} vs sklearn {sk.inertia_}"
    assert len(np.unique(jm.labels_)) == 16
    print("[PASS] Exact transform/score on shifted +1000 float32/float64, n_jobs, and parity vs sklearn")


if __name__ == "__main__":
    test_official_sklearn_check_estimator()
    test_pipeline_gridsearch_clone_pickle()
    test_exact_transform_score_shifted_dtypes_and_njobs()
    print("ALL SKLEARN DROP-IN TESTS PASSED!")
