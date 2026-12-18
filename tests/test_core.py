"""Unit tests for the core metrics and sanitisers. Run: pytest -q"""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ml_engine.config import ATTRIBUTES  # noqa: E402
from ml_engine.data.splits import identity_split  # noqa: E402
from ml_engine.data.synthetic import generate_synthetic_dataset  # noqa: E402
from ml_engine.module2_mitigate.leace import LeaceEraser  # noqa: E402
from ml_engine.module3_report.metrics_engine import (  # noqa: E402
    compute_tar_at_far, leakage_from_auc,
)

NC = {a: c["n_classes"] for a, c in ATTRIBUTES.items()}


@pytest.fixture(scope="module")
def ds():
    return generate_synthetic_dataset(n=2400, seed=7)


def test_synthetic_is_deterministic(ds):
    again = generate_synthetic_dataset(n=2400, seed=7)
    assert np.array_equal(ds["embeddings"], again["embeddings"])
    assert np.allclose(np.linalg.norm(ds["embeddings"], axis=1), 1.0, atol=1e-5)


def test_attributes_constant_within_identity(ds):
    for a in ATTRIBUTES:
        for i in np.unique(ds["identity_ids"])[:50]:
            assert len(np.unique(ds[a][ds["identity_ids"] == i])) == 1


def test_identity_split_is_disjoint(ds):
    tr, te = identity_split(ds, 0.2, seed=0)
    assert not set(ds["identity_ids"][tr]) & set(ds["identity_ids"][te])


def test_leakage_score_bounds():
    assert leakage_from_auc(0.5) == 0.0
    assert leakage_from_auc(1.0) == 1.0
    assert leakage_from_auc(0.4) == 0.0


def test_leace_zeroes_cross_covariance(ds):
    X = ds["embeddings"]
    y = {a: ds[a] for a in ATTRIBUTES}
    Xe = LeaceEraser().fit_transform(X, y, NC)
    Z = LeaceEraser._one_hot(y, NC)
    cov = (Xe - Xe.mean(0)).T @ (Z - Z.mean(0)) / len(X)
    assert np.abs(cov).max() < 1e-6


def test_leace_makes_linear_probe_chance(ds):
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    tr, te = identity_split(ds, 0.3, seed=0)
    X = ds["embeddings"]
    y = {a: ds[a] for a in ATTRIBUTES}
    er = LeaceEraser().fit(X[tr], {a: v[tr] for a, v in y.items()}, NC)
    clf = LogisticRegression(max_iter=2000).fit(er.transform(X[tr]) * 20, y["gender"][tr])
    auc = roc_auc_score(y["gender"][te], clf.predict_proba(er.transform(X[te]) * 20)[:, 1])
    assert auc < 0.6


def test_tar_far_perfect_and_random():
    rng = np.random.default_rng(0)
    ids = np.repeat(np.arange(100), 4)
    centers = rng.standard_normal((100, 64))
    tight = centers[ids] + 0.01 * rng.standard_normal((400, 64))
    assert compute_tar_at_far(tight, ids, n_impostor=20_000)["TAR@FAR=0.001"] > 0.99
    rand = rng.standard_normal((400, 64))
    assert compute_tar_at_far(rand, ids, n_impostor=20_000)["TAR@FAR=0.01"] < 0.1


def test_grl_runs_and_outputs_unit_norm(ds):
    from ml_engine.module2_mitigate.adversarial import (
        apply_disentangler, train_adversarial_disentangler,
    )
    X = ds["embeddings"][:512]
    y = {a: ds[a][:512] for a in ATTRIBUTES}
    m, h = train_adversarial_disentangler(X, y, lam=1.0, epochs=1)
    Z = apply_disentangler(m, X)
    assert Z.shape == X.shape
    assert np.allclose(np.linalg.norm(Z, axis=1), 1.0, atol=1e-4)
    assert len(h["attr_loss"]) == 1


def test_inlp_lowers_linear_probe(ds):
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from ml_engine.config import INLP_ITERS
    from ml_engine.module2_mitigate.inlp import InlpEraser
    tr, te = identity_split(ds, 0.3, seed=0)
    X = ds["embeddings"]
    y = {a: ds[a][tr] for a in ATTRIBUTES}
    er = InlpEraser(n_iters=INLP_ITERS).fit(X[tr], y)
    assert 0 < er.rank_removed < X.shape[1]
    P = er.P
    assert np.allclose(P @ P, P, atol=1e-8) and np.allclose(P, P.T, atol=1e-8)   # orthogonal projector
    clf = LogisticRegression(max_iter=2000).fit(er.transform(X[tr]) * 20, ds["gender"][tr])
    auc = roc_auc_score(ds["gender"][te], clf.predict_proba(er.transform(X[te]) * 20)[:, 1])
    assert auc < 0.6
