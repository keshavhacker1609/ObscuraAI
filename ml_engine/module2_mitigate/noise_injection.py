"""
Module 2: Gaussian noise injection baseline.

Adds isotropic Gaussian noise with expected norm σ to each unit-norm embedding
(per-coordinate std σ/√D), then re-normalises. σ = 1 means the noise is as
large as the embedding itself.

This is a heuristic baseline, not a differential-privacy mechanism: no
sensitivity analysis or privacy accounting is performed.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from ml_engine.config import ATTRIBUTES, NOISE_SIGMA_GRID, RANDOM_SEED  # noqa: E402


def inject_gaussian_noise(embeddings: np.ndarray, sigma: float, seed: int = RANDOM_SEED,
                          normalize: bool = True) -> np.ndarray:
    rng = np.random.default_rng(seed)
    d = embeddings.shape[1]
    noisy = embeddings + rng.normal(0.0, sigma / np.sqrt(d), size=embeddings.shape)
    if normalize:
        noisy /= np.linalg.norm(noisy, axis=1, keepdims=True) + 1e-12
    return noisy.astype(np.float32)


def compute_embedding_drift(original: np.ndarray, sanitised: np.ndarray) -> dict:
    o = original / (np.linalg.norm(original, axis=1, keepdims=True) + 1e-12)
    s = sanitised / (np.linalg.norm(sanitised, axis=1, keepdims=True) + 1e-12)
    return {
        "mean_cosine_to_original": float(np.mean(np.sum(o * s, axis=1))),
        "mean_l2_distance": float(np.mean(np.linalg.norm(o - s, axis=1))),
    }


def run_noise_sweep(X_train, X_test, y_train_dict, y_test_dict, audit_fn, utility_fn,
                    sigma_grid: list = NOISE_SIGMA_GRID, seed: int = RANDOM_SEED) -> list:
    out = []
    for sigma in sigma_grid:
        Xtr = inject_gaussian_noise(X_train, sigma, seed=seed)
        Xte = inject_gaussian_noise(X_test, sigma, seed=seed + 1)
        audit = audit_fn(Xtr, Xte, y_train_dict, y_test_dict, tag=f"noise_s{sigma}")
        out.append({
            "sigma": sigma,
            "mean_leakage_score": audit["__aggregate__"]["mean_leakage_score"],
            "max_leakage_score": audit["__aggregate__"]["max_leakage_score"],
            "auc": {a: {"lr": audit[a]["logistic_regression"]["auc_roc"],
                        "mlp": audit[a]["mlp"]["auc_roc"]} for a in ATTRIBUTES},
            **utility_fn(Xte),
            **compute_embedding_drift(X_test, Xte),
        })
        print(f"    σ={sigma:<5} leakage={out[-1]['mean_leakage_score']:.3f} "
              f"utility={out[-1].get('identity_utility', float('nan')):.3f}")
    return out
