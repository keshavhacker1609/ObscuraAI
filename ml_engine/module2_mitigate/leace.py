"""
Module 2: LEACE linear concept erasure (closed form).

Implements LEAst-squares Concept Erasure:
  Belrose et al. (2023) "LEACE: Perfect linear concept erasure in closed form",
  NeurIPS 2023.

Given embeddings X and one-hot concept labels Z, LEACE finds the affine map

    r(x) = x - W^+ P_{W Σ_XZ} W (x - μ)

with W = Σ_XX^{-1/2}, which makes the cross-covariance between r(X) and Z
zero (so no linear classifier can beat a constant predictor on the training
distribution) while moving X as little as possible in the Σ_XX-whitened
least-squares sense. Several attributes are erased jointly by stacking
their one-hot encodings into Z.

Guarantee scope: *linear* only. Information encoded non-linearly (e.g. a
direction whose sign depends on another attribute) can survive and is still
detectable by the MLP probe. The benchmark measures exactly this gap.
"""

from __future__ import annotations

import numpy as np


class LeaceEraser:
    def __init__(self, eps: float = 1e-6):
        self.eps = eps
        self.mu: np.ndarray | None = None
        self.proj: np.ndarray | None = None   # D x D matrix P such that x' = x - (x-mu) @ P.T

    @staticmethod
    def _one_hot(labels: dict, n_classes: dict) -> np.ndarray:
        parts = []
        for attr, y in labels.items():
            k = n_classes[attr]
            oh = np.zeros((len(y), k), dtype=np.float64)
            oh[np.arange(len(y)), y] = 1.0
            parts.append(oh)
        return np.hstack(parts)

    def fit(self, X: np.ndarray, labels: dict, n_classes: dict) -> "LeaceEraser":
        X = X.astype(np.float64)
        Z = self._one_hot(labels, n_classes)
        n = len(X)
        self.mu = X.mean(0)
        Xc = X - self.mu
        Zc = Z - Z.mean(0)

        sigma_xx = Xc.T @ Xc / n
        sigma_xz = Xc.T @ Zc / n                       # D x K

        # Whitening W = Σ^{-1/2} and its pseudo-inverse on the support of Σ
        evals, evecs = np.linalg.eigh(sigma_xx)
        keep = evals > self.eps * evals.max()
        inv_sqrt = np.zeros_like(evals)
        sqrt = np.zeros_like(evals)
        inv_sqrt[keep] = evals[keep] ** -0.5
        sqrt[keep] = evals[keep] ** 0.5
        W = (evecs * inv_sqrt) @ evecs.T
        W_pinv = (evecs * sqrt) @ evecs.T

        # Orthogonal projector onto colspace(W Σ_XZ)
        A = W @ sigma_xz
        U, s, _ = np.linalg.svd(A, full_matrices=False)
        rank = int((s > 1e-10 * max(s.max(), 1e-30)).sum())
        U = U[:, :rank]
        P_A = U @ U.T

        self.proj = W_pinv @ P_A @ W                   # D x D
        return self

    def transform(self, X: np.ndarray, renormalize: bool = False) -> np.ndarray:
        X64 = X.astype(np.float64)
        out = X64 - (X64 - self.mu) @ self.proj.T
        if renormalize:
            out /= np.linalg.norm(out, axis=1, keepdims=True) + 1e-12
        return out.astype(np.float32)

    def fit_transform(self, X, labels, n_classes, renormalize: bool = False):
        return self.fit(X, labels, n_classes).transform(X, renormalize)
