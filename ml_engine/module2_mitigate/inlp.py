"""
Iterative Nullspace Projection (INLP).

Ravfogel, Elazar, Gonen, Twiton & Goldberg (2020). "Null It Out: Guarding
Protected Attributes by Iterative Nullspace Projection." ACL.

Repeatedly train a linear classifier for each protected attribute and project
the embeddings onto the nullspace of its weight vectors. Unlike LEACE, which
removes exactly the directions needed for linear guardedness in closed form,
INLP removes whole classifier directions iteratively and usually removes more
of the space, so it is the standard baseline to compare against.
"""

from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression


class InlpEraser:
    def __init__(self, n_iters: int = 10, seed: int = 0, max_iter: int = 1000):
        self.n_iters = n_iters
        self.seed = seed
        self.max_iter = max_iter

    def fit(self, X: np.ndarray, labels: dict) -> "InlpEraser":
        X = X.astype(np.float64)
        D = X.shape[1]
        self.mu = X.mean(0)
        # Unit embeddings have coordinates ~1/sqrt(D); rescaling does not change
        # the classifier directions but keeps the solver well conditioned.
        Xs = (X - self.mu) * np.sqrt(D)
        basis = np.zeros((D, 0))
        P = np.eye(D)
        self.history = []
        for it in range(self.n_iters):
            for attr, y in labels.items():
                clf = LogisticRegression(max_iter=self.max_iter, random_state=self.seed + it)
                clf.fit(Xs @ P, y)
                self.history.append({"iter": it, "attr": attr,
                                     "train_acc": float(clf.score(Xs @ P, y))})
                W = np.atleast_2d(clf.coef_)            # (1 or K) x D
                basis = np.hstack([basis, W.T])
                # orthonormal basis of all directions removed so far
                U, s, _ = np.linalg.svd(basis, full_matrices=False)
                U = U[:, s > 1e-10 * s.max()]
                P = np.eye(D) - U @ U.T
        self.P = P
        self.rank_removed = int(D - round(np.trace(P)))
        return self

    def transform(self, X: np.ndarray, renormalize: bool = False) -> np.ndarray:
        Z = (X.astype(np.float64) - self.mu) @ self.P + self.mu
        if renormalize:
            Z /= np.linalg.norm(Z, axis=1, keepdims=True) + 1e-12
        return Z.astype(np.float32)

    def fit_transform(self, X, labels, renormalize: bool = False):
        return self.fit(X, labels).transform(X, renormalize)
