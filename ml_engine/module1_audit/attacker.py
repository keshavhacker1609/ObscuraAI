"""
Module 1: Attribute inference probes.

Threat model: an attacker sees only embeddings (never images) plus a labelled
auxiliary set, and trains a classifier to predict a protected attribute.

Probes
  1. Logistic regression on standardised features (linear leakage).
  2. 2-layer MLP (non-linear leakage).

The reported AUC is a lower bound on what any attacker can extract: a stronger
probe could do better, a weaker one never shows less leakage than exists.

Related work: Morales et al. (2021) "SensitiveNets", IEEE TPAMI;
Terhörst et al. (2022) "A Comprehensive Study on Face Recognition Biases
Beyond Demographics", IEEE Transactions on Technology and Society.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, classification_report,
    roc_auc_score, roc_curve,
)
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from ml_engine.config import (  # noqa: E402
    ATTRIBUTES, LR_MAX_ITER, MLP_BATCH_SIZE, MLP_EPOCHS, MLP_HIDDEN, MLP_LR,
    RANDOM_SEED, RISK_THRESHOLDS,
)
from ml_engine.module3_report.metrics_engine import leakage_from_auc  # noqa: E402

ROC_GRID = np.linspace(0, 1, 101)


# ─── MLP probe ────────────────────────────────────────────────────────────────

class MLPAttacker(nn.Module):
    def __init__(self, input_dim: int, hidden: tuple, n_classes: int):
        super().__init__()
        h1, h2 = hidden
        self.net = nn.Sequential(
            nn.Linear(input_dim, h1), nn.GELU(), nn.Dropout(0.2),
            nn.Linear(h1, h2), nn.GELU(), nn.Dropout(0.2),
            nn.Linear(h2, n_classes),
        )

    def forward(self, x):
        return self.net(x)


def train_mlp_probe(X, y, n_classes, seed=RANDOM_SEED, epochs=MLP_EPOCHS):
    torch.manual_seed(seed)
    model = MLPAttacker(X.shape[1], MLP_HIDDEN, n_classes)
    opt = torch.optim.AdamW(model.parameters(), lr=MLP_LR, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    ce = nn.CrossEntropyLoss()
    Xt = torch.tensor(X, dtype=torch.float32)
    yt = torch.tensor(y, dtype=torch.long)
    g = torch.Generator().manual_seed(seed)
    model.train()
    for _ in range(epochs):
        perm = torch.randperm(len(Xt), generator=g)
        for i in range(0, len(Xt), MLP_BATCH_SIZE):
            idx = perm[i:i + MLP_BATCH_SIZE]
            opt.zero_grad()
            ce(model(Xt[idx]), yt[idx]).backward()
            opt.step()
        sched.step()
    model.eval()
    return model


def predict_mlp(model, X):
    with torch.no_grad():
        return torch.softmax(model(torch.tensor(X, dtype=torch.float32)), 1).numpy()


# ─── Metrics helpers ──────────────────────────────────────────────────────────

def compute_auc(y_true, y_prob, n_classes) -> float:
    present = np.unique(y_true)
    if len(present) < 2:
        return float("nan")
    if n_classes == 2:
        return float(roc_auc_score(y_true, y_prob[:, 1]))
    # macro one-vs-rest over classes present in the evaluation set
    aucs = [roc_auc_score(y_true == c, y_prob[:, c]) for c in present]
    return float(np.mean(aucs))


def macro_roc(y_true, y_prob, n_classes) -> list:
    """Macro-averaged one-vs-rest ROC curve on a fixed FPR grid."""
    classes = [1] if n_classes == 2 else list(np.unique(y_true))
    tprs = []
    for c in classes:
        yb = (y_true == c).astype(int)
        if yb.min() == yb.max():
            continue
        fpr, tpr, _ = roc_curve(yb, y_prob[:, c])
        tprs.append(np.interp(ROC_GRID, fpr, tpr))
    t = np.mean(tprs, 0) if tprs else ROC_GRID
    t[0] = 0.0
    return [round(float(v), 4) for v in t]


def risk_level(auc: float) -> str:
    for level, thr in RISK_THRESHOLDS.items():
        if auc >= thr:
            return level
    return "NEGLIGIBLE"


def _fit_probes(X_train, y_tr, n_classes, seed, mlp_epochs):
    scaler = StandardScaler().fit(X_train)
    Xs = scaler.transform(X_train)
    lr = LogisticRegression(max_iter=LR_MAX_ITER, random_state=seed).fit(Xs, y_tr)
    mlp = train_mlp_probe(Xs, y_tr, n_classes, seed=seed, epochs=mlp_epochs)
    return scaler, lr, mlp


def _probs(scaler, lr, mlp, X, n_classes):
    Xs = scaler.transform(X)
    p_lr = np.zeros((len(X), n_classes))
    p_lr[:, lr.classes_] = lr.predict_proba(Xs)
    p_mlp = predict_mlp(mlp, Xs)
    return p_lr, p_mlp


# ─── Main audit ───────────────────────────────────────────────────────────────

def run_attribute_audit(
    X_train: np.ndarray,
    X_test: np.ndarray,
    y_train_dict: dict,
    y_test_dict: dict,
    embed_dim: int | None = None,   # kept for API compatibility
    tag: str = "baseline",
    seed: int = RANDOM_SEED,
    attrs: list | None = None,
    mlp_epochs: int = MLP_EPOCHS,
    with_details: bool = True,
    verbose: bool = True,
    schema: dict | None = None,
) -> dict:
    """Train LR + MLP probes per attribute on X_train, evaluate on X_test.

    ``schema`` maps attribute -> {"n_classes", "labels"}; defaults to the
    synthetic testbed's ATTRIBUTES.
    """
    schema = schema or ATTRIBUTES
    results = {}
    for attr in (attrs or list(schema)):
        cfg = schema[attr]
        k = cfg["n_classes"]
        y_tr, y_te = y_train_dict[attr], y_test_dict[attr]
        scaler, lr, mlp = _fit_probes(X_train, y_tr, k, seed, mlp_epochs)
        p_lr, p_mlp = _probs(scaler, lr, mlp, X_test, k)

        def _block(p):
            pred = p.argmax(1)
            auc = compute_auc(y_te, p, k)
            return {
                "accuracy": float(accuracy_score(y_te, pred)),
                "balanced_accuracy": float(balanced_accuracy_score(y_te, pred)),
                "auc_roc": auc,
                "leakage_score": leakage_from_auc(auc),
            }

        lr_m, mlp_m = _block(p_lr), _block(p_mlp)
        best_is_mlp = mlp_m["auc_roc"] >= lr_m["auc_roc"]
        best_auc = max(lr_m["auc_roc"], mlp_m["auc_roc"])
        r = {
            "n_classes": k,
            "labels": cfg["labels"],
            "logistic_regression": lr_m,
            "mlp": mlp_m,
            "best_attacker": "mlp" if best_is_mlp else "logistic_regression",
            "best_attacker_auc": best_auc,
            "best_leakage_score": leakage_from_auc(best_auc),
            "risk_level": risk_level(best_auc),
        }
        if with_details:
            p_best = p_mlp if best_is_mlp else p_lr
            r["roc_curve"] = {"fpr": [round(float(v), 4) for v in ROC_GRID],
                              "tpr": macro_roc(y_te, p_best, k)}
            r["classification_report"] = classification_report(
                y_te, p_best.argmax(1), labels=list(range(k)),
                output_dict=True, zero_division=0)
        results[attr] = r
        if verbose:
            print(f"    [{tag}] {attr:10s} LR AUC={lr_m['auc_roc']:.3f}  MLP AUC={mlp_m['auc_roc']:.3f}")

    leaks = [v["best_leakage_score"] for v in results.values()]
    results["__aggregate__"] = {
        "mean_leakage_score": float(np.mean(leaks)),
        "max_leakage_score": float(np.max(leaks)),
        "tag": tag,
    }
    return results


def group_leakage(
    X_train, X_test, y_train_dict, y_test_dict,
    group_attr: str, attrs: list, min_group: int = 80,
    seed: int = RANDOM_SEED, schema: dict | None = None,
) -> dict:
    """
    Train probes once on the full train set, then report best-probe AUC for each
    attribute separately within each test group of ``group_attr``.
    Returns {group_name: {attr: auc}}.
    """
    schema = schema or ATTRIBUTES
    names = schema[group_attr]["labels"]
    g_te = y_test_dict[group_attr]
    out = {n: {} for n in names}
    for attr in attrs:
        k = schema[attr]["n_classes"]
        scaler, lr, mlp = _fit_probes(X_train, y_train_dict[attr], k, seed, MLP_EPOCHS)
        p_lr, p_mlp = _probs(scaler, lr, mlp, X_test, k)
        for g, name in enumerate(names):
            m = g_te == g
            if m.sum() < min_group:
                continue
            y = y_test_dict[attr][m]
            a = np.nanmax([compute_auc(y, p_lr[m], k), compute_auc(y, p_mlp[m], k)])
            out[name][attr] = float(a)
    return {n: v for n, v in out.items() if v}
