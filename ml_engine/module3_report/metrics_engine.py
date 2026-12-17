"""
Module 3: Metrics Engine

Privacy, utility and fairness metrics.

Privacy
  * Probe AUC per attribute (macro one-vs-rest for multi-class), LR and MLP.
  * Leakage score = (AUC - 0.5) / 0.5, clipped to [0, 1]. AUC chance level is
    0.5 for every class count, including macro OvR.

Utility
  * Face verification TAR@FAR on identity-disjoint test data: genuine pairs are
    every same-identity pair, impostor pairs are sampled different-identity
    pairs; cosine similarity is the score.

Fairness
  * Per-group verification TAR@FAR (grouped by a demographic attribute) and the
    max gap between groups.
  * Per-group leakage of the *other* attributes, and the max gap between groups.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Optional

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from ml_engine.config import (  # noqa: E402
    ATTRIBUTES, FAR_TARGETS, N_IMPOSTOR_PAIRS, RANDOM_SEED
)


# ─── Privacy ──────────────────────────────────────────────────────────────────

def leakage_from_auc(auc: float) -> float:
    return float(np.clip((auc - 0.5) / 0.5, 0.0, 1.0))


def compute_privacy_metrics(audit_results: dict) -> dict:
    metrics = {}
    for attr in ATTRIBUTES:
        if attr not in audit_results:
            continue
        r = audit_results[attr]
        metrics[attr] = {
            "lr_auc":            r["logistic_regression"]["auc_roc"],
            "mlp_auc":           r["mlp"]["auc_roc"],
            "best_auc":          r["best_attacker_auc"],
            "leakage_score":     r["best_leakage_score"],
            "risk_level":        r["risk_level"],
            "balanced_accuracy": r["mlp"]["balanced_accuracy"],
        }
    aucs = [v["best_auc"] for v in metrics.values()]
    leaks = [v["leakage_score"] for v in metrics.values()]
    metrics["aggregate"] = {
        "mean_auc": float(np.mean(aucs)), "max_auc": float(np.max(aucs)),
        "mean_leakage_score": float(np.mean(leaks)), "max_leakage_score": float(np.max(leaks)),
    }
    return metrics


# ─── Utility: verification TAR@FAR ────────────────────────────────────────────

def _l2n(x):
    return x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-12)


def _pair_cos(E, i, j, chunk: int = 20_000) -> np.ndarray:
    """Cosine of row pairs, computed in chunks to bound memory."""
    out = np.empty(len(i), dtype=np.float32)
    for k in range(0, len(i), chunk):
        out[k:k + chunk] = np.einsum("ij,ij->i", E[i[k:k + chunk]], E[j[k:k + chunk]])
    return out


def compute_tar_at_far(
    embeddings: np.ndarray,
    identity_ids: np.ndarray,
    far_targets: list = FAR_TARGETS,
    n_impostor: int = N_IMPOSTOR_PAIRS,
    seed: int = RANDOM_SEED,
) -> dict:
    """
    Verification TAR at fixed FAR using cosine similarity.

    Returns {"TAR@FAR=0.001": ..., "TAR@FAR=0.01": ..., "n_genuine": ..., "n_impostor": ...,
             "mean_genuine_similarity": ..., "mean_impostor_similarity": ...}
    """
    if identity_ids is None:
        return {"note": "identity labels unavailable: verification utility not computed"}

    rng = np.random.default_rng(seed)
    E = _l2n(embeddings.astype(np.float32))
    ids = np.asarray(identity_ids)

    # Genuine pairs: all within-identity pairs
    order = np.argsort(ids, kind="stable")
    ids_sorted = ids[order]
    bounds = np.flatnonzero(np.diff(ids_sorted)) + 1
    groups = np.split(order, bounds)
    gi, gj = [], []
    for g in groups:
        if len(g) < 2:
            continue
        a, b = np.triu_indices(len(g), k=1)
        gi.append(g[a]); gj.append(g[b])
    if not gi:
        return {"note": "no genuine pairs available"}
    gi = np.concatenate(gi); gj = np.concatenate(gj)
    genuine = _pair_cos(E, gi, gj)

    # Impostor pairs: random different-identity pairs
    ii = rng.integers(0, len(E), size=int(n_impostor * 1.1))
    jj = rng.integers(0, len(E), size=int(n_impostor * 1.1))
    m = ids[ii] != ids[jj]
    ii, jj = ii[m][:n_impostor], jj[m][:n_impostor]
    impostor = _pair_cos(E, ii, jj)

    out = {}
    imp_sorted = np.sort(impostor)[::-1]
    for far in far_targets:
        k = max(int(np.floor(far * len(impostor))), 1)
        thr = imp_sorted[k - 1]
        out[f"TAR@FAR={far:g}"] = float(np.mean(genuine > thr))
    out.update({
        "n_genuine": int(len(genuine)),
        "n_impostor": int(len(impostor)),
        "mean_genuine_similarity": float(genuine.mean()),
        "mean_impostor_similarity": float(impostor.mean()),
    })
    return out


# ─── Fairness ─────────────────────────────────────────────────────────────────

def compute_fairness(
    embeddings_test: np.ndarray,
    identity_ids_test: Optional[np.ndarray],
    labels_test: dict,
    embeddings_train: Optional[np.ndarray] = None,
    labels_train: Optional[dict] = None,
    group_attr: str = "ethnicity",
    min_group: int = 80,
    seed: int = RANDOM_SEED,
) -> dict:
    """
    Per-group verification utility and per-group leakage of the other attributes.

    Leakage per group uses probes trained on the full training set and evaluated
    on each group's test samples.
    """
    names = ATTRIBUTES[group_attr]["labels"]
    g_test = labels_test[group_attr]
    other = [a for a in ATTRIBUTES if a != group_attr]

    per_group = {}
    for g, name in enumerate(names):
        mask = g_test == g
        if mask.sum() < min_group:
            continue
        entry = {"n_test": int(mask.sum())}
        if identity_ids_test is not None:
            tf = compute_tar_at_far(embeddings_test[mask], identity_ids_test[mask],
                                    n_impostor=50_000)
            entry["tar_far"] = {k: v for k, v in tf.items() if k.startswith("TAR")}
        per_group[name] = entry

    leak_gap = None
    if embeddings_train is not None:
        from ml_engine.module1_audit.attacker import group_leakage
        res = group_leakage(embeddings_train, embeddings_test, labels_train, labels_test,
                            group_attr=group_attr, attrs=other, min_group=min_group, seed=seed)
        for name, by_attr in res.items():
            if name in per_group:
                per_group[name]["leakage_auc"] = by_attr
        aucs = [np.mean(list(v["leakage_auc"].values()))
                for v in per_group.values() if "leakage_auc" in v]
        if len(aucs) >= 2:
            leak_gap = float(max(aucs) - min(aucs))

    tar_key = f"TAR@FAR={FAR_TARGETS[-1]:g}"
    tars = [v["tar_far"][tar_key] for v in per_group.values() if "tar_far" in v]
    tar_gap = float(max(tars) - min(tars)) if len(tars) >= 2 else None

    # Dashboard-compatible view: leakage score per group
    per_group_leakage = {}
    for name, v in per_group.items():
        if "leakage_auc" in v:
            ls = [leakage_from_auc(a) for a in v["leakage_auc"].values()]
            per_group_leakage[name] = {"mean_leakage": float(np.mean(ls)),
                                       "max_leakage": float(np.max(ls))}

    return {
        "group_attribute": group_attr,
        "per_group": per_group,
        "per_group_leakage": per_group_leakage,
        "verification_gap": tar_gap,
        "verification_gap_metric": tar_key,
        "leakage_auc_gap": leak_gap,
        "n_groups_analyzed": len(per_group),
        "max_demographic_disparity": leak_gap if leak_gap is not None else 0.0,
    }


# ─── Model card ───────────────────────────────────────────────────────────────

def build_model_card(
    dataset_info: dict,
    audit_results: dict,
    mitigation_results: dict,
    fairness_results: dict,
) -> dict:
    priv = compute_privacy_metrics(audit_results)
    card = {
        "model_card_version": "2.0",
        "framework": "ObscuraAI",
        "format_note": "Structure follows Mitchell et al. (2019), 'Model Cards for Model Reporting', FAT*.",
        "dataset": dataset_info,
        "evaluation_protocol": {
            "split": "identity-disjoint train/test",
            "probes": "logistic regression + 2-layer MLP, trained on (sanitised) train, evaluated on test",
            "leakage_score": "(AUC - 0.5) / 0.5",
            "utility": "verification TAR@FAR on test identities, cosine similarity",
        },
        "privacy_analysis": {
            "baseline": priv,
            "overall_risk": audit_results.get("__summary__", {}).get("overall_risk_level", "UNKNOWN"),
            "mean_leakage_score": priv["aggregate"]["mean_leakage_score"],
        },
        "mitigation": {
            "techniques_applied": ["leace_linear_erasure", "adversarial_grl", "gaussian_noise"],
            "comparison_table": mitigation_results.get("comparison", []),
            "utility": mitigation_results.get("utility", {}),
        },
        "fairness": fairness_results,
        "limitations": [
            "Results on the synthetic testbed validate the pipeline; they are not claims about any deployed face-recognition model."
            if dataset_info.get("synthetic") else
            "Results depend on the embedding model and dataset; re-audit after any model or data change.",
            "Probe AUC is a lower bound on leakage: a stronger attacker may extract more.",
            "LEACE guarantees removal of linearly decodable information only.",
        ],
        "recommendations": _recommendations(priv, mitigation_results),
    }
    return card


def _recommendations(priv: dict, mitig: dict) -> list:
    recs = []
    comp = {r["attribute"]: r for r in mitig.get("comparison", [])}
    for attr in ATTRIBUTES:
        r = comp.get(attr)
        if not r:
            continue
        if r.get("leace_mlp_auc", 0) > 0.6 and r.get("leace_lr_auc", 1) < 0.6:
            recs.append(f"{attr}: linear erasure removes linear leakage but an MLP probe still reaches "
                        f"AUC {r['leace_mlp_auc']:.2f}; non-linear leakage remains.")
    if priv["aggregate"]["max_auc"] >= 0.9:
        recs.append("Baseline leakage is CRITICAL (best probe AUC ≥ 0.90): do not release raw embeddings.")
    recs.append("Re-audit after any model update, fine-tuning, or dataset shift.")
    return recs
