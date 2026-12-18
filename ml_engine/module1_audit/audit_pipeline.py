"""
Module 1: Attribute leakage audit pipeline.

dataset -> identity-disjoint split -> LR + MLP probes per attribute -> summary.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from ml_engine.config import (  # noqa: E402
    DATASET_NAME, RANDOM_SEED, RESULTS_DIR, RISK_THRESHOLDS, TEST_SIZE, attribute_schema,
)
from ml_engine.data.splits import identity_split, take  # noqa: E402
from ml_engine.data.synthetic import load_dataset  # noqa: E402
from ml_engine.module1_audit.attacker import run_attribute_audit  # noqa: E402


def prepare_split(ds: dict, seed: int = RANDOM_SEED) -> dict:
    tr, te = identity_split(ds, TEST_SIZE, seed)
    attrs = list(attribute_schema(ds))
    Xtr, ytr, idtr = take(ds, tr, attrs)
    Xte, yte, idte = take(ds, te, attrs)
    return {"X_train": Xtr, "y_train": ytr, "ids_train": idtr,
            "X_test": Xte, "y_test": yte, "ids_test": idte}


def run_audit_pipeline(
    dataset_name: str = DATASET_NAME,
    embeddings: np.ndarray = None,
    labels: dict = None,
    tag: str = "baseline",
    save: bool = True,
    identity_ids: np.ndarray = None,
    seed: int = RANDOM_SEED,
    split: dict = None,
) -> dict:
    if split is None:
        if embeddings is None or labels is None:
            ds = load_dataset(dataset_name, seed=seed)
        else:
            ds = {"embeddings": embeddings, "identity_ids": identity_ids, **labels}
        split = prepare_split(ds, seed)

    kind = "identity-disjoint" if split["ids_train"] is not None else "per-sample"
    print(f"\n[Audit:{tag}] train={len(split['X_train']):,} test={len(split['X_test']):,} ({kind} split)")
    results = run_attribute_audit(split["X_train"], split["X_test"],
                                  split["y_train"], split["y_test"], tag=tag, seed=seed)
    results["__summary__"] = _build_summary(results)

    if save:
        _save_json(results, RESULTS_DIR / f"audit_{tag}.json")
    return results


def _build_summary(results: dict) -> dict:
    per = {k: v for k, v in results.items() if not k.startswith("__")}
    max_auc = float(max(v["best_attacker_auc"] for v in per.values()))
    overall = "NEGLIGIBLE"
    for level, thr in RISK_THRESHOLDS.items():
        if max_auc >= thr:
            overall = level
            break
    return {
        "mean_leakage_score": float(np.mean([v["best_leakage_score"] for v in per.values()])),
        "max_attacker_auc": max_auc,
        "overall_risk_level": overall,
        "n_attributes_audited": len(per),
    }


def _to_jsonable(obj):
    if isinstance(obj, dict):
        return {str(k): _to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_jsonable(v) for v in obj]
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    return obj


def _save_json(data, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(_to_jsonable(data), f, indent=2)


if __name__ == "__main__":
    run_audit_pipeline()
