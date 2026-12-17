"""
Module 3: Report generator.

Builds a JSON model card (structure after Mitchell et al., 2019) and a SHA-256
digest of the core results. The digest lets anyone holding the published hash
detect later edits to those results; it is not a signature and does not prove
who produced them.
"""

import hashlib
import json
import sys
from pathlib import Path
from datetime import datetime, timezone

sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from ml_engine.config import RESULTS_DIR, ATTRIBUTES
from ml_engine.module3_report.metrics_engine import (
    compute_privacy_metrics, build_model_card
)


def _sha256_report(data: dict) -> str:
    """Compute a deterministic SHA-256 over the structured audit data."""
    def _convert(obj):
        if hasattr(obj, "item"):   return obj.item()   # numpy scalar
        if hasattr(obj, "tolist"): return obj.tolist()  # numpy array
        return obj

    def _recurse(obj):
        if isinstance(obj, dict):  return {k: _recurse(v) for k, v in sorted(obj.items())}
        if isinstance(obj, list):  return [_recurse(i) for i in obj]
        return _convert(obj)

    normalised = _recurse(data)
    raw = json.dumps(normalised, sort_keys=True, separators=(",", ":"), default=str).encode()
    return hashlib.sha256(raw).hexdigest()


def generate_full_report(
    audit_baseline: dict,
    mitigation_results: dict,
    fairness_results: dict,
    plot_paths: dict,
    dataset_info: dict = None,
    save: bool = True,
) -> dict:
    """
    Assemble the model card and a SHA-256 digest of the core results.

    Returns
    -------
    Model card dict with an `audit_hash` (results digest) field.
    """
    if dataset_info is None:
        dataset_info = {"name": "unspecified"}
    dataset_info = {**dataset_info, "attributes": list(ATTRIBUTES.keys())}

    model_card = build_model_card(
        dataset_info=dataset_info,
        audit_results=audit_baseline,
        mitigation_results=mitigation_results,
        fairness_results=fairness_results,
    )

    # ── Results digest ────────────────────────────────────────────────────────
    # Covers the core audit + mitigation data only (not timestamps/plots)
    audit_payload = {
        "baseline_summary": audit_baseline.get("__summary__", {}),
        "comparison":       mitigation_results.get("comparison", []),
        "fairness_mdd":     fairness_results.get("max_demographic_disparity", 0),
        "dataset":          dataset_info,
    }
    audit_hash = _sha256_report(audit_payload)

    # Flat utility view for the dashboard: "TAR@FAR=0.001 · leace" -> value
    util = mitigation_results.get("utility", {})
    flat = {}
    for method in ("baseline", "leace", "adversarial", "noise"):
        for k, v in (util.get(method) or {}).items():
            if k.startswith("TAR@"):
                flat[f"{k} · {method}"] = v
    if util.get("baseline"):
        flat["mean_genuine_similarity"] = util["baseline"].get("mean_genuine_similarity")
    model_card["utility"] = flat

    model_card["generated_at"]    = datetime.now(timezone.utc).isoformat()
    model_card["audit_hash"]       = audit_hash
    model_card["visualizations"]   = {
        k: str(Path(v).name) for k, v in plot_paths.items() if v
    }
    model_card["attribute_narratives"] = _generate_narratives(mitigation_results.get("comparison", []))

    if save:
        out = RESULTS_DIR / "model_card.json"
        _save_json(model_card, out)
        print(f"[Report] Model card saved to {out}")
        print(f"[Report] Audit SHA-256: {audit_hash}")

    return model_card


def _generate_narratives(comparison: list) -> dict:
    out = {}
    for r in comparison:
        label = r["attribute"].replace("_", " ").title()
        out[r["attribute"]] = (
            f"{label}: best-probe AUC {r['baseline_auc']:.3f} ({r['baseline_risk']}). "
            f"After LEACE: LR {r['leace_lr_auc']:.3f}, MLP {r['leace_mlp_auc']:.3f}. "
            f"After GRL: {r['adv_auc']:.3f}. After noise: {r['noise_auc']:.3f}."
        )
    return out


def _save_json(data: dict, path: Path):
    import numpy as np

    def _convert(obj):
        if isinstance(obj, np.integer):  return int(obj)
        if isinstance(obj, np.floating): return float(obj)
        if isinstance(obj, np.ndarray):  return obj.tolist()
        return obj

    def _recurse(obj):
        if isinstance(obj, dict):  return {k: _recurse(v) for k, v in obj.items()}
        if isinstance(obj, list):  return [_recurse(i) for i in obj]
        return _convert(obj)

    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(_recurse(data), f, indent=2)
