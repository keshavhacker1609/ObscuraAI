"""Metrics router — aggregated privacy, utility, fairness metrics."""
from fastapi import APIRouter
from backend.services.pipeline_runner import get_cached

router = APIRouter(prefix="/metrics", tags=["Metrics"])


@router.get("/audit")
def audit_metrics():
    """Structured privacy metrics from audit."""
    audit = get_cached("audit")
    if not audit:
        return {"status": "no_results"}

    attrs = {}
    for attr in ["gender", "age_group", "ethnicity"]:
        if attr in audit:
            d = audit[attr]
            attrs[attr] = {
                "lr":    d.get("logistic_regression", {}),
                "mlp":   d.get("mlp", {}),
                "risk":  d.get("risk_level"),
                "best_auc":       d.get("best_attacker_auc"),
                "leakage_score":  d.get("best_leakage_score"),
            }

    return {
        "status":     "ok",
        "attributes": attrs,
        "summary":    audit.get("__summary__", {}),
    }


@router.get("/fairness")
def fairness_metrics():
    """Fairness metrics — per-demographic leakage disparity."""
    fairness = get_cached("fairness")
    if not fairness:
        return {"status": "no_results"}
    return {"status": "ok", "data": fairness}


@router.get("/utility")
def utility_metrics():
    """Face verification utility (TAR@FAR)."""
    tar_far = get_cached("tar_far")
    if not tar_far:
        return {"status": "no_results"}
    return {"status": "ok", "data": tar_far}


@router.get("/overview")
def overview():
    """Dashboard overview. Every value is read from the latest pipeline results."""
    audit    = get_cached("audit")      or {}
    mitig    = get_cached("mitigation") or {}
    fairness = get_cached("fairness")   or {}
    card     = get_cached("model_card") or {}
    summary  = audit.get("__summary__", {})
    comparison = mitig.get("comparison", [])
    utility  = mitig.get("utility", {}) or {}
    metric   = utility.get("metric")

    def avg(key):
        vals = [r[key] for r in comparison if r.get(key) is not None]
        return round(sum(vals) / len(vals), 2) if vals else None

    def tar(method):
        return (utility.get(method) or {}).get(metric) if metric else None

    ds = card.get("dataset", {})
    return {
        "status": "ok",
        "dataset": {
            "name": ds.get("name"),
            "synthetic": ds.get("synthetic"),
            "n_samples": ds.get("n_samples"),
            "n_identities": ds.get("n_identities"),
            "embedding_dim": ds.get("embedding_dim"),
            "attributes": ds.get("attributes", []),
        },
        "overall_risk":           summary.get("overall_risk_level", "UNKNOWN"),
        "mean_leakage_baseline":  summary.get("mean_leakage_score"),
        "max_auc_baseline":       summary.get("max_attacker_auc"),
        "avg_reduction_pct": {
            "leace": avg("leace_reduction_pct"),
            "adversarial": avg("adv_reduction_pct"),
            "noise": avg("noise_reduction_pct"),
        },
        "avg_adv_reduction_pct":  avg("adv_reduction_pct"),
        "utility_metric": metric,
        "utility": {m: tar(m) for m in ("baseline", "leace", "adversarial", "noise")},
        "verification_gap": fairness.get("verification_gap"),
        "verification_gap_metric": fairness.get("verification_gap_metric"),
        "leakage_auc_gap": fairness.get("leakage_auc_gap"),
        "mdd": fairness.get("max_demographic_disparity"),
        "n_attributes":           summary.get("n_attributes_audited"),
        "settings": mitig.get("settings", {}),
        "pipeline_status":        "completed" if audit else "idle",
    }
