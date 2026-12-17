"""
Pipeline Runner Service

Manages background execution of the ML pipeline with live status tracking.
Results are cached in memory and persisted to disk via the ML engine.
Each pipeline step emits a tamper-evident audit log entry.
"""

import json
import sys
import threading
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

ROOT = Path(__file__).parent.parent.parent
sys.path.insert(0, str(ROOT))

from ml_engine.config import RESULTS_DIR, PLOTS_DIR
from backend.services.audit_log import add_entry as _log

# ─── Global State ─────────────────────────────────────────────────────────────

_pipeline_state = {
    "status":       "idle",
    "progress":     0.0,
    "message":      "Ready to run",
    "started_at":   None,
    "completed_at": None,
    "error":        None,
    "dataset":      None,
    "run_id":       None,
}

_cached_results = {
    "audit":      None,
    "mitigation": None,
    "fairness":   None,
    "model_card": None,
    "plots":      {},
    "tar_far":    None,
}

_lock = threading.Lock()


# ─── State Accessors ──────────────────────────────────────────────────────────

def get_status() -> dict:
    with _lock:
        return dict(_pipeline_state)


def get_cached(key: str):
    with _lock:
        return _cached_results.get(key)


def set_cached(key: str, value):
    with _lock:
        _cached_results[key] = value


def _set_state(**kwargs):
    with _lock:
        _pipeline_state.update(kwargs)


# ─── Result Loaders (from disk) ───────────────────────────────────────────────

def _try_load_json(path: Path) -> Optional[dict]:
    try:
        if path.exists():
            with open(path) as f:
                return json.load(f)
    except Exception:
        pass
    return None


def load_results_from_disk():
    """Attempt to load prior results from disk on startup."""
    set_cached("audit",      _try_load_json(RESULTS_DIR / "audit_baseline.json"))
    set_cached("mitigation", _try_load_json(RESULTS_DIR / "mitigation_results.json"))
    set_cached("fairness",   _try_load_json(RESULTS_DIR / "fairness_results.json"))
    set_cached("model_card", _try_load_json(RESULTS_DIR / "model_card.json"))
    mitig = get_cached("mitigation") or {}
    set_cached("tar_far", (mitig.get("utility") or {}).get("baseline"))

    plots = {}
    if PLOTS_DIR.exists():
        for p in PLOTS_DIR.glob("*.png"):
            plots[p.stem] = p.name
    set_cached("plots", plots)

    if get_cached("audit"):
        _set_state(status="completed", message="Loaded previous results from disk.")
        _log(
            "Prior results loaded from disk",
            module="INIT",
            level="INFO",
            metadata={"plots": str(len(plots))},
        )


# ─── Background Pipeline ──────────────────────────────────────────────────────

def _run_pipeline_thread(dataset: str, run_sweep: bool, run_id: str):
    """Background thread target for the full ML pipeline."""
    try:
        _set_state(
            status="running", progress=5.0,
            message="Generating / loading dataset …",
            started_at=datetime.now(timezone.utc).isoformat(),
            error=None,
            dataset=dataset,
            run_id=run_id,
        )
        _log("Pipeline started", module="PIPELINE", level="INFO",
             metadata={"run_id": run_id, "dataset": dataset, "sweep": str(run_sweep)})

        # Lazy import to avoid slow startup
        from ml_engine.run_full_pipeline import main as run_full

        def _progress(pct, msg):
            _set_state(progress=float(pct), message=msg)
            _log(msg, module="PIPELINE", level="INFO", metadata={"progress": f"{pct:.0f}%"})

        res = run_full(dataset_name=dataset, run_sweep=run_sweep, progress=_progress)

        set_cached("audit", res["audit"])
        set_cached("mitigation", res["mitigation"])
        set_cached("fairness", res["fairness"])
        set_cached("tar_far", res["tar_far"])
        set_cached("model_card", res["report"])
        set_cached("plots", {k: Path(v).name for k, v in res["plots"].items() if v})

        summary = res["audit"].get("__summary__", {})
        _log(
            f"Audit: overall risk {summary.get('overall_risk_level', 'N/A')}, "
            f"max AUC {summary.get('max_attacker_auc', 0):.4f}",
            module="AUDIT", level="INFO",
            metadata={"max_auc": f"{summary.get('max_attacker_auc', 0):.4f}"},
        )
        _log(
            f"Model card generated, results SHA-256 {res['report'].get('audit_hash', 'N/A')[:16]}...",
            module="REPORT", level="INFO",
            metadata={"audit_hash": res["report"].get("audit_hash", "N/A")},
        )

        _set_state(
            status="completed", progress=100.0,
            message="Pipeline completed successfully.",
            completed_at=datetime.now(timezone.utc).isoformat(),
        )
        _log(
            f"Pipeline run {run_id} COMPLETED successfully",
            module="PIPELINE", level="INFO",
            metadata={"run_id": run_id, "risk": summary.get("overall_risk_level", "N/A")},
        )

    except Exception as exc:
        tb = traceback.format_exc()
        _set_state(
            status="error", progress=0.0,
            message=f"Pipeline failed: {exc}",
            error=tb,
        )
        _log(
            f"Pipeline run {run_id} FAILED: {exc}",
            module="PIPELINE", level="ERROR",
            metadata={"run_id": run_id, "error": str(exc)[:300]},
        )
        print(f"[PipelineRunner] ERROR:\n{tb}")


def start_pipeline(dataset: str = "synthetic", run_sweep: bool = True) -> dict:
    """Start the pipeline in a background thread."""
    import uuid
    with _lock:
        if _pipeline_state["status"] == "running":
            return {"started": False, "reason": "Pipeline already running"}

    run_id = uuid.uuid4().hex[:12].upper()
    _log(
        f"Pipeline run {run_id} triggered",
        module="PIPELINE", level="INFO",
        metadata={"run_id": run_id, "dataset": dataset, "sweep": str(run_sweep)},
    )

    t = threading.Thread(
        target=_run_pipeline_thread,
        args=(dataset, run_sweep, run_id),
        daemon=True,
    )
    t.start()
    return {"started": True, "run_id": run_id, "message": "Pipeline started in background"}


# ─── Init ─────────────────────────────────────────────────────────────────────
load_results_from_disk()
