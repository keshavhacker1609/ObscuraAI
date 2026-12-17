"""
ObscuraAI full pipeline (single seed), producing the files the dashboard reads.

  Module 1  audit       identity-disjoint split, LR + MLP probes per attribute
  Module 2  mitigate    LEACE, adversarial GRL, Gaussian noise (+ optional sweeps)
  Module 3  report      fairness, plots, model card

For the multi-seed research benchmark use ``python -m experiments.benchmark``.

Usage:
  python ml_engine/run_full_pipeline.py [--dataset synthetic|uploaded|real] [--skip-sweep]
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
from ml_engine.config import RANDOM_SEED, RESULTS_DIR  # noqa: E402
from ml_engine.data.synthetic import load_dataset  # noqa: E402
from ml_engine.module1_audit.audit_pipeline import (  # noqa: E402
    _save_json, prepare_split, run_audit_pipeline,
)
from ml_engine.module2_mitigate.mitigation_pipeline import run_mitigation_pipeline  # noqa: E402
from ml_engine.module3_report.metrics_engine import compute_fairness  # noqa: E402
from ml_engine.module3_report.report_generator import generate_full_report  # noqa: E402
from ml_engine.module3_report.visualizer import generate_all_plots  # noqa: E402


def main(dataset_name: str = "synthetic", run_sweep: bool = True, seed: int = RANDOM_SEED,
         progress=None) -> dict:
    def step(pct, msg):
        print(f"\n[Pipeline {pct:>3.0f}%] {msg}")
        if progress:
            progress(pct, msg)

    t0 = time.time()
    step(5, f"Loading dataset '{dataset_name}'")
    ds = load_dataset(dataset_name, seed=seed)
    split = prepare_split(ds, seed)

    step(15, "Module 1: attribute leakage audit")
    audit = run_audit_pipeline(split=split, tag="baseline", save=True, seed=seed)

    step(35, "Module 2: mitigation (LEACE, GRL, noise)")
    mitigation = run_mitigation_pipeline(split=split, baseline=audit, run_sweep=run_sweep,
                                         save=True, seed=seed)

    step(70, "Module 3: fairness across ethnicity groups")
    fairness = compute_fairness(split["X_test"], split["ids_test"], split["y_test"],
                                embeddings_train=split["X_train"],
                                labels_train=split["y_train"], seed=seed)
    _save_json(fairness, RESULTS_DIR / "fairness_results.json")

    step(85, "Module 3: plots")
    plots = generate_all_plots(
        audit_baseline=audit,
        audit_post_adv=mitigation["leace_results"],
        mitigation_results=mitigation,
        fairness_results=fairness,
    )

    step(95, "Module 3: model card")
    report = generate_full_report(audit, mitigation, fairness, plots,
                                  dataset_info=ds["meta"], save=True)

    step(100, f"Done in {time.time() - t0:.0f}s")
    return {"audit": audit, "mitigation": mitigation, "fairness": fairness,
            "tar_far": mitigation["utility"]["baseline"], "plots": plots, "report": report}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="ObscuraAI full pipeline")
    ap.add_argument("--dataset", default="synthetic", choices=["synthetic", "uploaded", "real"])
    ap.add_argument("--skip-sweep", action="store_true")
    ap.add_argument("--seed", type=int, default=RANDOM_SEED)
    a = ap.parse_args()
    main(a.dataset, run_sweep=not a.skip_sweep, seed=a.seed)
