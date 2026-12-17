"""
Module 2: Mitigation pipeline.

Applies three sanitisers to the same identity-disjoint split and re-audits
each with fresh probes:

  1. LEACE linear concept erasure (closed form)
  2. Adversarial removal with a Gradient Reversal Layer
  3. Gaussian noise injection

Utility is face-verification TAR@FAR on test identities. Optional sweeps over
λ (GRL) and σ (noise) trace the privacy/utility trade-off.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from ml_engine.config import (  # noqa: E402
    ADV_EPOCHS, ADV_LAMBDA, ADV_LAMBDA_GRID, ATTRIBUTES, DATASET_NAME, FAR_TARGETS,
    NOISE_SIGMA, NOISE_SIGMA_GRID, RANDOM_SEED, RESULTS_DIR,
)
from ml_engine.data.synthetic import load_dataset  # noqa: E402
from ml_engine.module1_audit.attacker import run_attribute_audit  # noqa: E402
from ml_engine.module1_audit.audit_pipeline import (  # noqa: E402
    _save_json, prepare_split, run_audit_pipeline,
)
from ml_engine.module2_mitigate.adversarial import (  # noqa: E402
    apply_disentangler, run_lambda_sweep, train_adversarial_disentangler,
)
from ml_engine.module2_mitigate.leace import LeaceEraser  # noqa: E402
from ml_engine.module2_mitigate.noise_injection import (  # noqa: E402
    inject_gaussian_noise, run_noise_sweep,
)
from ml_engine.module3_report.metrics_engine import compute_tar_at_far  # noqa: E402

N_CLASSES = {a: c["n_classes"] for a, c in ATTRIBUTES.items()}
UTILITY_KEY = f"TAR@FAR={FAR_TARGETS[0]:g}"


def make_utility_fn(ids_test, seed):
    def _u(X_test_sanitised):
        tf = compute_tar_at_far(X_test_sanitised, ids_test, seed=seed)
        tf["identity_utility"] = tf.get(UTILITY_KEY, float("nan"))
        return tf
    return _u


def run_mitigation_pipeline(
    dataset_name: str = DATASET_NAME,
    run_sweep: bool = True,
    save: bool = True,
    seed: int = RANDOM_SEED,
    split: dict = None,
    baseline: dict = None,
) -> dict:
    if split is None:
        split = prepare_split(load_dataset(dataset_name, seed=seed), seed)
    Xtr, Xte = split["X_train"], split["X_test"]
    ytr, yte = split["y_train"], split["y_test"]
    utility = make_utility_fn(split["ids_test"], seed)

    def audit(a, b, tag):
        return run_attribute_audit(a, b, ytr, yte, tag=tag, seed=seed)

    if baseline is None:
        baseline = run_audit_pipeline(split=split, tag="baseline", save=save, seed=seed)

    print("\n[Mitigation] LEACE linear erasure")
    eraser = LeaceEraser().fit(Xtr, ytr, N_CLASSES)
    Xtr_l, Xte_l = eraser.transform(Xtr), eraser.transform(Xte)
    leace = audit(Xtr_l, Xte_l, "post_leace")

    print(f"\n[Mitigation] Adversarial GRL (λ={ADV_LAMBDA})")
    model, history = train_adversarial_disentangler(Xtr, ytr, lam=ADV_LAMBDA, seed=seed)
    Xtr_a, Xte_a = apply_disentangler(model, Xtr), apply_disentangler(model, Xte)
    adv = audit(Xtr_a, Xte_a, "post_adversarial")

    print(f"\n[Mitigation] Gaussian noise (σ={NOISE_SIGMA})")
    Xtr_n = inject_gaussian_noise(Xtr, NOISE_SIGMA, seed=seed)
    Xte_n = inject_gaussian_noise(Xte, NOISE_SIGMA, seed=seed + 1)
    noise = audit(Xtr_n, Xte_n, "post_noise")

    util = {
        "metric": UTILITY_KEY,
        "baseline": utility(Xte),
        "leace": utility(Xte_l),
        "adversarial": utility(Xte_a),
        "noise": utility(Xte_n),
    }

    adv_sweep, noise_sweep = [], []
    if run_sweep:
        q = lambda a, b, y1, y2, tag="": run_attribute_audit(  # noqa: E731
            a, b, y1, y2, tag=tag, seed=seed, with_details=False, verbose=False)
        print("\n[Mitigation] λ sweep")
        adv_sweep = run_lambda_sweep(Xtr, Xte, ytr, yte, q, utility, seed=seed)
        print("\n[Mitigation] σ sweep")
        noise_sweep = run_noise_sweep(Xtr, Xte, ytr, yte, q, utility, seed=seed)

    out = {
        "settings": {"adv_lambda": ADV_LAMBDA, "adv_epochs": ADV_EPOCHS, "disc_steps": 2,
                     "lambda_grid": ADV_LAMBDA_GRID if run_sweep else [],
                     "noise_sigma": NOISE_SIGMA,
                     "sigma_grid": NOISE_SIGMA_GRID if run_sweep else [], "seed": seed},
        "baseline_results": _strip(baseline),
        "leace_results": _strip(leace),
        "adv_results": _strip(adv),
        "noise_results": _strip(noise),
        "utility": util,
        "adv_sweep": adv_sweep,
        "noise_sweep": noise_sweep,
        "comparison": _comparison(baseline, leace, adv, noise),
        "adv_training_history": history,
    }
    if save:
        _save_json(out, RESULTS_DIR / "mitigation_results.json")

    print("\n[Mitigation] best-probe AUC  baseline → LEACE | GRL | noise")
    for r in out["comparison"]:
        print(f"  {r['attribute']:10s} {r['baseline_auc']:.3f} → {r['leace_auc']:.3f} | "
              f"{r['adv_auc']:.3f} | {r['noise_auc']:.3f}")
    print(f"  {UTILITY_KEY}: {util['baseline'][UTILITY_KEY]:.3f} → "
          f"{util['leace'][UTILITY_KEY]:.3f} | {util['adversarial'][UTILITY_KEY]:.3f} | "
          f"{util['noise'][UTILITY_KEY]:.3f}")
    return out


def _comparison(base, leace, adv, noise) -> list:
    rows = []
    for a in ATTRIBUTES:
        b = base[a]["best_attacker_auc"]
        row = {"attribute": a, "baseline_auc": round(b, 4),
               "baseline_risk": base[a]["risk_level"]}
        for name, res in (("leace", leace), ("adv", adv), ("noise", noise)):
            v = res[a]["best_attacker_auc"]
            row[f"{name}_auc"] = round(v, 4)
            row[f"{name}_lr_auc"] = round(res[a]["logistic_regression"]["auc_roc"], 4)
            row[f"{name}_mlp_auc"] = round(res[a]["mlp"]["auc_roc"], 4)
            row[f"{name}_reduction"] = round(b - v, 4)
            # reduction of the above-chance part of AUC
            row[f"{name}_reduction_pct"] = round(100 * (b - v) / max(b - 0.5, 1e-8), 1)
            row[f"{name}_risk"] = res[a]["risk_level"]
        rows.append(row)
    return rows


def _strip(d: dict) -> dict:
    return {k: ({kk: vv for kk, vv in v.items() if kk != "classification_report"}
                if isinstance(v, dict) else v) for k, v in d.items()}


if __name__ == "__main__":
    run_mitigation_pipeline()
