"""
ObscuraAI multi-seed benchmark.

For each seed: generate (or load) embeddings, make an identity-disjoint split,
apply each sanitiser, train fresh LR + MLP probes on the sanitised train set,
and measure attribute AUC on the sanitised test set plus verification
TAR@FAR on test identities.

Also runs one protocol ablation: the baseline audit with a per-sample split
(identities shared between train and test), to measure how much that common
shortcut inflates measured leakage.

Outputs (results/benchmark/ for the synthetic testbed,
results/benchmark_<dataset>/ for real datasets):
  raw.json        every number from every seed
  summary.json    mean, std and 95% CI per method and metric
  RESULTS.md      tables ready for a paper or README
  privacy_utility.png, probe_gap.png

Usage:
  python -m experiments.benchmark --seeds 0 1 2 3 4 --workers 3
  python -m experiments.benchmark --dataset celeba

Per-seed results are cached; a re-run computes only the methods a cached seed
does not have yet (e.g. after a new method is added).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

OUT_DIR = ROOT / "results" / "benchmark"   # synthetic testbed


def out_dir(dataset: str) -> Path:
    return OUT_DIR if dataset == "synthetic" else ROOT / "results" / f"benchmark_{dataset}"


METHODS = [
    ("baseline", "Baseline (no defence)"),
    ("baseline_per_sample_split", "Baseline, per-sample split (ablation)"),
    ("leace", "LEACE (linear erasure)"),
    ("inlp", "INLP (iterative nullspace projection)"),
    ("grl_1", "GRL λ=1"),
    ("grl_4", "GRL λ=4"),
    ("noise_0.5", "Gaussian noise σ=0.5"),
    ("noise_1", "Gaussian noise σ=1"),
]


def run_seed(seed: int, dataset: str = "synthetic", threads: int = 2, existing: dict | None = None) -> dict:
    import warnings
    warnings.filterwarnings("ignore")
    import torch
    torch.set_num_threads(threads)
    from sklearn.model_selection import train_test_split

    from ml_engine.config import FAR_TARGETS, INLP_ITERS, attribute_schema
    from ml_engine.data.synthetic import load_dataset
    from ml_engine.module1_audit.attacker import run_attribute_audit
    from ml_engine.module1_audit.audit_pipeline import prepare_split
    from ml_engine.module2_mitigate.adversarial import (
        apply_disentangler, train_adversarial_disentangler,
    )
    from ml_engine.module2_mitigate.inlp import InlpEraser
    from ml_engine.module2_mitigate.leace import LeaceEraser
    from ml_engine.module2_mitigate.noise_injection import inject_gaussian_noise
    from ml_engine.module3_report.metrics_engine import compute_tar_at_far

    t0 = time.time()
    ds = load_dataset(dataset, seed=seed)
    schema = attribute_schema(ds)
    attrs = list(schema)
    sp = prepare_split(ds, seed)
    Xtr, Xte, ytr, yte, idte = sp["X_train"], sp["X_test"], sp["y_train"], sp["y_test"], sp["ids_test"]

    def evaluate(a, b, y1=ytr, y2=yte, ids=idte):
        r = run_attribute_audit(a, b, y1, y2, seed=seed, with_details=False, verbose=False,
                                schema=schema)
        row = {f"{x}/{p}": r[x][k]["auc_roc"] for x in attrs
               for p, k in (("lr", "logistic_regression"), ("mlp", "mlp"))}
        row.update({f"{x}/best": r[x]["best_attacker_auc"] for x in attrs})
        row["mean_best_auc"] = float(np.mean([r[x]["best_attacker_auc"] for x in attrs]))
        if ids is not None:
            tf = compute_tar_at_far(b, ids, seed=seed)
            for far in FAR_TARGETS:
                row[f"TAR@FAR={far:g}"] = tf.get(f"TAR@FAR={far:g}")
        return row

    res = dict(existing or {})
    res.update({"seed": seed, "n_train": int(len(Xtr)), "n_test": int(len(Xte))})
    todo = lambda key: key not in res          # noqa: E731

    if todo("baseline"):
        res["baseline"] = evaluate(Xtr, Xte)

    # Ablation: per-sample split (identities overlap between train and test)
    if todo("baseline_per_sample_split"):
        idx = np.arange(len(ds["embeddings"]))
        a, b = train_test_split(idx, test_size=0.2, random_state=seed, stratify=ds[attrs[0]])
        res["baseline_per_sample_split"] = evaluate(
            ds["embeddings"][a], ds["embeddings"][b],
            {x: ds[x][a] for x in attrs}, {x: ds[x][b] for x in attrs}, ids=None)

    if todo("leace"):
        nc = {x: schema[x]["n_classes"] for x in attrs}
        er = LeaceEraser().fit(Xtr, ytr, nc)
        res["leace"] = evaluate(er.transform(Xtr), er.transform(Xte))

    if todo("inlp"):
        er = InlpEraser(n_iters=INLP_ITERS, seed=seed).fit(Xtr, ytr)
        row = evaluate(er.transform(Xtr), er.transform(Xte))
        row["rank_removed"] = er.rank_removed
        res["inlp"] = row

    for lam in (1.0, 4.0):
        if todo(f"grl_{lam:g}"):
            m, h = train_adversarial_disentangler(Xtr, ytr, lam=lam, seed=seed, schema=schema)
            row = evaluate(apply_disentangler(m, Xtr), apply_disentangler(m, Xte))
            row["final_discriminator_ce"] = h["attr_loss"][-1]
            res[f"grl_{lam:g}"] = row

    for sig in (0.5, 1.0):
        if todo(f"noise_{sig:g}"):
            res[f"noise_{sig:g}"] = evaluate(inject_gaussian_noise(Xtr, sig, seed=seed),
                                             inject_gaussian_noise(Xte, sig, seed=seed + 1))

    res["runtime_s"] = round((existing or {}).get("runtime_s", 0) + time.time() - t0, 1)
    print(f"[seed {seed}] done in {res['runtime_s']}s", flush=True)
    return res


# ─── Aggregation ──────────────────────────────────────────────────────────────

T95 = {2: 12.71, 3: 4.30, 4: 3.18, 5: 2.78, 6: 2.57, 7: 2.45, 8: 2.36, 9: 2.31, 10: 2.26}


def summarise(runs: list) -> dict:
    out = {}
    for key, _ in METHODS:
        if not all(key in r for r in runs):
            continue
        metrics = sorted({m for r in runs for m in r[key]})
        out[key] = {}
        for m in metrics:
            v = np.array([r[key][m] for r in runs if r[key].get(m) is not None], dtype=float)
            if len(v) == 0:
                continue
            n = len(v)
            sd = float(v.std(ddof=1)) if n > 1 else 0.0
            out[key][m] = {"mean": float(v.mean()), "std": sd, "n": n,
                           "ci95": float(T95.get(n, 1.96) * sd / np.sqrt(n)) if n > 1 else 0.0}
    return out


def fmt(s: dict, m: str) -> str:
    if m not in s:
        return "–"
    return f"{s[m]['mean']:.3f} ± {s[m]['std']:.3f}"


def write_markdown(summary: dict, runs: list, meta: dict) -> str:
    attrs = list(meta["attributes"])
    L = []
    L.append("# ObscuraAI benchmark results\n")
    L.append(f"Dataset: **{meta['dataset']}** · seeds: {meta['seeds']} · "
             f"train/test per seed: {runs[0]['n_train']:,}/{runs[0]['n_test']:,} embeddings "
             "(identity-disjoint) · values are mean ± std over seeds.\n")
    L.append("Probe AUC: 0.5 = chance, 1.0 = attribute fully recoverable. "
             "Each cell is measured by a *fresh* probe trained on sanitised embeddings.\n")

    L.append("## Table 1. Attribute leakage (probe AUC) and verification utility\n")
    hdr = "| Method | " + " | ".join(f"{a} LR | {a} MLP" for a in attrs) + " | TAR@FAR=1e-3 | TAR@FAR=1e-2 |"
    L.append(hdr)
    L.append("|" + "---|" * (1 + 2 * len(attrs) + 2))
    for key, label in METHODS:
        if key not in summary:
            continue
        s = summary[key]
        cells = [fmt(s, f"{a}/{p}") for a in attrs for p in ("lr", "mlp")]
        cells += [fmt(s, "TAR@FAR=0.001"), fmt(s, "TAR@FAR=0.01")]
        L.append(f"| {label} | " + " | ".join(cells) + " |")
    L.append("")
    return "\n".join(L)


def plot(summary: dict, out_dir: Path, attrs: list):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    for key, label in METHODS:
        s = summary.get(key, {})
        if "TAR@FAR=0.001" not in s:
            continue
        x, xe = s["mean_best_auc"]["mean"], s["mean_best_auc"]["std"]
        y, ye = s["TAR@FAR=0.001"]["mean"], s["TAR@FAR=0.001"]["std"]
        ax.errorbar(x, y, xerr=xe, yerr=ye, fmt="o", capsize=3, label=label)
    ax.axvline(0.5, ls=":", c="grey", lw=1)
    ax.set_xlabel("Mean best-probe AUC over attributes (lower = more private)")
    ax.set_ylabel("Verification TAR@FAR=1e-3 (higher = more useful)")
    ax.set_title("Privacy / utility of sanitisers")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7, loc="lower right")
    fig.tight_layout()
    fig.savefig(out_dir / "privacy_utility.png", dpi=200)
    plt.close(fig)

    fig, axes = plt.subplots(1, len(attrs), figsize=(4 * len(attrs) + 1, 3.8), sharey=True, squeeze=False)
    axes = axes[0]
    keys = [k for k, _ in METHODS if k != "baseline_per_sample_split" and k in summary]
    labels = {k: l for k, l in METHODS}
    for ax, a in zip(axes, attrs):
        xs = np.arange(len(keys))
        for j, (p, off) in enumerate((("lr", -0.18), ("mlp", 0.18))):
            m = [summary[k][f"{a}/{p}"]["mean"] for k in keys]
            e = [summary[k][f"{a}/{p}"]["std"] for k in keys]
            ax.bar(xs + off, m, 0.36, yerr=e, capsize=2, label=p.upper())
        ax.axhline(0.5, ls=":", c="grey", lw=1)
        ax.set_xticks(xs)
        ax.set_xticklabels([labels[k].split(" (")[0] for k in keys], rotation=35, ha="right", fontsize=8)
        ax.set_title(a.replace("_", " "))
        ax.set_ylim(0.4, 1.02)
    axes[0].set_ylabel("Probe AUC")
    axes[0].legend(fontsize=8)
    fig.suptitle("Linear vs non-linear probe after each sanitiser")
    fig.tight_layout()
    fig.savefig(out_dir / "probe_gap.png", dpi=200)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--dataset", default="synthetic")
    args = ap.parse_args()

    from ml_engine.config import attribute_schema
    from ml_engine.data.synthetic import load_dataset
    ds_meta = load_dataset(args.dataset, seed=args.seeds[0])["meta"]

    out = out_dir(args.dataset)
    cache = out / "seeds"
    cache.mkdir(parents=True, exist_ok=True)
    keys = [k for k, _ in METHODS]

    def cached(seed):
        f = cache / f"{args.dataset}_seed{seed}.json"
        return json.loads(f.read_text()) if f.exists() else None

    todo = [s for s in args.seeds if not (cached(s) and all(k in cached(s) for k in keys))]
    if todo:
        prev = [cached(s) for s in todo]
        with ProcessPoolExecutor(max_workers=min(args.workers, len(todo))) as ex:
            jobs = ex.map(run_seed, todo, [args.dataset] * len(todo), [2] * len(todo), prev)
            for seed, res in zip(todo, jobs):
                (cache / f"{args.dataset}_seed{seed}.json").write_text(json.dumps(res, indent=2))
    runs = [cached(s) for s in args.seeds]
    meta = {"dataset": args.dataset, "seeds": args.seeds,
            "n_samples": runs[0]["n_train"] + runs[0]["n_test"],
            "n_identities": ds_meta.get("n_identities"),
            "attributes": attribute_schema({"meta": ds_meta}),
            "source": {k: ds_meta[k] for k in ("source", "model", "sanity", "max_ids", "max_per_id")
                       if k in ds_meta},
            "seed_runtime_s": [r["runtime_s"] for r in runs]}

    summary = summarise(runs)
    (out / "raw.json").write_text(json.dumps({"meta": meta, "runs": runs}, indent=2))
    (out / "summary.json").write_text(json.dumps({"meta": meta, "summary": summary}, indent=2))
    (out / "RESULTS.md").write_text(write_markdown(summary, runs, meta), encoding="utf-8")
    plot(summary, out, list(meta["attributes"]))
    print(f"Benchmark done ({len(runs)} seeds): {out}")


if __name__ == "__main__":
    main()
