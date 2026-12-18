# ObscuraAI benchmark results

Dataset: **synthetic** · seeds: [0, 1, 2, 3, 4] · train/test per seed: 9,600/2,400 embeddings (identity-disjoint) · values are mean ± std over seeds.

Probe AUC: 0.5 = chance, 1.0 = attribute fully recoverable. Each cell is measured by a *fresh* probe trained on sanitised embeddings.

## Table 1. Attribute leakage (probe AUC) and verification utility

| Method | gender LR | gender MLP | age_group LR | age_group MLP | ethnicity LR | ethnicity MLP | TAR@FAR=1e-3 | TAR@FAR=1e-2 |
|---|---|---|---|---|---|---|---|---|
| Baseline (no defence) | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.946 ± 0.006 | 0.953 ± 0.013 | 0.946 ± 0.005 | 0.971 ± 0.009 | 0.849 ± 0.009 | 0.974 ± 0.001 |
| Baseline, per-sample split (ablation) | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.958 ± 0.002 | 0.992 ± 0.003 | 0.956 ± 0.003 | 0.996 ± 0.001 | – | – |
| LEACE (linear erasure) | 0.504 ± 0.015 | 0.495 ± 0.007 | 0.501 ± 0.019 | 0.792 ± 0.076 | 0.512 ± 0.026 | 0.709 ± 0.089 | 0.825 ± 0.011 | 0.967 ± 0.002 |
| INLP (iterative nullspace projection) | 0.518 ± 0.013 | 0.498 ± 0.013 | 0.518 ± 0.031 | 0.500 ± 0.019 | 0.502 ± 0.022 | 0.499 ± 0.013 | 0.712 ± 0.008 | 0.926 ± 0.004 |
| GRL λ=1 | 0.999 ± 0.000 | 0.993 ± 0.004 | 0.913 ± 0.012 | 0.912 ± 0.041 | 0.929 ± 0.007 | 0.899 ± 0.035 | 0.829 ± 0.007 | 0.968 ± 0.002 |
| GRL λ=4 | 0.995 ± 0.005 | 0.989 ± 0.005 | 0.891 ± 0.019 | 0.858 ± 0.039 | 0.914 ± 0.007 | 0.885 ± 0.024 | 0.811 ± 0.014 | 0.962 ± 0.005 |
| Gaussian noise σ=0.5 | 0.982 ± 0.003 | 0.978 ± 0.003 | 0.845 ± 0.008 | 0.861 ± 0.014 | 0.882 ± 0.008 | 0.910 ± 0.013 | 0.793 ± 0.009 | 0.956 ± 0.002 |
| Gaussian noise σ=1 | 0.895 ± 0.010 | 0.884 ± 0.011 | 0.728 ± 0.013 | 0.717 ± 0.011 | 0.787 ± 0.008 | 0.771 ± 0.009 | 0.553 ± 0.015 | 0.842 ± 0.006 |
