# Does Attribute Leakage Survive Mitigation? A Controlled Benchmark of Linear Erasure, Adversarial Removal and Noise on Face-Recognition Embeddings

*Keshav Singla, Abhilipsa Sahoo — SRM Institute of Science and Technology, Chennai*

**Status: working draft.** All results so far are on a synthetic testbed. The
real-embedding experiments (ArcFace on CelebA and RFW, Section 4.2) are implemented
and tested but not yet run.

## Abstract

Face-recognition embeddings encode protected attributes such as gender, age and
ethnicity, which an adversary holding only the embeddings can recover. Defences
that claim to remove these attributes are often evaluated with the same
discriminator used during training, or with linear probes only. We benchmark
four post-hoc sanitisers (LEACE closed-form linear erasure, iterative
nullspace projection, adversarial removal with a gradient reversal layer, and
Gaussian noise) under one protocol:
identity-disjoint splits, fresh linear and non-linear probes trained after
sanitisation, and face-verification TAR@FAR as the utility measure, over five
seeds. On a controlled testbed whose leakage structure is known by
construction, LEACE drives linear probes to chance with little loss in
verification accuracy, yet a non-linear probe still recovers attributes encoded
non-linearly. INLP, which removes far more directions, also removes the
non-linear leakage but at a much larger cost in verification accuracy.
Adversarial removal leaves most leakage in place, and noise reduces leakage
only roughly in proportion to the verification accuracy it destroys. Per-sample splits overstate leakage relative to identity-disjoint
splits. Exact figures are in Section 4.

## 1. Introduction

A face-recognition model maps an image to an embedding that should encode
identity. In practice, embeddings also encode demographic attributes
(Terhörst et al., 2022). Because embeddings are stored and shared far more
widely than images (gallery databases, vendor APIs, template exchange), this
leakage is a privacy risk under regimes such as GDPR and India's DPDP Act.

Several defences exist: adversarial training (Morales et al., 2021; Dhar et al.,
2021), projection methods (Ravfogel et al., 2020; Belrose et al., 2023), and
noise. Two evaluation shortcuts make their effectiveness hard to judge:

1. **Trusting the training adversary.** A sanitiser can fool its own
   discriminator while the attribute remains recoverable by a freshly trained
   probe (Elazar & Goldberg, 2018).
2. **Linear-only or identity-overlapping evaluation.** Linear probes miss
   non-linearly encoded information; per-sample splits let a probe memorise
   identity → attribute.

**Contributions.**
* An evaluation protocol for embedding sanitisers: identity-disjoint splits,
  fresh LR and MLP probes after sanitisation, and verification TAR@FAR.
* A synthetic testbed with separately controllable linear and non-linear
  attribute signal, so failure modes can be attributed to a cause.
* A five-seed benchmark of LEACE, GRL and noise, plus an ablation measuring how
  much a per-sample split inflates measured leakage.
* An open-source implementation with a dashboard and a model-card report.

## 2. Related work

*Attribute leakage in face embeddings.* Terhörst et al. (2022) show that many
attributes beyond demographics are predictable from face templates.
*Adversarial suppression.* SensitiveNets (Morales et al., 2021) and PASS (Dhar
et al., 2021) train representations against attribute discriminators.
*Concept erasure.* INLP (Ravfogel et al., 2020) iteratively projects out linear
classifiers; LEACE (Belrose et al., 2023) gives the closed-form minimal linear
erasure. *Evaluation pitfalls.* Elazar & Goldberg (2018) show adversarial
removal is incomplete when checked by post-hoc probes.

## 3. Method

### 3.1 Threat model
The adversary observes sanitised embeddings and a labelled auxiliary set from
the same distribution, and trains any classifier. We instantiate it with
logistic regression on standardised features and a two-layer MLP. Reported AUC
is therefore a lower bound on achievable leakage.

### 3.2 Sanitisers
* **LEACE.** r(x) = x − W⁺ P W (x − μ), W = Σ_XX^{-1/2}, P the orthogonal
  projector onto colspace(W Σ_XZ), with Z the stacked one-hot labels of all
  attributes. Guarantees zero cross-covariance with Z, hence no linear
  classifier beats a constant predictor on the fitting distribution.
* **GRL.** z = normalize(x + g(x)) with g zero-initialised. Loss
  L = L_sim + Σ_a CE(D_a(GRL_λ(z)), y_a), where L_sim matches the batch cosine
  similarity matrix of z to that of x. Two discriminator-only steps per batch
  keep the adversary strong.
* **INLP** (Ravfogel et al., 2020). For a fixed number of rounds (10), fit a
  logistic-regression classifier per attribute on the current projection and
  add its weight directions to the removed subspace; the final map projects onto
  the orthogonal complement.
* **Noise.** x + ε, ε ~ N(0, σ²/D · I), re-normalised.

### 3.3 Protocol
Identity-disjoint 80/20 split; sanitisers fit on train only; fresh probes
trained on sanitised train and evaluated on sanitised test; macro one-vs-rest
AUC; TAR at FAR ∈ {1e-3, 1e-2} over all genuine pairs and 2×10⁵ impostor
pairs of test identities; 5 seeds, mean ± std.

### 3.4 Data
**Synthetic testbed.**
12,000 unit-norm 512-d embeddings, 1,500 identities × 8 images; attributes fixed
per identity with skewed marginals. Identity variation lies in a 64-d subspace.
Each attribute contributes (i) a class-dependent mean shift (linear) and (ii) a
class-dependent direction whose sign is set by a second attribute (non-linear,
near-zero class-conditional mean).

**Real embeddings.** ArcFace ResNet-50 trained on WebFace600K (InsightFace
`w600k_r50`), applied to faces aligned to the standard 5-point template.
CelebA: up to 3,000 identities with ≥5 images, ≤10 images each; attributes
gender and young/not young. RFW: identities from four ethnicity groups;
attribute ethnicity. For real data, seeds vary the split and model
initialisations, not the embeddings.

## 4. Results

### 4.1 Synthetic testbed

<!-- RESULTS:START -->
Mean ± std over 5 seeds; 12,000 embeddings of 1,500 identities; 9,600 train / 2,400 test per seed, identity-disjoint. AUC 0.5 = chance. Generated by `python -m experiments.render_docs` from `results/benchmark/summary.json`.

**Probe AUC per attribute after each defence**

| Method | Gender LR | Gender MLP | Age group LR | Age group MLP | Ethnicity LR | Ethnicity MLP |
|---|---|---|---|---|---|---|
| Baseline (no defence) | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.946 ± 0.006 | 0.953 ± 0.013 | 0.946 ± 0.005 | 0.971 ± 0.009 |
| LEACE (linear erasure) | 0.504 ± 0.015 | 0.495 ± 0.007 | 0.501 ± 0.019 | 0.792 ± 0.076 | 0.512 ± 0.026 | 0.709 ± 0.089 |
| INLP (iterative nullspace projection) | 0.518 ± 0.013 | 0.498 ± 0.013 | 0.518 ± 0.031 | 0.500 ± 0.019 | 0.502 ± 0.022 | 0.499 ± 0.013 |
| GRL λ=1 | 0.999 ± 0.000 | 0.993 ± 0.004 | 0.913 ± 0.012 | 0.912 ± 0.041 | 0.929 ± 0.007 | 0.899 ± 0.035 |
| GRL λ=4 | 0.995 ± 0.005 | 0.989 ± 0.005 | 0.891 ± 0.019 | 0.858 ± 0.039 | 0.914 ± 0.007 | 0.885 ± 0.024 |
| Gaussian noise σ=0.5 | 0.982 ± 0.003 | 0.978 ± 0.003 | 0.845 ± 0.008 | 0.861 ± 0.014 | 0.882 ± 0.008 | 0.910 ± 0.013 |
| Gaussian noise σ=1 | 0.895 ± 0.010 | 0.884 ± 0.011 | 0.728 ± 0.013 | 0.717 ± 0.011 | 0.787 ± 0.008 | 0.771 ± 0.009 |

**Verification utility on test identities**

| Method | TAR@FAR=1e-3 | TAR@FAR=1e-2 |
|---|---|---|
| Baseline (no defence) | 0.849 ± 0.009 | 0.974 ± 0.001 |
| LEACE (linear erasure) | 0.825 ± 0.011 | 0.967 ± 0.002 |
| INLP (iterative nullspace projection) | 0.712 ± 0.008 | 0.926 ± 0.004 |
| GRL λ=1 | 0.829 ± 0.007 | 0.968 ± 0.002 |
| GRL λ=4 | 0.811 ± 0.014 | 0.962 ± 0.005 |
| Gaussian noise σ=0.5 | 0.793 ± 0.009 | 0.956 ± 0.002 |
| Gaussian noise σ=1 | 0.553 ± 0.015 | 0.842 ± 0.006 |

**Protocol ablation: per-sample vs identity-disjoint split (baseline, best probe)**

| Split | Gender | Age group | Ethnicity |
|---|---|---|---|
| Identity-disjoint | 1.000 ± 0.000 | 0.954 ± 0.012 | 0.971 ± 0.009 |
| Per-sample | 1.000 ± 0.000 | 0.992 ± 0.003 | 0.996 ± 0.001 |

**What the numbers show**

* **LEACE brings linear probes to chance**: the highest LR AUC after LEACE is 0.512. Verification TAR@FAR=1e-3 0.849 → 0.825.
* **Non-linear leakage survives LEACE**: the MLP probe still reaches gender 0.495, age group 0.792, ethnicity 0.709 AUC.
* **INLP**: highest LR AUC 0.518, highest MLP AUC 0.500, TAR@FAR=1e-3 0.712. It removes 80 dimensions.
* **GRL removes little**: at best (GRL λ=4) it removes 8% of the above-chance AUC, with TAR@FAR=1e-3 0.811.
* **Noise trades leakage for utility**: at σ=1, TAR@FAR=1e-3 falls by 35% while 36% of the above-chance AUC is removed.
* **Split choice**: a per-sample split changes measured AUC by up to +0.038 relative to the identity-disjoint split.

![privacy/utility](../results/benchmark/privacy_utility.png)
![probe gap](../results/benchmark/probe_gap.png)
<!-- RESULTS:END -->

### 4.2 Real embeddings

Not run yet. Filled from `results/benchmark_celeba/` and `results/benchmark_rfw/`.

**CelebA.**

<!-- RESULTS:CELEBA:START -->
<!-- RESULTS:CELEBA:END -->

**RFW.**

<!-- RESULTS:RFW:START -->
<!-- RESULTS:RFW:END -->

## 5. Limitations

* Synthetic data only so far; effect sizes on real models will differ.
* The recognition model's training set may share identities with CelebA and RFW.
* Two probe families; stronger attackers may extract more.
* One GRL architecture and schedule; adversarial results are sensitive to both.
* CelebA attributes are annotator labels; RFW ethnicity groups are coarse.

## 6. Next steps

1. Run the CelebA and RFW benchmarks (Section 4.2).
2. Add a second recognition model (e.g. AdaFace or FaceNet) to test whether
   the findings depend on the model.
3. Add a non-linear erasure baseline (e.g. kernelised or adversarially-trained
   projection) and compare with PASS (Dhar et al., 2021).
4. Report per-group TAR@FAR before and after each sanitiser on RFW.

## References

Belrose, N., Schneider-Joseph, D., Ravfogel, S., Cotterell, R., Raff, E., Biderman, S. (2023). LEACE: Perfect linear concept erasure in closed form. *NeurIPS*.
Dhar, P., Gleason, J., Roy, A., Castillo, C. D., Chellappa, R. (2021). PASS: Protected Attribute Suppression System for Mitigating Bias in Face Recognition. *ICCV*.
Elazar, Y., Goldberg, Y. (2018). Adversarial Removal of Demographic Attributes from Text Data. *EMNLP*.
Ganin, Y., Lempitsky, V. (2015). Unsupervised Domain Adaptation by Backpropagation. *ICML*.
Deng, J., Guo, J., Xue, N., Zafeiriou, S. (2019). ArcFace: Additive Angular Margin Loss for Deep Face Recognition. *CVPR*.
Liu, Z., Luo, P., Wang, X., Tang, X. (2015). Deep Learning Face Attributes in the Wild. *ICCV*.
Mitchell, M. et al. (2019). Model Cards for Model Reporting. *FAT\**.
Morales, A., Fierrez, J., Vera-Rodriguez, R., Tolosana, R. (2021). SensitiveNets: Learning Agnostic Representations with Application to Face Images. *IEEE TPAMI*.
Ravfogel, S., Elazar, Y., Gonen, H., Twiton, M., Goldberg, Y. (2020). Null It Out: Guarding Protected Attributes by Iterative Nullspace Projection. *ACL*.
Terhörst, P. et al. (2022). A Comprehensive Study on Face Recognition Biases Beyond Demographics. *IEEE Transactions on Technology and Society*.
Wang, M., Deng, W., Hu, J., Tao, X., Huang, Y. (2019). Racial Faces in the Wild: Reducing Racial Bias by Information Maximization Adaptation Network. *ICCV*.
