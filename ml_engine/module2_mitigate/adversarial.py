"""
Module 2: Adversarial attribute removal with a Gradient Reversal Layer (GRL).

A post-hoc sanitiser for frozen embeddings:

    z = normalize(x + g(x))                         (residual projector, g initialised to 0)

trained with

    L = L_sim(z, x) + λ · Σ_a CE(D_a(GRL(z)), y_a)

* ``L_sim`` preserves the pairwise cosine-similarity structure of the batch
  (what verification depends on), rather than forcing z ≈ x. Forcing z ≈ x
  (the previous objective) also preserves the attribute signal, which is why
  the earlier version removed no leakage.
* ``D_a`` is a per-attribute discriminator. The GRL flips its gradient into the
  projector, so the projector learns to make attributes unpredictable while the
  discriminators keep trying to predict them. Extra discriminator-only steps
  per batch keep the adversary strong.

Evaluation never trusts the training discriminator: leakage is measured by
fresh probes trained after sanitisation (Elazar & Goldberg, 2018, showed that
adversarial removal can fool its own discriminator while fresh probes still
recover the attribute).

References:
  Ganin & Lempitsky (2015) "Unsupervised Domain Adaptation by Backpropagation", ICML.
  Morales et al. (2021) "SensitiveNets", IEEE TPAMI.
  Dhar et al. (2021) "PASS: Protected Attribute Suppression System", ICCV.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from ml_engine.config import (  # noqa: E402
    ADV_EPOCHS, ADV_LAMBDA, ADV_LAMBDA_GRID, ADV_LR, ATTRIBUTES, RANDOM_SEED,
)


class GradientReversalFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, alpha):
        ctx.alpha = alpha
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output):
        return -ctx.alpha * grad_output, None


class GradientReversal(nn.Module):
    def __init__(self, alpha: float = 1.0):
        super().__init__()
        self.alpha = alpha

    def forward(self, x):
        return GradientReversalFunction.apply(x, self.alpha)


class EmbeddingProjector(nn.Module):
    def __init__(self, dim: int, hidden: int = 512):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(dim, hidden), nn.GELU(), nn.Linear(hidden, dim))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, x):
        return F.normalize(x + self.net(x), dim=1)


class AdversarialDisentangler(nn.Module):
    def __init__(self, embed_dim: int, lam: float, schema: dict | None = None):
        super().__init__()
        schema = schema or ATTRIBUTES
        self.projector = EmbeddingProjector(embed_dim)
        self.grl = GradientReversal(lam)
        self.discriminators = nn.ModuleDict({
            a: nn.Sequential(nn.Linear(embed_dim, 256), nn.GELU(), nn.Linear(256, c["n_classes"]))
            for a, c in schema.items()
        })

        # unit-norm embeddings have coordinates ~1/sqrt(D); rescale so the
        # discriminators see O(1) inputs and can learn at a normal rate
        self.scale = float(np.sqrt(embed_dim))

    def discriminate(self, z):
        return {a: d(z * self.scale) for a, d in self.discriminators.items()}

    def forward(self, x):
        z = self.projector(x)
        return z, self.discriminate(self.grl(z))


def similarity_preservation_loss(x: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
    sx = x @ x.T
    sz = z @ z.T
    return ((sz - sx) ** 2).mean() * x.shape[1]   # scale so the term is O(1)


def train_adversarial_disentangler(
    X_train: np.ndarray,
    y_train_dict: dict,
    lam: float = ADV_LAMBDA,
    epochs: int = ADV_EPOCHS,
    seed: int = RANDOM_SEED,
    disc_steps: int = 2,
    verbose: bool = False,
    schema: dict | None = None,
):
    torch.manual_seed(seed)
    X = torch.tensor(X_train, dtype=torch.float32)
    X = F.normalize(X, dim=1)
    schema = schema or ATTRIBUTES
    attrs = list(schema)
    Y = {a: torch.tensor(y_train_dict[a], dtype=torch.long) for a in attrs}
    model = AdversarialDisentangler(X.shape[1], lam, schema)
    opt = torch.optim.Adam(model.parameters(), lr=ADV_LR)
    opt_d = torch.optim.Adam(model.discriminators.parameters(), lr=ADV_LR)
    ce = nn.CrossEntropyLoss()
    g = torch.Generator().manual_seed(seed)
    history = {"similarity_loss": [], "attr_loss": [], "total_loss": []}

    for ep in range(epochs):
        perm = torch.randperm(len(X), generator=g)
        s_tot = a_tot = 0.0
        nb = 0
        bs = min(256, len(X))   # full batches only; identical to fixed 256 when N >= 256
        for i in range(0, len(X) - bs + 1, bs):
            idx = perm[i:i + bs]
            xb = X[idx]
            # extra discriminator-only steps keep the adversary near-optimal,
            # so the projector cannot win by out-pacing a weak discriminator
            for _ in range(disc_steps):
                with torch.no_grad():
                    zd = model.projector(xb)
                ld = model.discriminate(zd)
                l_d = sum(ce(ld[a], Y[a][idx]) for a in attrs) / len(attrs)
                opt_d.zero_grad(); l_d.backward(); opt_d.step()
            z, logits = model(xb)
            l_sim = similarity_preservation_loss(xb, z)
            l_att = sum(ce(logits[a], Y[a][idx]) for a in attrs) / len(attrs)
            # GRL already multiplies the projector's gradient by -λ; the
            # discriminators see the plain CE gradient.
            loss = l_sim + l_att
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            s_tot += l_sim.item(); a_tot += l_att.item(); nb += 1
        history["similarity_loss"].append(s_tot / nb)
        history["attr_loss"].append(a_tot / nb)
        history["total_loss"].append((s_tot + a_tot) / nb)
        if verbose and (ep + 1) % 10 == 0:
            print(f"    [GRL λ={lam}] epoch {ep+1}: sim={s_tot/nb:.4f} attr={a_tot/nb:.4f}")
    model.eval()
    return model, history


def apply_disentangler(model: AdversarialDisentangler, X: np.ndarray) -> np.ndarray:
    with torch.no_grad():
        x = F.normalize(torch.tensor(X, dtype=torch.float32), dim=1)
        return model.projector(x).numpy()


def run_lambda_sweep(X_train, X_test, y_train_dict, y_test_dict, audit_fn, utility_fn,
                     lambda_grid: list = ADV_LAMBDA_GRID, seed: int = RANDOM_SEED) -> list:
    """Privacy/utility trade-off over λ. ``utility_fn(X_test_sanitised) -> dict``."""
    out = []
    for lam in lambda_grid:
        model, _ = train_adversarial_disentangler(X_train, y_train_dict, lam=lam, seed=seed)
        Xtr, Xte = apply_disentangler(model, X_train), apply_disentangler(model, X_test)
        audit = audit_fn(Xtr, Xte, y_train_dict, y_test_dict, tag=f"grl_lam{lam}")
        util = utility_fn(Xte)
        out.append({
            "lambda": lam,
            "mean_leakage_score": audit["__aggregate__"]["mean_leakage_score"],
            "max_leakage_score": audit["__aggregate__"]["max_leakage_score"],
            "auc": {a: {"lr": audit[a]["logistic_regression"]["auc_roc"],
                        "mlp": audit[a]["mlp"]["auc_roc"]} for a in ATTRIBUTES},
            **util,
        })
        print(f"    λ={lam:<5} leakage={out[-1]['mean_leakage_score']:.3f} "
              f"utility={out[-1].get('identity_utility', float('nan')):.3f}")
    return out
