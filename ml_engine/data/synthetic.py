"""
Controlled synthetic testbed for attribute leakage in face embeddings.

This is NOT real face data. It is a generative model of face-recognition
embeddings whose leakage structure is known exactly, so that auditing and
mitigation methods can be validated before they are run on real embeddings
(see ``ml_engine/data/real_datasets.py``).

Generative model (per identity i, per image j):

    p_i    = B u_i + a_lin * L(attrs_i) + a_nl * Q(attrs_i)      (identity prototype)
    x_ij   = normalize(p_i + sigma_intra * e_ij)

* ``B``    orthonormal basis of a low-dimensional identity subspace (``id_dim``).
* ``e_ij`` within-identity noise, mostly inside the identity subspace.

* ``u_i``  random unit identity vector in the subspace.
* ``L``    linear attribute signal: one direction per attribute class, so a
           linear probe can read it (class-conditional mean shift).
* ``Q``    sign-flipped (XOR-like) attribute signal: the direction encoding
           attribute A flips with the value of a second attribute B. Its
           class-conditional mean is near zero, so linear probes and linear
           erasure (LEACE) mostly miss it, while a non-linear probe can still
           recover it. This mirrors the observation that linear concept
           erasure does not remove non-linearly encoded information.

Attributes are fixed per identity (an identity has one gender/ethnicity/age
group), unlike the earlier per-image sampling.
"""

from __future__ import annotations

import sys
from pathlib import Path

import json

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from ml_engine.config import (  # noqa: E402
    ATTRIBUTES, DATA_DIR, EMBEDDING_DIM, RANDOM_SEED, SYNTHETIC
)

ATTR_PROBS = {
    "gender":    [0.52, 0.48],
    "age_group": [0.08, 0.55, 0.30, 0.07],
    "ethnicity": [0.35, 0.20, 0.25, 0.12, 0.08],
}

# For the XOR-like component: attribute -> (modulating attribute, sign per class)
XOR_PAIRS = {
    "gender":    ("ethnicity", np.array([+1, -1, +1, -1, -1])),
    "age_group": ("gender",    np.array([+1, -1])),
    "ethnicity": ("age_group", np.array([+1, +1, -1, -1])),
}


def _unit_rows(rng: np.random.Generator, n: int, d: int) -> np.ndarray:
    v = rng.standard_normal((n, d)).astype(np.float32)
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def _l2n(x: np.ndarray) -> np.ndarray:
    return x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-12)


def generate_synthetic_dataset(
    n: int = SYNTHETIC["n_samples"],
    embed_dim: int = EMBEDDING_DIM,
    imgs_per_id: int = SYNTHETIC["imgs_per_identity"],
    a_lin: float = SYNTHETIC["a_lin"],
    a_nl: float = SYNTHETIC["a_nl"],
    sigma_intra: float = SYNTHETIC["sigma_intra"],
    id_dim: int = SYNTHETIC["identity_dim"],
    seed: int = RANDOM_SEED,
    save: bool = False,
) -> dict:
    """Generate the synthetic embedding testbed. Fully determined by ``seed``."""
    rng = np.random.default_rng(seed)
    n_id = n // imgs_per_id
    n = n_id * imgs_per_id

    # 1. Identity-level attributes
    id_attrs = {
        a: rng.choice(len(p), size=n_id, p=p) for a, p in ATTR_PROBS.items()
    }

    # 2. Identity prototypes in a low-dimensional subspace (real face embeddings
    #    have low intrinsic dimension, so impostor similarities are spread out)
    basis, _ = np.linalg.qr(rng.standard_normal((embed_dim, id_dim)))
    proto = (_unit_rows(rng, n_id, id_dim) @ basis.T).astype(np.float32)
    for attr, cfg in ATTRIBUTES.items():
        k = cfg["n_classes"]
        lin_dirs = _unit_rows(rng, k, embed_dim)
        proto += a_lin * lin_dirs[id_attrs[attr]]

        mod_attr, signs = XOR_PAIRS[attr]
        nl_dirs = _unit_rows(rng, k, embed_dim)
        s = signs[id_attrs[mod_attr]][:, None].astype(np.float32)
        proto += a_nl * s * nl_dirs[id_attrs[attr]]

    # 3. Images per identity
    identity_ids = np.repeat(np.arange(n_id), imgs_per_id)
    # within-identity variation: mostly inside the identity subspace, plus a
    # small isotropic component
    noise_sub = (rng.standard_normal((n, id_dim)) / np.sqrt(id_dim)) @ basis.T
    noise_iso = rng.standard_normal((n, embed_dim)) / np.sqrt(embed_dim)
    noise = (0.9 * noise_sub + 0.4 * noise_iso).astype(np.float32)
    emb = _l2n(proto[identity_ids] + sigma_intra * noise).astype(np.float32)

    # Shuffle sample order
    perm = rng.permutation(n)
    ds = {
        "embeddings":   emb[perm],
        "identity_ids": identity_ids[perm],
        **{a: id_attrs[a][identity_ids][perm] for a in ATTRIBUTES},
    }
    ds["meta"] = {
        "name": "ObscuraAI synthetic testbed",
        "synthetic": True,
        "n_samples": int(n), "n_identities": int(n_id), "embedding_dim": int(embed_dim),
        "a_lin": a_lin, "a_nl": a_nl, "sigma_intra": sigma_intra,
        "identity_dim": id_dim, "seed": int(seed),
        "attributes": ATTRIBUTES,
    }

    if save:
        out = DATA_DIR / "synthetic_embeddings.npz"
        np.savez_compressed(out, **{k: v for k, v in ds.items() if k != "meta"})
    return ds


def load_dataset(dataset_name: str = "synthetic", seed: int = RANDOM_SEED) -> dict:
    """
    Load a dataset as a dict with keys:
    embeddings (N, D), identity_ids (N,) or None, one array per attribute, meta.

    * ``synthetic``  regenerated deterministically from ``seed``.
    * ``uploaded``   ``data/uploaded_embeddings.npz`` (from the API upload route).
    * anything else  ``data/<name>_embeddings.npz``, written by
      ``python -m ml_engine.data.real_datasets`` (e.g. ``celeba``, ``rfw``).

    ``meta["attributes"]`` gives the dataset's attribute schema.
    """
    if dataset_name == "synthetic":
        return generate_synthetic_dataset(seed=seed)

    path = DATA_DIR / f"{dataset_name}_embeddings.npz"
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Build it with: python -m ml_engine.data.real_datasets {dataset_name} ...")
    data = np.load(path, allow_pickle=False)
    ds = {k: data[k] for k in data.files if k not in ("meta_json", "files")}
    stored = json.loads(str(data["meta_json"])) if "meta_json" in data.files else {}
    ds["embeddings"] = _l2n(ds["embeddings"].astype(np.float32))
    if "identity_ids" not in ds:
        ds["identity_ids"] = None  # verification utility cannot be computed
    schema = stored.get("attributes") or {a: c for a, c in ATTRIBUTES.items() if a in ds}
    ds["meta"] = {**stored, "name": dataset_name, "synthetic": False, "attributes": schema,
                  "n_samples": int(len(ds["embeddings"])),
                  "n_identities": None if ds["identity_ids"] is None else int(len(np.unique(ds["identity_ids"]))),
                  "embedding_dim": int(ds["embeddings"].shape[1])}
    return ds


if __name__ == "__main__":
    d = generate_synthetic_dataset()
    print(d["meta"])
    for a in ATTRIBUTES:
        print(a, np.bincount(d[a]))
