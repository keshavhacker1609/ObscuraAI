"""
Extract real face-recognition embeddings for the audit.

Runs a pretrained ArcFace model (InsightFace ``buffalo_l``, 512-d) over a
labelled face dataset and writes ``ml_engine/data/real_embeddings.npz`` in the
format ``load_dataset("real")`` expects.

Supported label CSVs
  * FairFace (Kärkkäinen & Joo, WACV 2021): columns file, age, gender, race.
    FairFace has no identity labels, so verification utility (TAR@FAR) is not
    computed; leakage and LEACE/GRL/noise comparisons still run.
  * Generic: columns file, gender, age_group, ethnicity [, identity] already
    using this project's class indices.

Install (separate from the core requirements; needs ~300 MB of model weights,
which InsightFace downloads on first use):
    pip install -r requirements-real.txt

Usage:
    python ml_engine/data/real_embeddings.py --images path/to/fairface \
        --labels path/to/fairface_label_val.csv --format fairface
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from ml_engine.config import DATA_DIR  # noqa: E402

# FairFace -> project classes (see config.ATTRIBUTES)
FAIRFACE_GENDER = {"Female": 0, "Male": 1}
FAIRFACE_AGE = {  # 10-19 is mapped to 0-18 (FairFace bins do not split at 18)
    "0-2": 0, "3-9": 0, "10-19": 0,
    "20-29": 1, "30-39": 1,
    "40-49": 2, "50-59": 2,
    "60-69": 3, "more than 70": 3,
}
FAIRFACE_RACE = {
    "White": 0, "Black": 1, "East Asian": 2, "Southeast Asian": 2,
    "Indian": 3, "Latino_Hispanic": 4, "Middle Eastern": 4,
}


def read_labels(path: Path, fmt: str) -> list[dict]:
    rows = []
    with open(path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if fmt == "fairface":
                rows.append({"file": r["file"], "gender": FAIRFACE_GENDER[r["gender"]],
                             "age_group": FAIRFACE_AGE[r["age"]],
                             "ethnicity": FAIRFACE_RACE[r["race"]]})
            else:
                row = {"file": r["file"], "gender": int(r["gender"]),
                       "age_group": int(r["age_group"]), "ethnicity": int(r["ethnicity"])}
                if r.get("identity"):
                    row["identity"] = r["identity"]
                rows.append(row)
    return rows


def extract(images: Path, rows: list[dict], det_size: int = 224, limit: int | None = None) -> dict:
    import cv2
    from insightface.app import FaceAnalysis

    app = FaceAnalysis(name="buffalo_l", allowed_modules=["detection", "recognition"])
    app.prepare(ctx_id=-1, det_size=(det_size, det_size))   # ctx_id=0 for GPU

    keep, embs = [], []
    for i, r in enumerate(rows[:limit] if limit else rows):
        img = cv2.imread(str(images / r["file"]))
        if img is None:
            continue
        faces = app.get(img)
        if not faces:
            continue
        face = max(faces, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))
        embs.append(face.normed_embedding.astype(np.float32))
        keep.append(r)
        if (i + 1) % 500 == 0:
            print(f"  {i + 1}/{len(rows)} processed, {len(keep)} faces kept", flush=True)

    out = {
        "embeddings": np.stack(embs),
        "gender": np.array([r["gender"] for r in keep]),
        "age_group": np.array([r["age_group"] for r in keep]),
        "ethnicity": np.array([r["ethnicity"] for r in keep]),
    }
    if keep and "identity" in keep[0]:
        _, out["identity_ids"] = np.unique([r["identity"] for r in keep], return_inverse=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", type=Path, required=True)
    ap.add_argument("--labels", type=Path, required=True)
    ap.add_argument("--format", choices=["fairface", "generic"], default="fairface")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--out", type=Path, default=DATA_DIR / "real_embeddings.npz")
    a = ap.parse_args()

    rows = read_labels(a.labels, a.format)
    print(f"{len(rows):,} labelled images")
    data = extract(a.images, rows, limit=a.limit)
    np.savez_compressed(a.out, **data)
    print(f"Saved {len(data['embeddings']):,} embeddings → {a.out}")


if __name__ == "__main__":
    main()
