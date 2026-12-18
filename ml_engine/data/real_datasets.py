"""
Build real face-embedding datasets for the benchmark.

Each dataset needs identity labels (for identity-disjoint splits and for
verification TAR@FAR) and at least one protected attribute.

  celeba   CelebA (Liu et al., ICCV 2015). Identities, gender (``Male``) and
           a young/old flag (``Young``). Uses CelebA's own 5-point landmarks
           for alignment. Needs the official files, including
           ``identity_CelebA.txt`` (the Kaggle mirror does not include it).
  rfw      Racial Faces in the Wild (Wang et al., ICCV 2019). Identities and
           four ethnicity groups. Access is by request from the authors.
  csv      Any dataset described by a CSV with columns
           ``path, identity, <attr1>, <attr2>, ...`` and optionally ``lmk``
           (10 space-separated numbers: x1 y1 ... x5 y5).

Writes ``ml_engine/data/<name>_embeddings.npz``, which
``load_dataset("<name>")`` and ``experiments.benchmark --dataset <name>`` read.

Examples:
  python -m ml_engine.data.real_datasets celeba --root D:/data/celeba --model models/w600k_r50.onnx
  python -m ml_engine.data.real_datasets rfw --root D:/data/RFW --model models/w600k_r50.onnx
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from ml_engine.config import DATA_DIR  # noqa: E402

RFW_GROUPS = ["African", "Asian", "Caucasian", "Indian"]


# ─── Helpers ──────────────────────────────────────────────────────────────────

def _find(root: Path, name: str) -> Path | None:
    hits = sorted(root.rglob(name))
    return hits[0] if hits else None


def _read_celeba_table(path: Path) -> tuple[list[str], dict[str, list[str]]]:
    """Read CelebA's .txt (count line, header line, rows) or the Kaggle .csv."""
    rows = {}
    if path.suffix == ".csv":
        with open(path, newline="") as f:
            r = csv.reader(f)
            header = next(r)[1:]
            for line in r:
                rows[line[0]] = line[1:]
        return header, rows
    with open(path) as f:
        f.readline()                      # image count
        header = f.readline().split()
        for line in f:
            parts = line.split()
            if parts:
                rows[parts[0]] = parts[1:]
    # landmark files label the image column too; attribute files do not
    if header and header[0].lower() in ("image_id", "file"):
        header = header[1:]
    return header, rows


def select_identities(records: list[dict], min_per_id: int, max_per_id: int,
                      max_ids: int | None, seed: int) -> list[dict]:
    """Keep identities with at least ``min_per_id`` images, sample up to
    ``max_ids`` of them and up to ``max_per_id`` images each."""
    rng = np.random.default_rng(seed)
    by_id: dict[str, list[dict]] = {}
    for r in records:
        by_id.setdefault(r["identity"], []).append(r)
    ids = sorted(i for i, v in by_id.items() if len(v) >= min_per_id)
    if max_ids and len(ids) > max_ids:
        ids = sorted(rng.choice(ids, size=max_ids, replace=False).tolist())
    out = []
    for i in ids:
        imgs = by_id[i]
        if len(imgs) > max_per_id:
            imgs = [imgs[j] for j in sorted(rng.choice(len(imgs), max_per_id, replace=False))]
        out.extend(imgs)
    return out


# ─── Dataset readers ──────────────────────────────────────────────────────────

def read_celeba(root: Path) -> tuple[list[dict], dict]:
    ident = _find(root, "identity_CelebA.txt")
    attr = _find(root, "list_attr_celeba.txt") or _find(root, "list_attr_celeba.csv")
    lmk = _find(root, "list_landmarks_align_celeba.txt") or _find(root, "list_landmarks_align_celeba.csv")
    img_dir = None
    for d in sorted(root.rglob("img_align_celeba")):
        if d.is_dir() and any(d.glob("*.jpg")):
            img_dir = d
            break
    missing = [n for n, p in (("identity_CelebA.txt", ident), ("list_attr_celeba", attr),
                              ("list_landmarks_align_celeba", lmk), ("img_align_celeba/", img_dir)) if p is None]
    if missing:
        raise FileNotFoundError(f"CelebA files not found under {root}: {', '.join(missing)}")

    ids = {}
    with open(ident) as f:
        for line in f:
            p = line.split()
            if len(p) == 2:
                ids[p[0]] = p[1]
    a_head, a_rows = _read_celeba_table(attr)
    _, l_rows = _read_celeba_table(lmk)
    i_male, i_young = a_head.index("Male"), a_head.index("Young")

    records = []
    for fname, a in a_rows.items():
        if fname not in ids or fname not in l_rows:
            continue
        records.append({
            "path": img_dir / fname,
            "identity": ids[fname],
            "gender": int(int(a[i_male]) > 0),
            "age_group": int(int(a[i_young]) > 0),
            "lmk": np.array(l_rows[fname], dtype=np.float32).reshape(5, 2),
        })
    schema = {
        "gender": {"n_classes": 2, "labels": ["Female", "Male"]},
        "age_group": {"n_classes": 2, "labels": ["Not young", "Young"]},
    }
    return records, schema


def _read_rfw_landmarks(root: Path) -> dict[str, np.ndarray]:
    """RFW ships ``<group>_lmk.txt`` files. Lines start with an image path and
    end with 10 numbers (x1 y1 ... x5 y5); keyed here by file name."""
    out = {}
    for f in root.rglob("*_lmk.txt"):
        for line in open(f):
            p = line.split()
            if len(p) < 11:
                continue
            try:
                nums = np.array(p[-10:], dtype=np.float32)
            except ValueError:
                continue
            out[Path(p[0]).name] = nums.reshape(5, 2)
    return out


def read_rfw(root: Path, aligned: bool = False) -> tuple[list[dict], dict]:
    lmks = {} if aligned else _read_rfw_landmarks(root)
    if not aligned and not lmks:
        raise FileNotFoundError(
            f"No *_lmk.txt landmark files under {root}. If the images are already "
            "aligned 112x112 crops, pass --aligned.")
    records, no_lmk = [], 0
    for g, group in enumerate(RFW_GROUPS):
        dirs = [d for d in root.rglob(group) if d.is_dir() and any(d.iterdir())]
        data_dirs = [d for d in dirs if any(x.is_dir() for x in d.iterdir())]
        if not data_dirs:
            continue
        for id_dir in sorted(x for x in data_dirs[0].iterdir() if x.is_dir()):
            for img in sorted(id_dir.glob("*.jpg")) + sorted(id_dir.glob("*.png")):
                lm = None if aligned else lmks.get(img.name)
                if not aligned and lm is None:
                    no_lmk += 1
                    continue
                records.append({"path": img, "identity": f"{group}/{id_dir.name}",
                                "ethnicity": g, "lmk": lm})
    if no_lmk:
        print(f"  skipped {no_lmk:,} RFW images without landmarks")
    if not records:
        raise FileNotFoundError(f"No RFW images found under {root} (expected <group>/<identity>/*.jpg)")
    return records, {"ethnicity": {"n_classes": 4, "labels": RFW_GROUPS}}


def read_csv_dataset(path: Path, attrs: list[str]) -> tuple[list[dict], dict]:
    base = path.parent
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    labels = {a: sorted({r[a] for r in rows}) for a in attrs}
    records = []
    for r in rows:
        lm = np.array(r["lmk"].split(), dtype=np.float32).reshape(5, 2) if r.get("lmk") else None
        records.append({"path": base / r["path"], "identity": r["identity"], "lmk": lm,
                        **{a: labels[a].index(r[a]) for a in attrs}})
    return records, {a: {"n_classes": len(v), "labels": v} for a, v in labels.items()}


# ─── Extraction ───────────────────────────────────────────────────────────────

def extract(records: list[dict], schema: dict, embed_fn, batch: int = 64) -> dict:
    """``embed_fn(list of aligned BGR crops) -> (n, D)``. Unreadable images are skipped."""
    import cv2
    from ml_engine.data.face_embed import align

    keep, embs, buf, buf_rec = [], [], [], []
    t0 = time.time()

    def flush():
        if buf:
            embs.append(embed_fn(buf))
            keep.extend(buf_rec)
            buf.clear(); buf_rec.clear()

    for i, r in enumerate(records):
        img = cv2.imread(str(r["path"]))
        face = align(img, r["lmk"]) if img is not None else None
        if face is None:
            continue
        buf.append(face); buf_rec.append(r)
        if len(buf) == batch:
            flush()
        if (i + 1) % 2000 == 0:
            rate = (i + 1) / (time.time() - t0)
            print(f"  {i + 1:,}/{len(records):,} images · {rate:.0f} img/s · "
                  f"~{(len(records) - i - 1) / rate / 60:.0f} min left", flush=True)
    flush()
    if not keep:
        raise RuntimeError("No faces could be read and aligned.")

    _, ident = np.unique([r["identity"] for r in keep], return_inverse=True)
    out = {
        "embeddings": np.concatenate(embs).astype(np.float32),
        "identity_ids": ident.astype(np.int64),
        "files": np.array([str(r["path"].name) for r in keep]),
        **{a: np.array([r[a] for r in keep], dtype=np.int64) for a in schema},
    }
    out["sanity"] = sanity_check(out["embeddings"], out["identity_ids"])
    return out


def sanity_check(E: np.ndarray, ids: np.ndarray, n: int = 20000, seed: int = 0) -> dict:
    """Mean cosine of same-identity vs different-identity pairs. With a working
    model and correct alignment genuine pairs score far higher; if the two are
    close, alignment or preprocessing is wrong."""
    rng = np.random.default_rng(seed)
    i, j = rng.integers(0, len(E), (2, n))
    same = (ids[i] == ids[j]) & (i != j)
    order = np.argsort(ids, kind="stable")
    s_ids = ids[order]
    starts = np.r_[0, np.flatnonzero(np.diff(s_ids)) + 1]
    gi, gj = [], []
    for s, e in zip(starts, np.r_[starts[1:], len(ids)]):
        if e - s >= 2:
            gi.append(order[s]); gj.append(order[s + 1])
    gen = float(np.mean(np.sum(E[gi] * E[gj], 1))) if gi else float("nan")
    imp = float(np.mean(np.sum(E[i[~same]] * E[j[~same]], 1)))
    return {"mean_genuine_cos": gen, "mean_impostor_cos": imp, "n_genuine_pairs": len(gi)}


def save(name: str, data: dict, schema: dict, info: dict) -> Path:
    path = DATA_DIR / f"{name}_embeddings.npz"
    meta = {"attributes": schema, **info, "sanity": data.pop("sanity")}
    np.savez_compressed(path, **data, meta_json=np.array(json.dumps(meta)))
    return path


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dataset", choices=["celeba", "rfw", "csv"])
    ap.add_argument("--root", type=Path, required=True, help="dataset folder, or the CSV file for 'csv'")
    ap.add_argument("--model", type=Path, required=True, help="ArcFace ONNX file (w600k_r50.onnx)")
    ap.add_argument("--attrs", default="", help="csv only: comma-separated attribute columns")
    ap.add_argument("--name", default=None, help="output name (default: the dataset name)")
    ap.add_argument("--min-per-id", type=int, default=5)
    ap.add_argument("--max-per-id", type=int, default=10)
    ap.add_argument("--max-ids", type=int, default=3000, help="0 = all identities")
    ap.add_argument("--aligned", action="store_true", help="rfw/csv: images are already aligned crops")
    ap.add_argument("--gpu", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)

    if a.dataset == "celeba":
        records, schema = read_celeba(a.root)
    elif a.dataset == "rfw":
        records, schema = read_rfw(a.root, aligned=a.aligned)
    else:
        records, schema = read_csv_dataset(a.root, [s for s in a.attrs.split(",") if s])
    print(f"{len(records):,} labelled images, {len({r['identity'] for r in records}):,} identities")
    records = select_identities(records, a.min_per_id, a.max_per_id, a.max_ids or None, a.seed)
    print(f"selected {len(records):,} images from {len({r['identity'] for r in records}):,} identities")

    from ml_engine.data.face_embed import ArcFaceOnnx
    model = ArcFaceOnnx(a.model, gpu=a.gpu)
    data = extract(records, schema, model.embed)
    s = data["sanity"]
    print(f"sanity: mean cosine genuine {s['mean_genuine_cos']:.3f} vs impostor {s['mean_impostor_cos']:.3f}")
    if not s["mean_genuine_cos"] > s["mean_impostor_cos"] + 0.2:
        print("WARNING: genuine and impostor similarity are close; check alignment and the model file.")
    name = a.name or a.dataset
    info = {"source": a.dataset, "model": a.model.name, "min_per_id": a.min_per_id,
            "max_per_id": a.max_per_id, "max_ids": a.max_ids, "selection_seed": a.seed}
    path = save(name, data, schema, info)
    print(f"saved {len(data['embeddings']):,} embeddings to {path}")
    return path


if __name__ == "__main__":
    main()
