"""
Real-data path, tested end to end on a tiny fake CelebA folder.

The face model is a small random network exported to ONNX with ArcFace's input
and output shape, so these tests check file parsing, alignment, ONNX inference,
the saved format and the benchmark on a dataset with its own attribute schema.
They say nothing about ArcFace's accuracy.
"""

import json

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")
pytest.importorskip("onnxruntime")
pytest.importorskip("onnx")

from ml_engine.config import attribute_schema  # noqa: E402
from ml_engine.data import real_datasets as rd  # noqa: E402
from ml_engine.data import synthetic  # noqa: E402
from ml_engine.data.face_embed import ARCFACE_DST, ArcFaceOnnx, align  # noqa: E402

N_ID, PER_ID = 24, 6
CELEBA_LMK = ARCFACE_DST * 1.2 + np.array([20.0, 40.0])   # plausible spots in a 178x218 image


def make_fake_celeba(root, seed=0):
    rng = np.random.default_rng(seed)
    img_dir = root / "img_align_celeba"
    img_dir.mkdir(parents=True)
    ident, attrs, lmks = [], [], []
    k = 0
    for i in range(N_ID):
        male, young = i % 2, (i // 2) % 2
        base = rng.integers(0, 255, (218, 178, 3), dtype=np.uint8)
        for _ in range(PER_ID):
            k += 1
            f = f"{k:06d}.jpg"
            img = np.clip(base.astype(int) + rng.integers(-20, 20, base.shape), 0, 255).astype(np.uint8)
            cv2.imwrite(str(img_dir / f), img)
            ident.append(f"{f} {1000 + i}")
            a = ["-1"] * 40
            a[20], a[39] = ("1" if male else "-1"), ("1" if young else "-1")   # Male, Young
            attrs.append(f"{f} " + " ".join(a))
            lmks.append(f"{f} " + " ".join(str(int(v)) for v in CELEBA_LMK.ravel()))
    names = ["a%d" % j for j in range(40)]
    names[20], names[39] = "Male", "Young"
    (root / "identity_CelebA.txt").write_text("\n".join(ident) + "\n")
    (root / "list_attr_celeba.txt").write_text(f"{k}\n" + " ".join(names) + "\n" + "\n".join(attrs) + "\n")
    hdr = "lefteye_x lefteye_y righteye_x righteye_y nose_x nose_y leftmouth_x leftmouth_y rightmouth_x rightmouth_y"
    (root / "list_landmarks_align_celeba.txt").write_text(f"{k}\n{hdr}\n" + "\n".join(lmks) + "\n")


def make_fake_arcface(path):
    torch = pytest.importorskip("torch")
    torch.manual_seed(0)
    net = torch.nn.Sequential(torch.nn.Conv2d(3, 8, 5, stride=4), torch.nn.Flatten(),
                              torch.nn.Linear(8 * 27 * 27, 512))
    torch.onnx.export(net, torch.zeros(1, 3, 112, 112), str(path), input_names=["input.1"],
                      dynamic_axes={"input.1": {0: "n"}}, dynamo=False)


@pytest.fixture
def fake_data(tmp_path, monkeypatch):
    monkeypatch.setattr(rd, "DATA_DIR", tmp_path)
    monkeypatch.setattr(synthetic, "DATA_DIR", tmp_path)
    make_fake_celeba(tmp_path / "celeba")
    model = tmp_path / "fake_arcface.onnx"
    make_fake_arcface(model)
    return tmp_path, model


def test_align_maps_landmarks_to_template():
    img = np.zeros((218, 178, 3), np.uint8)
    for x, y in CELEBA_LMK:
        cv2.circle(img, (int(x), int(y)), 2, (255, 255, 255), -1)
    out = align(img, CELEBA_LMK)
    assert out.shape == (112, 112, 3)
    for x, y in ARCFACE_DST:                       # landmarks land on the template points
        assert out[int(round(y)), int(round(x))].max() > 100


def test_celeba_reader(fake_data):
    root, _ = fake_data
    records, schema = rd.read_celeba(root / "celeba")
    assert len(records) == N_ID * PER_ID
    assert set(schema) == {"gender", "age_group"}
    by_id = {}
    for r in records:
        by_id.setdefault(r["identity"], set()).add(r["gender"])
    assert all(len(v) == 1 for v in by_id.values())
    sel = rd.select_identities(records, min_per_id=5, max_per_id=4, max_ids=10, seed=0)
    assert len(sel) == 40 and len({r["identity"] for r in sel}) == 10


def test_extract_save_load_and_benchmark(fake_data):
    root, model = fake_data
    path = rd.main(["celeba", "--root", str(root / "celeba"), "--model", str(model),
                    "--max-ids", "0", "--min-per-id", "2"])
    assert path.exists()
    meta = json.loads(str(np.load(path)["meta_json"]))
    assert meta["attributes"]["age_group"]["labels"] == ["Not young", "Young"]

    ds = synthetic.load_dataset("celeba")
    assert ds["embeddings"].shape == (N_ID * PER_ID, 512)
    assert np.allclose(np.linalg.norm(ds["embeddings"], axis=1), 1, atol=1e-4)
    assert list(attribute_schema(ds)) == ["gender", "age_group"]
    assert ds["meta"]["n_identities"] == N_ID

    from experiments.benchmark import run_seed
    res = run_seed(0, "celeba", threads=1)
    for k in ("baseline", "leace", "inlp", "grl_1", "noise_1"):
        assert 0 <= res[k]["gender/best"] <= 1
        assert "ethnicity/best" not in res[k]
        assert "TAR@FAR=0.001" in res[k]
    # cached results are reused: nothing is recomputed
    again = run_seed(0, "celeba", threads=1, existing=res)
    assert again["leace"] == res["leace"]


def test_arcface_onnx_output_is_unit_norm(fake_data):
    _, model = fake_data
    m = ArcFaceOnnx(model)
    e = m.embed([np.zeros((112, 112, 3), np.uint8), np.full((112, 112, 3), 200, np.uint8)])
    assert e.shape == (2, 512)
    assert np.allclose(np.linalg.norm(e, axis=1), 1, atol=1e-5)
