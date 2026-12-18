# Running the benchmark on real face embeddings

The benchmark needs face images with **identity labels** (for identity-disjoint
splits and verification TAR@FAR) and **protected-attribute labels**. Two datasets
are supported out of the box:

| Dataset | Identities | Attributes | Access |
|---|---|---|---|
| CelebA (Liu et al., ICCV 2015) | 10,177 | gender, young / not young | Free for non-commercial research |
| RFW (Wang et al., ICCV 2019) | ~12,000 | ethnicity (African, Asian, Caucasian, Indian) | By request from the authors |

Any other dataset works through a CSV (see the end of this page).

## 1. Install

```bash
pip install -r requirements.txt -r requirements-real.txt
```

`requirements-real.txt` adds only `onnxruntime` and `opencv-python-headless`.
The insightface package is not needed.

## 2. Get the face-recognition model

Download InsightFace's `buffalo_l` model pack:

```
https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_l.zip
```

Unzip it and keep `w600k_r50.onnx` (ArcFace ResNet-50 trained on WebFace600K,
512-d output). For example, put it at `models/w600k_r50.onnx`. The InsightFace
pretrained models are licensed for **non-commercial research only**.

## 3a. CelebA

Download from the official CelebA page (MMLAB, CUHK). You need:

* `img_align_celeba/` (the aligned JPEGs)
* `Anno/identity_CelebA.txt`, which the Kaggle mirror **does not** include
* `Anno/list_attr_celeba.txt`
* `Anno/list_landmarks_align_celeba.txt`

`torchvision.datasets.CelebA(root, split="all", target_type="identity", download=True)`
downloads the same files. It fetches them from Google Drive, which often hits a
download quota.

Put everything under one folder. Sub-folders are fine, because files are found by name. Then run:

```bash
python -m ml_engine.data.real_datasets celeba --root D:/data/celeba --model models/w600k_r50.onnx
```

Faces are aligned with CelebA's own 5-point landmarks, so no face detector is
needed. By default the script keeps 3,000 identities with at least 5 images each
and uses up to 10 images per identity. Change this with `--max-ids`, `--min-per-id`
and `--max-per-id`; `--max-ids 0` keeps every eligible identity. Add `--gpu` if
`onnxruntime-gpu` is installed.

## 3b. RFW

Request access from the RFW authors, Weihong Deng's group at BUPT. Then run:

```bash
python -m ml_engine.data.real_datasets rfw --root D:/data/RFW --model models/w600k_r50.onnx
```

The reader expects images at `<group>/<identity>/*.jpg` for the four groups.
Landmarks come from the `*_lmk.txt` files shipped with RFW: it takes the image file
name from the first field of each line and the last 10 numbers as x1 y1 … x5 y5. If
your copy contains already-aligned 112×112 crops and no landmark files, pass
`--aligned`.

## 4. Check the sanity line

At the end the script prints the mean cosine similarity of same-identity and
different-identity pairs:

```
sanity: mean cosine genuine 0.6xx vs impostor 0.0xx
```

With correct alignment and the right model, genuine pairs score far above
impostors. If the two are close, the landmarks are being read wrongly or the
model file is wrong, and the benchmark numbers would be meaningless. The values
are also stored in the output file and in the benchmark summary.

## 5. Run the benchmark and update the docs

```bash
python -m experiments.benchmark --dataset celeba      # → results/benchmark_celeba/
python -m experiments.benchmark --dataset rfw         # → results/benchmark_rfw/
python -m experiments.render_docs                     # fills the README and paper tables
```

Each seed draws a new identity-disjoint split and new model initialisations;
the embeddings themselves are fixed. Per-seed results are cached, so an
interrupted run resumes where it stopped.

## Any other dataset (CSV)

```csv
path,identity,gender,age_group,lmk
imgs/0001.jpg,person_17,female,young,38.1 51.7 73.5 51.5 56.0 71.7 41.5 92.4 70.7 92.2
```

```bash
python -m ml_engine.data.real_datasets csv --root my_data/labels.csv \
    --attrs gender,age_group --model models/w600k_r50.onnx --name mydata
python -m experiments.benchmark --dataset mydata
```

Paths are relative to the CSV. Attribute values can be any strings; classes are
numbered in sorted order. Without an `lmk` column, pass `--aligned` and supply
aligned crops.

## Caveats to state in a paper

* The recognition model was trained on WebFace600K. Some CelebA and RFW
  identities may also appear in its training data, which can inflate verification
  accuracy but does not change the comparison between defences.
* CelebA's `Young` flag and gender labels are annotator judgements, not
  self-reported. RFW's ethnicity groups are coarse.
* Probe AUC is a lower bound on what a stronger attacker could extract.
