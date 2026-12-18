"""
ArcFace embeddings with onnxruntime, no insightface package needed.

Model: the ArcFace ResNet-50 trained on WebFace600K that ships as
``w600k_r50.onnx`` inside InsightFace's ``buffalo_l`` model pack. Its licence
allows non-commercial research use only.

Alignment: the standard 5-point similarity transform to the 112x112 ArcFace
template (left eye, right eye, nose tip, left mouth corner, right mouth corner),
the same template InsightFace uses.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

ARCFACE_DST = np.array([
    [38.2946, 51.6963],
    [73.5318, 51.5014],
    [56.0252, 71.7366],
    [41.5493, 92.3655],
    [70.7299, 92.2041],
], dtype=np.float32)


def align(img: np.ndarray, landmarks: np.ndarray | None, size: int = 112) -> np.ndarray | None:
    """Warp a BGR image to the ArcFace template. ``landmarks`` is (5, 2) in
    image pixels. With ``landmarks=None`` the image is assumed already aligned
    and is only resized."""
    import cv2
    if landmarks is None:
        return cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)
    src = np.asarray(landmarks, dtype=np.float32).reshape(5, 2)
    M, _ = cv2.estimateAffinePartial2D(src, ARCFACE_DST * (size / 112.0), method=cv2.LMEDS)
    if M is None:
        return None
    return cv2.warpAffine(img, M, (size, size), borderValue=0.0)


class ArcFaceOnnx:
    def __init__(self, model_path: str | Path, gpu: bool = False):
        import onnxruntime as ort
        providers = (["CUDAExecutionProvider"] if gpu else []) + ["CPUExecutionProvider"]
        self.sess = ort.InferenceSession(str(model_path), providers=providers)
        inp = self.sess.get_inputs()[0]
        self.input_name = inp.name
        self.size = int(inp.shape[2]) if isinstance(inp.shape[2], int) else 112

    def embed(self, faces: list[np.ndarray]) -> np.ndarray:
        """``faces``: aligned BGR uint8 crops. Returns L2-normalised (N, D) float32."""
        x = np.stack(faces).astype(np.float32)[..., ::-1]      # BGR -> RGB
        x = ((x - 127.5) / 127.5).transpose(0, 3, 1, 2)         # NCHW, [-1, 1]
        out = self.sess.run(None, {self.input_name: np.ascontiguousarray(x)})[0]
        return (out / (np.linalg.norm(out, axis=1, keepdims=True) + 1e-12)).astype(np.float32)
