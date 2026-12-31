"""Pretrained InsightFace (SCRFD + ArcFace) feature extractor."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
import onnxruntime as ort

import config


@dataclass
class ExtractedFace:
    """Single detected face with bounding box, landmarks, confidence, and ArcFace embedding."""

    bbox: tuple[float, float, float, float]
    det_score: float
    kps: Optional[np.ndarray] = None
    embedding: Optional[np.ndarray] = None


def _get_available_providers() -> list[str]:
    """Select GPU CUDA provider when available, otherwise CPUExecutionProvider."""
    available = ort.get_available_providers()
    providers: list[str] = []
    if "CUDAExecutionProvider" in available:
        providers.append("CUDAExecutionProvider")
    if "DmlExecutionProvider" in available:
        providers.append("DmlExecutionProvider")
    providers.append("CPUExecutionProvider")
    return providers


class FeatureExtractor:
    """Wrapper around InsightFace ArcFace (buffalo_l: SCRFD-10GF + w600k_r50)."""

    def __init__(
        self,
        model_name: str = config.INSIGHTFACE_MODEL_NAME,
        det_size: tuple[int, int] = config.DET_SIZE,
    ) -> None:
        self.model_name = model_name
        self.det_size = det_size
        self.providers = _get_available_providers()
        self.backend_name = f"InsightFace ({model_name}) / ONNXRuntime ({self.providers[0]})"

        from insightface.app import FaceAnalysis

        # Keep only detection + recognition modules for faster inference & lower RAM
        self.app = FaceAnalysis(
            name=self.model_name,
            allowed_modules=["detection", "recognition"],
            providers=self.providers,
        )
        ctx_id = 0 if ("CUDAExecutionProvider" in self.providers or "DmlExecutionProvider" in self.providers) else -1
        self.app.prepare(ctx_id=ctx_id, det_size=self.det_size)

    def detect_and_extract(self, image_bgr: np.ndarray, extract_embedding: bool = True) -> list[ExtractedFace]:
        """Detect faces and optionally extract 512-D L2-normalized ArcFace embeddings."""
        if image_bgr is None or image_bgr.size == 0:
            return []

        raw_faces = self.app.get(image_bgr)
        faces: list[ExtractedFace] = []
        for f in raw_faces:
            bbox = tuple(float(v) for v in f.bbox[:4])
            det_score = float(getattr(f, "det_score", 0.0))
            kps = np.asarray(f.kps, dtype=np.float32) if getattr(f, "kps", None) is not None else None
            emb: Optional[np.ndarray] = None
            if extract_embedding:
                raw_emb = getattr(f, "normed_embedding", None)
                if raw_emb is None:
                    raw_emb = getattr(f, "embedding", None)
                if raw_emb is not None:
                    vec = np.asarray(raw_emb, dtype=np.float32)
                    norm = float(np.linalg.norm(vec))
                    if norm > 1e-8:
                        emb = vec / norm
            faces.append(ExtractedFace(bbox=bbox, det_score=det_score, kps=kps, embedding=emb))
        return faces
