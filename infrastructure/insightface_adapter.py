"""InsightFace (SCRFD-10GF + ArcFace w600k_r50) concrete adapters."""

from __future__ import annotations

from typing import Optional

try:
    import cv2  # type: ignore
except ImportError as exc:
    cv2 = None
    _CV2_IMPORT_ERROR = exc
else:
    _CV2_IMPORT_ERROR = None
import numpy as np
import onnxruntime as ort

import config
from domain.entities import Face, FaceEmbedding
from domain.interfaces import FaceDetector, FeatureExtractor
from infrastructure.logging_config import get_logger

logger = get_logger("faceid_ai.insightface")


def _select_providers() -> list[str]:
    avail = ort.get_available_providers()
    providers: list[str] = []
    if "CUDAExecutionProvider" in avail:
        providers.append("CUDAExecutionProvider")
    if "DmlExecutionProvider" in avail:
        providers.append("DmlExecutionProvider")
    providers.append("CPUExecutionProvider")
    return providers


class InsightFaceFeatureExtractor(FeatureExtractor):
    """Concrete FeatureExtractor backed by InsightFace ArcFace + ONNX Runtime."""

    def __init__(
        self,
        model_name: str = config.INSIGHTFACE_MODEL_NAME,
        det_size: tuple[int, int] = config.DET_SIZE,
        min_face_size: int = config.MIN_FACE_SIZE_PX,
        default_min_det_score: float = config.MIN_DET_SCORE,
    ) -> None:
        self.model_name = model_name
        self.det_size = det_size
        self.min_face_size = min_face_size
        self.default_min_det_score = default_min_det_score
        self.providers = _select_providers()
        self._backend_name = f"InsightFace ({model_name}) / ONNXRuntime ({self.providers[0]})"

        from insightface.app import FaceAnalysis

        logger.info("Initializing %s", self._backend_name)
        self.app = FaceAnalysis(
            name=self.model_name,
            allowed_modules=["detection", "recognition"],
            providers=self.providers,
        )
        ctx_id = 0 if ("CUDAExecutionProvider" in self.providers or "DmlExecutionProvider" in self.providers) else -1
        self.app.prepare(ctx_id=ctx_id, det_size=self.det_size)

    @property
    def backend_name(self) -> str:
        return self._backend_name

    @staticmethod
    def _enhance_low_light(image_bgr: np.ndarray) -> np.ndarray:
        """Apply gentle LAB-CLAHE lighting enhancement only for dim frames."""
        lab = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2LAB)
        l_ch, a_ch, b_ch = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        l_enh = clahe.apply(l_ch)
        return cv2.cvtColor(cv2.merge((l_enh, a_ch, b_ch)), cv2.COLOR_LAB2BGR)

    def detect_and_extract(self, image_bgr: np.ndarray, min_det_score: float | None = None) -> list[FaceEmbedding]:
        if image_bgr is None or image_bgr.size == 0:
            return []
        thr = self.default_min_det_score if min_det_score is None else float(min_det_score)
        h, w = image_bgr.shape[:2]
        raw_faces = self.app.get(image_bgr)

        # Safe low-light fallback: only retry on CLAHE-enhanced copy if no face was found in a dim image
        if not raw_faces:
            gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
            if float(np.mean(gray)) < config.LOW_BRIGHTNESS_THRESHOLD:
                logger.info("Dim frame detected (mean=%.1f); retrying SCRFD+ArcFace on CLAHE copy.", float(np.mean(gray)))
                raw_faces = self.app.get(self._enhance_low_light(image_bgr))

        results: list[FaceEmbedding] = []

        for rf in raw_faces:
            det_score = float(getattr(rf, "det_score", 0.0))
            if det_score < thr:
                continue
            x1, y1, x2, y2 = (float(v) for v in rf.bbox[:4])
            cx1, cy1 = max(0.0, x1), max(0.0, y1)
            cx2, cy2 = min(float(w), x2), min(float(h), y2)
            if (cx2 - cx1) < self.min_face_size or (cy2 - cy1) < self.min_face_size:
                continue

            raw_emb = getattr(rf, "normed_embedding", None)
            if raw_emb is None:
                raw_emb = getattr(rf, "embedding", None)
            if raw_emb is None:
                continue
            vec = np.asarray(raw_emb, dtype=np.float32)
            norm = float(np.linalg.norm(vec))
            if norm <= 1e-8:
                continue
            vec = vec / norm

            lmk: Optional[np.ndarray] = (
                np.asarray(rf.kps, dtype=np.float32) if getattr(rf, "kps", None) is not None else None
            )
            face = Face(bbox=(cx1, cy1, cx2, cy2), det_score=det_score, landmarks=lmk)
            results.append(FaceEmbedding(vector=vec, face=face))

        return results


class InsightFaceDetector(FaceDetector):
    """Concrete FaceDetector delegating to InsightFaceFeatureExtractor."""

    def __init__(self, extractor: InsightFaceFeatureExtractor) -> None:
        self.extractor = extractor

    def detect(self, image_bgr: np.ndarray) -> list[Face]:
        return [fe.face for fe in self.extractor.detect_and_extract(image_bgr)]
