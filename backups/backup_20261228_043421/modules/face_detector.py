"""Face detection quality filtering and multi-face selection policies."""

from __future__ import annotations

from typing import Optional

import numpy as np

import config
from modules.feature_extractor import ExtractedFace, FeatureExtractor


def face_area(face: ExtractedFace) -> float:
    """Compute bounding-box area in pixels^2."""
    x1, y1, x2, y2 = face.bbox
    return max(0.0, x2 - x1) * max(0.0, y2 - y1)


class FaceDetector:
    """Applies SCRFD face detection with configurable size and confidence thresholds."""

    def __init__(
        self,
        extractor: Optional[FeatureExtractor] = None,
        min_face_size: int = config.MIN_FACE_SIZE_PX,
        min_det_score: float = config.MIN_DET_SCORE,
    ) -> None:
        self.extractor = extractor if extractor is not None else FeatureExtractor()
        self.min_face_size = int(min_face_size)
        self.min_det_score = float(min_det_score)

    def detect(self, image_bgr: np.ndarray, extract_embedding: bool = True) -> list[ExtractedFace]:
        """Detect faces and filter out tiny or low-confidence detections."""
        h, w = image_bgr.shape[:2]
        raw_faces = self.extractor.detect_and_extract(image_bgr, extract_embedding=extract_embedding)
        valid: list[ExtractedFace] = []
        for f in raw_faces:
            x1, y1, x2, y2 = f.bbox
            cx1, cy1 = max(0.0, x1), max(0.0, y1)
            cx2, cy2 = min(float(w), x2), min(float(h), y2)
            bw, bh = cx2 - cx1, cy2 - cy1
            if bw < self.min_face_size or bh < self.min_face_size:
                continue
            if f.det_score < self.min_det_score:
                continue
            f.bbox = (cx1, cy1, cx2, cy2)
            valid.append(f)
        return valid


def select_training_face(
    faces: list[ExtractedFace],
    strategy: str = config.MULTI_FACE_STRATEGY,
    dominant_area_ratio: float = config.DOMINANT_FACE_AREA_RATIO,
) -> tuple[Optional[ExtractedFace], str]:
    """Select the single target face from an image during dataset training.

    Returns (selected_face_or_None, status_label).
    """
    if len(faces) == 0:
        return None, "no_face"

    if len(faces) == 1:
        return faces[0], "ok_single_face"

    # Multiple faces detected
    if strategy == "skip":
        return None, "multi_face_skipped"

    # "largest_dominant": only keep if the largest face is unmistakably the main subject
    sorted_faces = sorted(faces, key=face_area, reverse=True)
    largest = sorted_faces[0]
    second = sorted_faces[1]
    area1 = face_area(largest)
    area2 = max(face_area(second), 1.0)

    if area1 >= dominant_area_ratio * area2:
        return largest, "ok_multi_face_dominant"

    return None, "multi_face_ambiguous"
