"""Image decoding (JPG/PNG/HEIC + EXIF), hashing, quality metrics, and annotation rendering."""

from __future__ import annotations

import hashlib
from io import BytesIO
from pathlib import Path
from typing import Optional

try:
    import cv2  # type: ignore
except ImportError as exc:
    cv2 = None
    _CV2_IMPORT_ERROR = exc
else:
    _CV2_IMPORT_ERROR = None
import numpy as np
from PIL import Image, ImageOps

try:
    import pillow_heif

    pillow_heif.register_heif_opener()
    HEIF_SUPPORTED = True
except ImportError:
    HEIF_SUPPORTED = False

import config
from domain.entities import RecognitionResult, RecognitionStatus
from infrastructure.roster import load_student_roster, resolve_student_identity


def load_image_rgb(source: Path | str | bytes | BytesIO) -> np.ndarray:
    """Load an image safely with EXIF auto-orientation and HEIC support (uint8 RGB)."""
    if isinstance(source, (bytes, bytearray)):
        with Image.open(BytesIO(source)) as img:
            return np.asarray(ImageOps.exif_transpose(img).convert("RGB"), dtype=np.uint8)
    if isinstance(source, BytesIO):
        source.seek(0)
        with Image.open(source) as img:
            return np.asarray(ImageOps.exif_transpose(img).convert("RGB"), dtype=np.uint8)
    with Image.open(Path(source)) as img:
        return np.asarray(ImageOps.exif_transpose(img).convert("RGB"), dtype=np.uint8)


def load_image_bgr(source: Path | str | bytes | BytesIO) -> np.ndarray:
    """Load an image as uint8 BGR array."""
    return cv2.cvtColor(load_image_rgb(source), cv2.COLOR_RGB2BGR)


def resize_max_side(image: np.ndarray, max_side: int = config.MAX_IMAGE_SIDE) -> tuple[np.ndarray, float]:
    """Preserve aspect ratio while bounding max(H, W) <= max_side."""
    h, w = image.shape[:2]
    longest = max(h, w)
    if longest <= max_side or max_side <= 0:
        return image, 1.0
    scale = max_side / float(longest)
    resized = cv2.resize(image, (max(1, int(round(w * scale))), max(1, int(round(h * scale)))), interpolation=cv2.INTER_AREA)
    return resized, scale


def compute_sha256(path: Path | str) -> str:
    hasher = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def compute_dhash(image: np.ndarray, hash_size: int = config.DHASH_SIZE) -> np.ndarray:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    resized = cv2.resize(gray, (hash_size + 1, hash_size), interpolation=cv2.INTER_AREA)
    return (resized[:, 1:] > resized[:, :-1]).flatten()


def dhash_to_hex(dhash_bits: np.ndarray) -> str:
    return np.packbits(dhash_bits.astype(np.uint8)).tobytes().hex()


def compute_blur_score(image: np.ndarray, bbox: Optional[tuple[float, float, float, float]] = None) -> float:
    crop = image
    if bbox is not None:
        h, w = image.shape[:2]
        x1, y1, x2, y2 = [int(round(v)) for v in bbox]
        x1, y1, x2, y2 = max(0, x1), max(0, y1), min(w, x2), min(h, y2)
        if x2 > x1 and y2 > y1:
            crop = image[y1:y2, x1:x2]
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
    if gray.size == 0:
        return 0.0
    if max(gray.shape[:2]) > 256:
        gray, _ = resize_max_side(gray, 256)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def crop_face(image_rgb: np.ndarray, bbox: tuple[float, float, float, float], margin: float = 0.20) -> np.ndarray:
    h, w = image_rgb.shape[:2]
    x1, y1, x2, y2 = bbox
    bw, bh = x2 - x1, y2 - y1
    mx, my = bw * margin, bh * margin
    cx1, cy1 = max(0, int(round(x1 - mx))), max(0, int(round(y1 - my)))
    cx2, cy2 = min(w, int(round(x2 + mx))), min(h, int(round(y2 + my)))
    return image_rgb if (cx2 <= cx1 or cy2 <= cy1) else image_rgb[cy1:cy2, cx1:cx2]


def draw_recognition_results(
    image_rgb: np.ndarray,
    results: list[RecognitionResult],
    draw_landmarks: bool = False,
) -> np.ndarray:
    """Draw corner-accented bounding boxes & identity badges on an RGB image.

    Emerald green = GROUP 1 MEMBER, Amber = NEAR MATCH, Coral Red = NOT A GROUP 1 MEMBER.
    """
    canvas = image_rgb.copy()
    h, w = canvas.shape[:2]
    base_scale = max(0.45, min(1.3, min(w, h) / 700.0))
    thickness = max(2, int(round(base_scale * 3.0)))
    font = cv2.FONT_HERSHEY_SIMPLEX
    roster = load_student_roster()

    for idx, res in enumerate(results, start=1):
        if res.face is None:
            continue
        x1, y1, x2, y2 = [int(round(v)) for v in res.face.bbox]
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w - 1, x2), min(h - 1, y2)

        if res.status == RecognitionStatus.RECOGNIZED:
            color = (34, 197, 94)      # vibrant green
            bg_color = (16, 120, 56)
        elif res.status == RecognitionStatus.NEAR_MATCH:
            color = (245, 158, 11)     # amber
            bg_color = (161, 98, 7)
        else:
            color = (239, 68, 68)      # coral red
            bg_color = (153, 27, 27)

        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, max(2, thickness), cv2.LINE_AA)
        clen = max(12, int(min(x2 - x1, y2 - y1) * 0.22))
        ct = thickness + 1
        for px, py, dx, dy in (
            (x1, y1, clen, 0), (x1, y1, 0, clen),
            (x2, y1, -clen, 0), (x2, y1, 0, clen),
            (x1, y2, clen, 0), (x1, y2, 0, -clen),
            (x2, y2, -clen, 0), (x2, y2, 0, -clen),
        ):
            cv2.line(canvas, (px, py), (px + dx, py + dy), color, ct, cv2.LINE_AA)

        if draw_landmarks and res.face.landmarks is not None:
            for lx, ly in np.asarray(res.face.landmarks).reshape(-1, 2):
                cv2.circle(canvas, (int(round(lx)), int(round(ly))), max(2, thickness), (56, 189, 248), -1, cv2.LINE_AA)

        # OpenCV Hershey fonts only support ASCII (no en-dash)
        if res.status == RecognitionStatus.RECOGNIZED:
            sid, fname = resolve_student_identity(res.predicted_identity, roster)
            id_txt = f"{sid} - " if sid else ""
            label_text = f"#{idx} {id_txt}{fname} | GROUP 1 MEMBER | {res.similarity_score * 100:.2f}%"
        elif res.status == RecognitionStatus.NEAR_MATCH:
            sid, fname = resolve_student_identity(res.predicted_identity, roster)
            id_txt = f"{sid} - " if sid else ""
            label_text = f"#{idx} {id_txt}{fname} | NEAR MATCH | {res.similarity_score * 100:.2f}%"
        else:
            label_text = f"#{idx} NOT A GROUP 1 MEMBER | {res.similarity_score * 100:.2f}%"

        fscale = base_scale * 0.90
        tthick = max(1, int(round(base_scale * 2.0)))
        (tw, th), baseline = cv2.getTextSize(label_text, font, fscale, tthick)
        pad_x, pad_y = 8, 6
        bw, bh = tw + pad_x * 2, th + baseline + pad_y * 2
        lx1 = max(0, min(x1, w - bw))
        ly2 = y1 - 4
        ly1 = ly2 - bh
        if ly1 < 0:
            ly1 = min(h - bh, y2 + 4)
            ly2 = ly1 + bh

        cv2.rectangle(canvas, (lx1, ly1), (lx1 + bw, ly2), bg_color, -1)
        cv2.rectangle(canvas, (lx1, ly1), (lx1 + bw, ly2), color, 1)
        cv2.putText(canvas, label_text, (lx1 + pad_x, ly2 - baseline - pad_y), font, fscale, (255, 255, 255), tthick, cv2.LINE_AA)

    return canvas
