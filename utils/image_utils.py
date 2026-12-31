"""Image loading (JPG/PNG/HEIC), EXIF handling, hashing, quality checks, and annotation utilities."""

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

# Register HEIC/HEIF support cleanly if pillow-heif is available
try:
    import pillow_heif

    pillow_heif.register_heif_opener()
    HEIF_SUPPORTED = True
except ImportError:
    HEIF_SUPPORTED = False

import config


def load_image_rgb(source: Path | str | bytes | BytesIO) -> np.ndarray:
    """Load an image safely (supports Windows Unicode paths, HEIC, EXIF transpose).

    Returns an uint8 RGB numpy array (H, W, 3).
    """
    if isinstance(source, (bytes, bytearray)):
        stream = BytesIO(source)
        with Image.open(stream) as img:
            img = ImageOps.exif_transpose(img)
            img = img.convert("RGB")
            return np.asarray(img, dtype=np.uint8)
    elif isinstance(source, BytesIO):
        source.seek(0)
        with Image.open(source) as img:
            img = ImageOps.exif_transpose(img)
            img = img.convert("RGB")
            return np.asarray(img, dtype=np.uint8)
    else:
        path = Path(source)
        with Image.open(path) as img:
            img = ImageOps.exif_transpose(img)
            img = img.convert("RGB")
            return np.asarray(img, dtype=np.uint8)


def load_image_bgr(source: Path | str | bytes | BytesIO) -> np.ndarray:
    """Load an image as uint8 BGR numpy array (OpenCV / InsightFace convention)."""
    rgb = load_image_rgb(source)
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def resize_max_side(image: np.ndarray, max_side: int = config.MAX_IMAGE_SIDE) -> tuple[np.ndarray, float]:
    """Resize image preserving aspect ratio if max(H, W) > max_side.

    Returns (resized_image, scale_factor) where resized = original * scale_factor.
    """
    h, w = image.shape[:2]
    longest = max(h, w)
    if longest <= max_side or max_side <= 0:
        return image, 1.0
    scale = max_side / float(longest)
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)
    return resized, scale


def compute_sha256(path: Path) -> str:
    """Compute SHA-256 hex digest of a file without modifying it."""
    hasher = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def compute_dhash(image: np.ndarray, hash_size: int = config.DHASH_SIZE) -> np.ndarray:
    """Compute a perceptual difference hash (boolean vector of length hash_size^2)."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    resized = cv2.resize(gray, (hash_size + 1, hash_size), interpolation=cv2.INTER_AREA)
    diff = resized[:, 1:] > resized[:, :-1]
    return diff.flatten()


def dhash_to_hex(dhash_bits: np.ndarray) -> str:
    """Pack a boolean dHash vector into a hexadecimal string."""
    packed = np.packbits(dhash_bits.astype(np.uint8))
    return packed.tobytes().hex()


def hex_to_dhash(hex_str: str) -> np.ndarray:
    """Unpack a hexadecimal string back into a boolean dHash vector."""
    raw = np.frombuffer(bytes.fromhex(hex_str), dtype=np.uint8)
    return np.unpackbits(raw).astype(bool)


def hamming_distance_matrix(hashes: np.ndarray) -> np.ndarray:
    """Compute pairwise Hamming distances between boolean hash rows (N, B)."""
    arr = hashes.astype(np.uint8)
    # Using XOR via float dot product: d(a,b) = sum(a) + sum(b) - 2*(a.b)
    row_sums = arr.sum(axis=1, keepdims=True)
    dots = arr.astype(np.float32) @ arr.astype(np.float32).T
    dists = row_sums + row_sums.T - 2.0 * dots
    return np.rint(dists).astype(np.int32)


def compute_blur_score(image: np.ndarray, bbox: Optional[tuple[int, int, int, int]] = None) -> float:
    """Estimate sharpness via Laplacian variance (higher = sharper)."""
    crop = image
    if bbox is not None:
        h, w = image.shape[:2]
        x1, y1, x2, y2 = [int(round(v)) for v in bbox]
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w, x2), min(h, y2)
        if x2 > x1 and y2 > y1:
            crop = image[y1:y2, x1:x2]
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
    if gray.size == 0:
        return 0.0
    # Normalize crop size slightly so blur scores stay comparable
    if max(gray.shape[:2]) > 256:
        gray, _ = resize_max_side(gray, 256)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def crop_face(image_rgb: np.ndarray, bbox: tuple[int, int, int, int], margin: float = 0.18) -> np.ndarray:
    """Crop a face region with padding from an RGB image."""
    h, w = image_rgb.shape[:2]
    x1, y1, x2, y2 = bbox
    bw, bh = x2 - x1, y2 - y1
    mx, my = bw * margin, bh * margin
    cx1 = max(0, int(round(x1 - mx)))
    cy1 = max(0, int(round(y1 - my)))
    cx2 = min(w, int(round(x2 + mx)))
    cy2 = min(h, int(round(y2 + my)))
    if cx2 <= cx1 or cy2 <= cy1:
        return image_rgb
    return image_rgb[cy1:cy2, cx1:cx2]


def draw_recognition_results(
    image_rgb: np.ndarray,
    results: list[dict],
    draw_landmarks: bool = False,
) -> np.ndarray:
    """Draw styled bounding boxes, corner accents, and label badges on an RGB image."""
    canvas = image_rgb.copy()
    h, w = canvas.shape[:2]
    base_scale = max(0.45, min(1.3, min(w, h) / 700.0))
    thickness = max(2, int(round(base_scale * 3.0)))
    font = cv2.FONT_HERSHEY_SIMPLEX

    for idx, res in enumerate(results, start=1):
        x1, y1, x2, y2 = [int(round(v)) for v in res["bbox"]]
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w - 1, x2), min(h - 1, y2)

        is_known = not res.get("is_unknown", True)
        # RGB colors
        color = (34, 197, 94) if is_known else (239, 68, 68)  # emerald vs coral red
        bg_color = (16, 120, 56) if is_known else (165, 36, 36)

        # Main rectangle (subtle thin border)
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, max(1, thickness - 1), cv2.LINE_AA)

        # Stylized corner brackets
        corner_len = max(12, int(min(x2 - x1, y2 - y1) * 0.22))
        ct = thickness + 1
        cv2.line(canvas, (x1, y1), (x1 + corner_len, y1), color, ct, cv2.LINE_AA)
        cv2.line(canvas, (x1, y1), (x1, y1 + corner_len), color, ct, cv2.LINE_AA)
        cv2.line(canvas, (x2, y1), (x2 - corner_len, y1), color, ct, cv2.LINE_AA)
        cv2.line(canvas, (x2, y1), (x2, y1 + corner_len), color, ct, cv2.LINE_AA)
        cv2.line(canvas, (x1, y2), (x1 + corner_len, y2), color, ct, cv2.LINE_AA)
        cv2.line(canvas, (x1, y2), (x1, y2 - corner_len), color, ct, cv2.LINE_AA)
        cv2.line(canvas, (x2, y2), (x2 - corner_len, y2), color, ct, cv2.LINE_AA)
        cv2.line(canvas, (x2, y2), (x2, y2 - corner_len), color, ct, cv2.LINE_AA)

        # Optional 5 facial landmarks
        kps = res.get("kps")
        if draw_landmarks and kps is not None:
            for px, py in np.asarray(kps).reshape(-1, 2):
                cv2.circle(canvas, (int(round(px)), int(round(py))), max(2, thickness), (56, 189, 248), -1, cv2.LINE_AA)

        # Label pill
        name = str(res.get("label", "UNKNOWN")).upper()
        sim = float(res.get("similarity", 0.0))
        prob = float(res.get("probability", 0.0))
        if is_known:
            label_text = f"#{idx} {name}  |  Sim {sim:.2f}  Conf {prob * 100:.0f}%"
        else:
            label_text = f"#{idx} UNKNOWN  |  Sim {sim:.2f}"

        font_scale = base_scale * 0.92
        text_thick = max(1, int(round(base_scale * 2.0)))
        (tw, th), baseline = cv2.getTextSize(label_text, font, font_scale, text_thick)
        pad_x, pad_y = 8, 6
        box_w = tw + pad_x * 2
        box_h = th + baseline + pad_y * 2

        lx1 = max(0, min(x1, w - box_w))
        ly2 = y1 - 4
        ly1 = ly2 - box_h
        if ly1 < 0:
            ly1 = min(h - box_h, y2 + 4)
            ly2 = ly1 + box_h

        cv2.rectangle(canvas, (lx1, ly1), (lx1 + box_w, ly2), bg_color, -1)
        cv2.rectangle(canvas, (lx1, ly1), (lx1 + box_w, ly2), color, 1)
        cv2.putText(
            canvas,
            label_text,
            (lx1 + pad_x, ly2 - baseline - pad_y),
            font,
            font_scale,
            (255, 255, 255),
            text_thick,
            cv2.LINE_AA,
        )

    return canvas
