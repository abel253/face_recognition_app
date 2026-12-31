"""Fast BGR face alignment, quality checks, and evaluation-only occlusion tools."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

try:
    import cv2  # type: ignore
except ImportError as exc:
    cv2 = None
    _CV2_IMPORT_ERROR = exc
else:
    _CV2_IMPORT_ERROR = None
import numpy as np

_FACE_SIZE = 112
_ARCFACE_LANDMARKS = np.asarray(
    [
        [38.2946, 51.6963],
        [73.5318, 51.5014],
        [56.0252, 71.7366],
        [41.5493, 92.3655],
        [70.7299, 92.2041],
    ],
    dtype=np.float32,
)


@dataclass(frozen=True)
class PreprocessResult:
    """Aligned BGR crop and image-quality diagnostics."""

    image_bgr: np.ndarray
    sharpness: float
    quality_passed: bool
    landmarks: np.ndarray


def _validate_bgr(image_bgr: np.ndarray, name: str = "image_bgr") -> np.ndarray:
    image = np.asarray(image_bgr)
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError(f"{name} must have shape (height, width, 3) in BGR order.")
    if image.dtype != np.uint8:
        raise ValueError(f"{name} must use uint8 pixel values.")
    if image.shape[0] == 0 or image.shape[1] == 0:
        raise ValueError(f"{name} must not be empty.")
    return image


def _detect_landmarks(image_bgr: np.ndarray, face_analyzer: Any) -> np.ndarray:
    faces = face_analyzer.get(image_bgr)
    if not faces:
        raise ValueError("No face was detected in image_bgr.")
    face = max(
        faces,
        key=lambda item: (
            float(getattr(item, "det_score", 0.0)),
            float(
                max(0.0, item.bbox[2] - item.bbox[0])
                * max(0.0, item.bbox[3] - item.bbox[1])
            ) if getattr(item, "bbox", None) is not None else 0.0,
        ),
    )
    landmarks = getattr(face, "kps", None)
    if landmarks is None:
        raise ValueError("The detected face does not contain 5-point landmarks.")
    points = np.asarray(landmarks, dtype=np.float32)
    if points.shape != (5, 2) or not np.isfinite(points).all():
        raise ValueError("Detected landmarks must be five finite (x, y) points.")
    return points


def _align_face(image_bgr: np.ndarray, landmarks: np.ndarray) -> np.ndarray:
    target = _ARCFACE_LANDMARKS.copy()
    matrix, _ = cv2.estimateAffinePartial2D(
        np.asarray(landmarks, dtype=np.float32),
        target,
        method=cv2.LMEDS,
    )
    if matrix is None or not np.isfinite(matrix).all():
        raise ValueError("Could not estimate a stable face-alignment transform.")
    return cv2.warpAffine(
        image_bgr,
        matrix,
        (_FACE_SIZE, _FACE_SIZE),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0),
    )


def _apply_clahe(image_bgr: np.ndarray, clip_limit: float, tile_grid_size: tuple[int, int]) -> np.ndarray:
    lab = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2LAB)
    lightness, a_channel, b_channel = cv2.split(lab)
    equalized = cv2.createCLAHE(
        clipLimit=clip_limit,
        tileGridSize=tile_grid_size,
    ).apply(lightness)
    return cv2.cvtColor(
        cv2.merge((equalized, a_channel, b_channel)),
        cv2.COLOR_LAB2BGR,
    )


def preprocess_face(
    image_bgr: np.ndarray,
    landmarks: np.ndarray | None = None,
    face_analyzer: Any | None = None,
    *,
    min_sharpness: float = 30.0,
    clahe_clip_limit: float = 2.0,
    clahe_tile_grid_size: tuple[int, int] = (8, 8),
) -> PreprocessResult:
    """Align a face to 112x112, apply LAB-CLAHE, and report Laplacian sharpness.

    ``image_bgr`` must be a uint8 BGR image. A 112x112 image is treated as an
    already-aligned crop. Otherwise, pass five (x, y) landmarks or an
    initialized InsightFace ``FaceAnalysis`` instance as ``face_analyzer``.
    """
    image = _validate_bgr(image_bgr)
    if min_sharpness < 0:
        raise ValueError("min_sharpness must be non-negative.")
    if clahe_clip_limit <= 0:
        raise ValueError("clahe_clip_limit must be positive.")
    if (
        len(clahe_tile_grid_size) != 2
        or any(not isinstance(value, int) or value <= 0 for value in clahe_tile_grid_size)
    ):
        raise ValueError("clahe_tile_grid_size must contain two positive integers.")

    if image.shape[:2] == (_FACE_SIZE, _FACE_SIZE):
        points = _ARCFACE_LANDMARKS.copy()
        aligned = image.copy()
    else:
        if landmarks is None:
            if face_analyzer is None:
                raise ValueError(
                    "Provide five landmarks, a face_analyzer, or a pre-aligned 112x112 crop."
                )
            points = _detect_landmarks(image, face_analyzer)
        else:
            points = np.asarray(landmarks, dtype=np.float32)
            if points.shape != (5, 2) or not np.isfinite(points).all():
                raise ValueError("landmarks must be five finite (x, y) points.")
        aligned = _align_face(image, points)

    gray = cv2.cvtColor(aligned, cv2.COLOR_BGR2GRAY)
    sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    normalized = _apply_clahe(aligned, clahe_clip_limit, clahe_tile_grid_size)
    return PreprocessResult(
        image_bgr=normalized,
        sharpness=sharpness,
        quality_passed=sharpness >= min_sharpness,
        landmarks=points.copy(),
    )


def apply_patch_occlusion(
    img: np.ndarray,
    grid_range: tuple[int, int] = (4, 12),
    drop_prob: float = 0.35,
    mode: Literal["mosaic_or_mean", "mosaic", "mean", "dark"] = "mosaic_or_mean",
    *,
    landmarks: np.ndarray | None = None,
    preserve_eyes: bool = False,
    preserve_landmarks: bool = False,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Apply fast block occlusion for robustness tests, never for clean templates.

    Optional landmark preservation leaves small visible regions around the eye
    points or all five points. ``landmarks`` must use coordinates in ``img``.
    Pass ``rng`` to make augmentation repeatable in tests.
    """
    image = _validate_bgr(img, "img")
    if (
        len(grid_range) != 2
        or any(not isinstance(value, (int, np.integer)) for value in grid_range)
        or grid_range[0] < 1
        or grid_range[1] < grid_range[0]
    ):
        raise ValueError("grid_range must be an inclusive (min_blocks, max_blocks) pair.")
    if not 0.0 <= drop_prob <= 1.0:
        raise ValueError("drop_prob must be between 0 and 1.")
    if mode not in {"mosaic_or_mean", "mosaic", "mean", "dark"}:
        raise ValueError("mode must be mosaic_or_mean, mosaic, mean, or dark.")

    points = None
    if landmarks is not None:
        points = np.asarray(landmarks, dtype=np.float32)
        if points.shape != (5, 2) or not np.isfinite(points).all():
            raise ValueError("landmarks must be five finite (x, y) points.")
    if (preserve_eyes or preserve_landmarks) and points is None:
        raise ValueError("Pass landmarks when preserving eyes or landmarks.")

    random = rng if rng is not None else np.random.default_rng()
    height, width = image.shape[:2]
    min_blocks, max_blocks = int(grid_range[0]), int(grid_range[1])
    rows = int(random.integers(min_blocks, max_blocks + 1))
    cols = int(random.integers(min_blocks, max_blocks + 1))
    selected_cells = random.random(rows * cols) < drop_prob

    row_ids = np.minimum(np.arange(height, dtype=np.int32) * rows // height, rows - 1)
    col_ids = np.minimum(np.arange(width, dtype=np.int32) * cols // width, cols - 1)
    cell_ids = row_ids[:, None] * cols + col_ids[None, :]
    occlusion_mask = selected_cells[cell_ids]
    if points is not None and (preserve_eyes or preserve_landmarks):
        protected_points = points[:2] if preserve_eyes and not preserve_landmarks else points
        yy, xx = np.ogrid[:height, :width]
        radius = max(3.0, min(height, width) * (0.075 if preserve_eyes else 0.045))
        protected = (
            (xx[..., None] - protected_points[:, 0]) ** 2
            + (yy[..., None] - protected_points[:, 1]) ** 2
            <= radius**2
        ).any(axis=2)
        occlusion_mask &= ~protected

    if mode == "dark":
        cell_colors = random.integers(0, 36, size=(rows * cols, 3), dtype=np.uint8)
        replacement = cell_colors[cell_ids]
    else:
        mean_cells = cv2.resize(image, (cols, rows), interpolation=cv2.INTER_AREA)
        mean_image = cv2.resize(mean_cells, (width, height), interpolation=cv2.INTER_NEAREST)
        if mode == "mean":
            replacement = mean_image
        else:
            mosaic_cells = cv2.resize(
                image,
                (max(1, cols * 2), max(1, rows * 2)),
                interpolation=cv2.INTER_AREA,
            )
            mosaic_image = cv2.resize(
                mosaic_cells,
                (width, height),
                interpolation=cv2.INTER_NEAREST,
            )
            if mode == "mosaic":
                replacement = mosaic_image
            else:
                use_mosaic = random.random(rows * cols)[cell_ids]
                replacement = np.where(use_mosaic[..., None], mosaic_image, mean_image)

    return np.where(occlusion_mask[..., None], replacement, image)


def make_comparison_grid(
    aligned_imgs: list[np.ndarray],
    aug_imgs: list[np.ndarray],
    save_path: str | Path,
) -> Path:
    """Save aligned and augmented BGR samples as a labeled side-by-side PNG."""
    if len(aligned_imgs) != len(aug_imgs) or not aligned_imgs:
        raise ValueError("aligned_imgs and aug_imgs must have the same non-zero length.")
    aligned = [_validate_bgr(image, "aligned image") for image in aligned_imgs]
    augmented = [_validate_bgr(image, "augmented image") for image in aug_imgs]
    target = Path(save_path)
    if target.suffix.lower() != ".png":
        raise ValueError("save_path must use a .png extension.")
    target.parent.mkdir(parents=True, exist_ok=True)

    tile_h, tile_w = aligned[0].shape[:2]
    aligned = [
        image if image.shape[:2] == (tile_h, tile_w)
        else cv2.resize(image, (tile_w, tile_h), interpolation=cv2.INTER_AREA)
        for image in aligned
    ]
    augmented = [
        image if image.shape[:2] == (tile_h, tile_w)
        else cv2.resize(image, (tile_w, tile_h), interpolation=cv2.INTER_AREA)
        for image in augmented
    ]

    padding, header_h, label_h, gap = 20, 42, 26, 12
    row_h = tile_h + label_h
    canvas_w = padding * 2 + tile_w * 2 + gap
    canvas_h = padding * 2 + header_h + len(aligned) * row_h + max(0, len(aligned) - 1) * gap
    canvas = np.full((canvas_h, canvas_w, 3), (18, 28, 44), dtype=np.uint8)
    cv2.putText(
        canvas, "Aligned", (padding, padding + 25), cv2.FONT_HERSHEY_SIMPLEX,
        0.65, (225, 238, 251), 1, cv2.LINE_AA,
    )
    cv2.putText(
        canvas, "Occlusion augmentation", (padding + tile_w + gap, padding + 25),
        cv2.FONT_HERSHEY_SIMPLEX, 0.65, (111, 211, 245), 1, cv2.LINE_AA,
    )
    top = padding + header_h
    for index, (clean, perturbed) in enumerate(zip(aligned, augmented), start=1):
        y = top + (index - 1) * (row_h + gap)
        canvas[y : y + tile_h, padding : padding + tile_w] = clean
        x_aug = padding + tile_w + gap
        canvas[y : y + tile_h, x_aug : x_aug + tile_w] = perturbed
        cv2.putText(
            canvas, f"Sample {index:02d}", (padding, y + tile_h + 18),
            cv2.FONT_HERSHEY_SIMPLEX, 0.45, (143, 163, 187), 1, cv2.LINE_AA,
        )
        cv2.putText(
            canvas, f"Sample {index:02d}", (x_aug, y + tile_h + 18),
            cv2.FONT_HERSHEY_SIMPLEX, 0.45, (143, 163, 187), 1, cv2.LINE_AA,
        )

    success, encoded = cv2.imencode(".png", canvas)
    if not success:
        raise OSError(f"Could not encode comparison grid as PNG: {target}")
    target.write_bytes(encoded.tobytes())
    return target


__all__ = [
    "PreprocessResult",
    "apply_patch_occlusion",
    "make_comparison_grid",
    "preprocess_face",
]
