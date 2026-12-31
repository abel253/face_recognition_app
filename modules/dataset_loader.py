"""Read-only dataset discovery, scanning, and optional video frame extraction."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

try:
    import cv2  # type: ignore
except ImportError as exc:
    cv2 = None
    _CV2_IMPORT_ERROR = exc
else:
    _CV2_IMPORT_ERROR = None
import numpy as np
import pandas as pd

import config
from utils.image_utils import compute_blur_score, compute_dhash, compute_sha256


@dataclass
class DatasetSummary:
    """High-level summary of the discovered dataset folders."""

    root: Path
    class_names: list[str]
    total_files: int
    total_images: int
    total_videos: int
    total_unsupported: int
    total_size_bytes: int
    per_class: pd.DataFrame
    scan_df: pd.DataFrame


def discover_person_folders(dataset_root: Path = config.DATASET_ROOT) -> list[Path]:
    """Identify the registered person subfolders without modifying anything."""
    root = Path(dataset_root)
    if not root.exists() or not root.is_dir():
        return []
    folders = [
        d
        for d in sorted(root.iterdir(), key=lambda p: p.name.lower())
        if d.is_dir()
        and not d.name.startswith(".")
        and d.name.lower() not in config.EXCLUDED_DIRS
    ]
    return folders


def scan_dataset(
    dataset_root: Path = config.DATASET_ROOT,
    compute_hashes: bool = False,
    progress_cb: Optional[Callable[[int, int, str], None]] = None,
) -> DatasetSummary:
    """Recursively scan all person folders (read-only) and build a detailed inventory."""
    folders = discover_person_folders(dataset_root)
    class_names = [f.name for f in folders]

    all_entries: list[tuple[str, Path]] = []
    for folder in folders:
        for file_path in sorted(folder.rglob("*")):
            if file_path.is_file():
                all_entries.append((folder.name, file_path))

    total_entries = len(all_entries)
    rows: list[dict] = []

    for idx, (label, path) in enumerate(all_entries, start=1):
        ext = path.suffix.lower()
        try:
            stat = path.stat()
            size_bytes = int(stat.st_size)
        except OSError:
            size_bytes = 0

        if ext in config.SUPPORTED_IMAGE_EXTENSIONS:
            media_type = "image"
        elif ext in config.SUPPORTED_VIDEO_EXTENSIONS:
            media_type = "video"
        else:
            media_type = "unsupported"

        sha256 = ""
        if compute_hashes and media_type == "image" and size_bytes > 0:
            try:
                sha256 = compute_sha256(path)
            except OSError:
                sha256 = ""

        rows.append(
            {
                "label": label,
                "filename": path.name,
                "path": str(path),
                "extension": ext if ext else "(none)",
                "media_type": media_type,
                "size_bytes": size_bytes,
                "size_mb": round(size_bytes / (1024 * 1024), 3),
                "sha256": sha256,
            }
        )

        if progress_cb and (idx % 25 == 0 or idx == total_entries):
            progress_cb(idx, total_entries, f"Scanning {label}/{path.name}")

    scan_df = pd.DataFrame(rows)
    if scan_df.empty:
        per_class = pd.DataFrame(
            columns=["label", "total_files", "images", "videos", "unsupported", "size_mb", "extensions"]
        )
        return DatasetSummary(
            root=Path(dataset_root),
            class_names=class_names,
            total_files=0,
            total_images=0,
            total_videos=0,
            total_unsupported=0,
            total_size_bytes=0,
            per_class=per_class,
            scan_df=scan_df,
        )

    per_class_rows = []
    for cls in class_names:
        sub = scan_df[scan_df["label"] == cls]
        ext_counts = sub["extension"].value_counts().to_dict()
        ext_str = ", ".join(f"{k}: {v}" for k, v in ext_counts.items())
        per_class_rows.append(
            {
                "label": cls,
                "total_files": int(len(sub)),
                "images": int((sub["media_type"] == "image").sum()),
                "videos": int((sub["media_type"] == "video").sum()),
                "unsupported": int((sub["media_type"] == "unsupported").sum()),
                "size_mb": round(float(sub["size_bytes"].sum()) / (1024 * 1024), 2),
                "extensions": ext_str,
            }
        )
    per_class = pd.DataFrame(per_class_rows)

    return DatasetSummary(
        root=Path(dataset_root),
        class_names=class_names,
        total_files=int(len(scan_df)),
        total_images=int((scan_df["media_type"] == "image").sum()),
        total_videos=int((scan_df["media_type"] == "video").sum()),
        total_unsupported=int((scan_df["media_type"] == "unsupported").sum()),
        total_size_bytes=int(scan_df["size_bytes"].sum()),
        per_class=per_class,
        scan_df=scan_df,
    )


def extract_quality_video_frames(
    video_path: Path,
    interval_sec: float = config.DEFAULT_VIDEO_FRAME_INTERVAL_SEC,
    max_frames: int = config.MAX_FRAMES_PER_VIDEO,
    min_blur: float = config.MIN_BLUR_LAPLACIAN,
    dup_hamming: int = config.NEAR_DUP_HAMMING_THRESHOLD,
) -> list[tuple[str, np.ndarray]]:
    """Extract sharp, non-duplicate BGR frames from a video in memory (read-only).

    Returns list of (virtual_frame_id, bgr_frame).
    """
    extracted: list[tuple[str, np.ndarray]] = []
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return extracted

    try:
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        step = max(1, int(round(fps * interval_sec)))
        seen_hashes: list[np.ndarray] = []
        frame_idx = 0

        while len(extracted) < max_frames:
            ret, frame = cap.read()
            if not ret or frame is None:
                break
            if frame_idx % step == 0:
                blur = compute_blur_score(frame)
                if blur >= min_blur:
                    dhash = compute_dhash(frame)
                    is_dup = any(int(np.count_nonzero(dhash != prev)) <= dup_hamming for prev in seen_hashes)
                    if not is_dup:
                        seen_hashes.append(dhash)
                        tag = f"{video_path.name}#frame{frame_idx}"
                        extracted.append((tag, frame))
            frame_idx += 1
    finally:
        cap.release()

    return extracted


def save_scan_report(summary: DatasetSummary, path: Path = config.DATASET_SCAN_CSV) -> None:
    """Persist the latest dataset scan inventory CSV to reports/."""
    path.parent.mkdir(parents=True, exist_ok=True)
    summary.scan_df.to_csv(path, index=False, encoding="utf-8")
