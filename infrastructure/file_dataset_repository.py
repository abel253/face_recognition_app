"""Read-only filesystem implementation of DatasetRepository (dynamic N-class discovery)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Optional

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
from domain.entities import DatasetStatistics, Person
from domain.interfaces import DatasetRepository
from infrastructure.image_codec import compute_blur_score, compute_dhash, compute_sha256, load_image_bgr, load_image_rgb
from infrastructure.logging_config import get_logger

logger = get_logger("faceid_ai.dataset_repo")


class FileDatasetRepository(DatasetRepository):
    """Discovers and reads identity folders strictly read-only."""

    def __init__(self, dataset_root: Path = config.DATASET_ROOT) -> None:
        self.dataset_root = Path(dataset_root)

    def discover_identities(self) -> list[Person]:
        if not self.dataset_root.exists() or not self.dataset_root.is_dir():
            return []
        folders = [
            d
            for d in sorted(self.dataset_root.iterdir(), key=lambda p: p.name.lower())
            if d.is_dir() and not d.name.startswith(".") and d.name.lower() not in config.EXCLUDED_DIRS
        ]
        identities: list[Person] = []
        for f in folders:
            imgs = 0
            vids = 0
            size_b = 0
            for fp in f.rglob("*"):
                if not fp.is_file():
                    continue
                ext = fp.suffix.lower()
                try:
                    size_b += int(fp.stat().st_size)
                except OSError:
                    pass
                if ext in config.SUPPORTED_IMAGE_EXTENSIONS:
                    imgs += 1
                elif ext in config.SUPPORTED_VIDEO_EXTENSIONS:
                    vids += 1
            identities.append(
                Person(
                    identity_id=f.name,
                    display_name=f.name,
                    folder_path=str(f),
                    image_count=imgs,
                    video_count=vids,
                    size_bytes=size_b,
                )
            )
        return identities

    def scan(
        self,
        compute_hashes: bool = False,
        progress_cb: Optional[Callable[[int, int, str], None]] = None,
    ) -> DatasetStatistics:
        if not self.dataset_root.exists():
            return DatasetStatistics(
                dataset_root=str(self.dataset_root),
                identities=[],
                total_files=0,
                total_images=0,
                total_videos=0,
                total_unsupported=0,
                total_size_bytes=0,
            )

        folders = [
            d
            for d in sorted(self.dataset_root.iterdir(), key=lambda p: p.name.lower())
            if d.is_dir() and not d.name.startswith(".") and d.name.lower() not in config.EXCLUDED_DIRS
        ]
        all_files: list[tuple[str, Path]] = []
        for folder in folders:
            for fp in sorted(folder.rglob("*")):
                if fp.is_file():
                    all_files.append((folder.name, fp))

        total = len(all_files)
        scan_records: list[dict[str, Any]] = []
        format_counts: dict[str, int] = {}
        ident_map: dict[str, dict[str, Any]] = {
            f.name: {"images": 0, "videos": 0, "unsupported": 0, "size_bytes": 0, "exts": {}, "folder_path": str(f)}
            for f in folders
        }

        for idx, (label, path) in enumerate(all_files, start=1):
            ext = path.suffix.lower() or "(none)"
            try:
                size_bytes = int(path.stat().st_size)
            except OSError:
                size_bytes = 0

            if ext in config.SUPPORTED_IMAGE_EXTENSIONS:
                media_type = "image"
                ident_map[label]["images"] += 1
            elif ext in config.SUPPORTED_VIDEO_EXTENSIONS:
                media_type = "video"
                ident_map[label]["videos"] += 1
            else:
                media_type = "unsupported"
                ident_map[label]["unsupported"] += 1

            ident_map[label]["size_bytes"] += size_bytes
            ident_map[label]["exts"][ext] = ident_map[label]["exts"].get(ext, 0) + 1
            format_counts[ext] = format_counts.get(ext, 0) + 1

            sha = ""
            if compute_hashes and media_type == "image" and size_bytes > 0:
                try:
                    sha = compute_sha256(path)
                except OSError:
                    sha = ""

            scan_records.append(
                {
                    "label": label,
                    "filename": path.name,
                    "path": str(path),
                    "extension": ext,
                    "media_type": media_type,
                    "size_bytes": size_bytes,
                    "size_mb": round(size_bytes / (1024 * 1024), 3),
                    "sha256": sha,
                }
            )
            if progress_cb and (idx % 30 == 0 or idx == total):
                progress_cb(idx, max(1, total), f"Scanning {label}/{path.name}")

        identities: list[Person] = []
        per_identity_records: list[dict[str, Any]] = []
        for f in folders:
            info = ident_map[f.name]
            identities.append(
                Person(
                    identity_id=f.name,
                    display_name=f.name,
                    folder_path=info["folder_path"],
                    image_count=info["images"],
                    video_count=info["videos"],
                    size_bytes=info["size_bytes"],
                )
            )
            per_identity_records.append(
                {
                    "label": f.name,
                    "total_files": info["images"] + info["videos"] + info["unsupported"],
                    "images": info["images"],
                    "videos": info["videos"],
                    "unsupported": info["unsupported"],
                    "size_mb": round(info["size_bytes"] / (1024 * 1024), 2),
                    "extensions": ", ".join(f"{k}: {v}" for k, v in sorted(info["exts"].items())),
                }
            )

        logger.info("Scanned %d files across %d identities in %s", total, len(identities), self.dataset_root)
        return DatasetStatistics(
            dataset_root=str(self.dataset_root),
            identities=identities,
            total_files=total,
            total_images=sum(i.image_count for i in identities),
            total_videos=sum(i.video_count for i in identities),
            total_unsupported=sum(r["unsupported"] for r in per_identity_records),
            total_size_bytes=sum(i.size_bytes for i in identities),
            format_counts=format_counts,
            per_identity_records=per_identity_records,
            scan_records=scan_records,
        )

    def load_image_bgr(self, path: str) -> np.ndarray:
        return load_image_bgr(path)

    def load_image_rgb(self, path: str) -> np.ndarray:
        return load_image_rgb(path)

    def extract_video_frames(self, video_path: str) -> list[tuple[str, np.ndarray]]:
        extracted: list[tuple[str, np.ndarray]] = []
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            return extracted
        try:
            fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
            step = max(1, int(round(fps * config.DEFAULT_VIDEO_FRAME_INTERVAL_SEC)))
            seen: list[np.ndarray] = []
            idx = 0
            while len(extracted) < config.MAX_FRAMES_PER_VIDEO:
                ret, frame = cap.read()
                if not ret or frame is None:
                    break
                if idx % step == 0 and compute_blur_score(frame) >= config.MIN_BLUR_LAPLACIAN:
                    dh = compute_dhash(frame)
                    if not any(int(np.count_nonzero(dh != p)) <= config.NEAR_DUP_HAMMING_THRESHOLD for p in seen):
                        seen.append(dh)
                        extracted.append((f"{Path(video_path).name}#frame{idx}", frame))
                idx += 1
        finally:
            cap.release()
        return extracted

    def save_scan_report(self, stats: DatasetStatistics) -> None:
        config.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(stats.scan_records).to_csv(config.DATASET_SCAN_CSV, index=False, encoding="utf-8")
        pd.DataFrame(stats.per_identity_records).to_csv(config.DATASET_SUMMARY_CSV, index=False, encoding="utf-8")

    def save_processing_log(self, records: list[dict[str, Any]]) -> None:
        config.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(records).to_csv(config.PROCESSING_LOG_CSV, index=False, encoding="utf-8")

    def load_processing_log(self) -> list[dict[str, Any]]:
        if not config.PROCESSING_LOG_CSV.exists():
            return []
        try:
            return pd.read_csv(config.PROCESSING_LOG_CSV).fillna("").to_dict(orient="records")
        except Exception:
            return []

    def load_saved_scan_statistics(self) -> Optional[DatasetStatistics]:
        if not config.DATASET_SCAN_CSV.exists():
            return None
        try:
            df = pd.read_csv(config.DATASET_SCAN_CSV)
        except Exception:
            return None
        if df.empty:
            return None

        identities: list[Person] = []
        per_records: list[dict[str, Any]] = []
        for lbl in sorted(df["label"].astype(str).unique().tolist(), key=lambda s: s.lower()):
            sub = df[df["label"].astype(str) == lbl]
            imgs = int((sub["media_type"] == "image").sum())
            vids = int((sub["media_type"] == "video").sum())
            unsup = int((sub["media_type"] == "unsupported").sum())
            sz = int(sub["size_bytes"].sum())
            exts = sub["extension"].astype(str).value_counts().to_dict()
            identities.append(
                Person(
                    identity_id=lbl,
                    display_name=lbl,
                    folder_path=str(self.dataset_root / lbl),
                    image_count=imgs,
                    video_count=vids,
                    size_bytes=sz,
                )
            )
            per_records.append(
                {
                    "label": lbl,
                    "total_files": int(len(sub)),
                    "images": imgs,
                    "videos": vids,
                    "unsupported": unsup,
                    "size_mb": round(sz / (1024 * 1024), 2),
                    "extensions": ", ".join(f"{k}: {v}" for k, v in sorted(exts.items())),
                }
            )
        fmt_counts = {str(k): int(v) for k, v in df["extension"].astype(str).value_counts().to_dict().items()}
        return DatasetStatistics(
            dataset_root=str(self.dataset_root),
            identities=identities,
            total_files=int(len(df)),
            total_images=int((df["media_type"] == "image").sum()),
            total_videos=int((df["media_type"] == "video").sum()),
            total_unsupported=int((df["media_type"] == "unsupported").sum()),
            total_size_bytes=int(df["size_bytes"].sum()),
            format_counts=fmt_counts,
            per_identity_records=per_records,
            scan_records=df.fillna("").to_dict(orient="records"),
        )
