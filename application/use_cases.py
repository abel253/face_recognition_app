"""All Clean Architecture application use cases (zero Streamlit/OpenCV imports)."""

from __future__ import annotations

import hashlib
import logging
import time
from datetime import datetime
from typing import Any, Callable, Optional

import numpy as np

from domain.entities import (
    DatasetStatistics,
    Face,
    FaceEmbedding,
    ModelMetadata,
    PipelineState,
    RecognitionResult,
    RecognitionStatus,
    TrainingResult,
)
from domain.interfaces import (
    DatasetRepository,
    FeatureExtractor,
    ModelRepository,
    RecognitionClassifier,
)

logger = logging.getLogger("faceid_ai.training")


class _UnionFind:
    """Disjoint-set structure for leakage-free duplicate/burst grouping."""

    def __init__(self, n: int) -> None:
        self.parent = list(range(n))

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[rb] = ra


class TrainingCancelledError(Exception):
    """Raised cleanly when the user cancels an active training run."""


def _l2_normalize_rows(arr: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    return arr / np.clip(norms, 1e-8, None)


def _compute_sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


class ScanDatasetUseCase:
    """Discover all identity folders dynamically and compute read-only statistics."""

    def __init__(self, dataset_repo: DatasetRepository) -> None:
        self.dataset_repo = dataset_repo

    def execute(
        self,
        compute_hashes: bool = False,
        persist: bool = True,
        progress_cb: Optional[Callable[[int, int, str], None]] = None,
    ) -> DatasetStatistics:
        stats = self.dataset_repo.scan(compute_hashes=compute_hashes, progress_cb=progress_cb)
        if persist:
            self.dataset_repo.save_scan_report(stats)
        return stats


class PreprocessDatasetUseCase:
    """Validate images, reject exact duplicates, and prepare clean items for extraction."""

    def __init__(self, dataset_repo: DatasetRepository) -> None:
        self.dataset_repo = dataset_repo

    def execute(
        self,
        stats: DatasetStatistics,
        cancel_check: Optional[Callable[[], bool]] = None,
        progress_cb: Optional[Callable[[int, int, str], None]] = None,
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        image_rows = [r for r in stats.scan_records if r.get("media_type") == "image"]
        total = len(image_rows)
        seen_hashes: dict[str, str] = {}
        accepted: list[dict[str, Any]] = []
        logs: list[dict[str, Any]] = []

        for idx, row in enumerate(image_rows, start=1):
            if cancel_check and cancel_check():
                raise TrainingCancelledError("Training cancelled during preprocessing.")

            rel_name = f"{row['label']}/{row['filename']}"
            if progress_cb and (idx == 1 or idx % 15 == 0 or idx == total):
                progress_cb(idx, max(1, total), f"Validating {rel_name}")

            if int(row.get("size_bytes", 0)) == 0:
                logs.append(self._make_log(row, "invalid_empty", "Zero-byte file"))
                continue

            try:
                sha = row.get("sha256") or _compute_sha256_file(row["path"])
            except OSError as exc:
                logs.append(self._make_log(row, "read_error", str(exc)))
                continue

            if sha in seen_hashes:
                rec = self._make_log(row, "exact_duplicate", f"Duplicate of {seen_hashes[sha]}")
                rec["sha256"] = sha
                logs.append(rec)
                continue

            seen_hashes[sha] = rel_name
            item = dict(row)
            item["sha256"] = sha
            accepted.append(item)

        return accepted, logs

    @staticmethod
    def _make_log(row: dict[str, Any], status: str, note: str) -> dict[str, Any]:
        return {
            "label": row.get("label", ""),
            "filename": row.get("filename", ""),
            "path": row.get("path", ""),
            "source_type": "image",
            "status": status,
            "faces_detected": 0,
            "det_score": 0.0,
            "blur_score": 0.0,
            "centroid_similarity": 0.0,
            "sha256": row.get("sha256", ""),
            "dhash_hex": "",
            "note": note,
        }


class ExtractFaceEmbeddingsUseCase:
    """Detect faces, enforce multi-face policy, align, and extract L2-normalized embeddings."""

    def __init__(
        self,
        dataset_repo: DatasetRepository,
        feature_extractor: FeatureExtractor,
        dhash_fn: Callable[[np.ndarray], np.ndarray],
        dhash_hex_fn: Callable[[np.ndarray], str],
        resize_fn: Callable[[np.ndarray], tuple[np.ndarray, float]],
        blur_fn: Callable[[np.ndarray, tuple[float, float, float, float]], float],
    ) -> None:
        self.dataset_repo = dataset_repo
        self.feature_extractor = feature_extractor
        self.dhash_fn = dhash_fn
        self.dhash_hex_fn = dhash_hex_fn
        self.resize_fn = resize_fn
        self.blur_fn = blur_fn

    def _select_face(
        self,
        faces: list[FaceEmbedding],
        strategy: str,
        dominant_ratio: float,
    ) -> tuple[Optional[FaceEmbedding], str]:
        if not faces:
            return None, "no_face"
        if len(faces) == 1:
            return faces[0], "ok_single_face"
        if strategy == "skip":
            return None, "multi_face_skipped"

        def _area(fe: FaceEmbedding) -> float:
            x1, y1, x2, y2 = fe.face.bbox
            return max(0.0, x2 - x1) * max(0.0, y2 - y1)

        ordered = sorted(faces, key=_area, reverse=True)
        a1 = _area(ordered[0])
        a2 = max(_area(ordered[1]), 1.0)
        if a1 >= dominant_ratio * a2:
            return ordered[0], "ok_multi_face_dominant"
        return None, "multi_face_ambiguous"

    def execute(
        self,
        validated_images: list[dict[str, Any]],
        video_rows: list[dict[str, Any]] | None = None,
        multi_face_strategy: str = "largest_dominant",
        dominant_area_ratio: float = 2.5,
        min_det_score: float = 0.55,
        min_blur_score: float = 0.0,
        include_video_frames: bool = False,
        cancel_check: Optional[Callable[[], bool]] = None,
        progress_cb: Optional[Callable[[int, int, str], None]] = None,
    ) -> tuple[list[FaceEmbedding], list[np.ndarray], list[dict[str, Any]]]:
        extracted_embeddings: list[FaceEmbedding] = []
        dhashes: list[np.ndarray] = []
        logs: list[dict[str, Any]] = []

        total = len(validated_images) + (len(video_rows or []) if include_video_frames else 0)
        processed = 0

        for row in validated_images:
            if cancel_check and cancel_check():
                raise TrainingCancelledError("Training cancelled during embedding extraction.")
            processed += 1
            rel_name = f"{row['label']}/{row['filename']}"
            if progress_cb and (processed == 1 or processed % 5 == 0 or processed == total):
                progress_cb(processed, max(1, total), f"Extracting {rel_name}")

            rec = {
                "label": row["label"],
                "filename": row["filename"],
                "path": row["path"],
                "source_type": "image",
                "status": "",
                "faces_detected": 0,
                "det_score": 0.0,
                "blur_score": 0.0,
                "centroid_similarity": 0.0,
                "sha256": row.get("sha256", ""),
                "dhash_hex": "",
                "note": "",
            }

            try:
                bgr = self.dataset_repo.load_image_bgr(row["path"])
            except Exception as exc:
                rec["status"] = "decode_error"
                rec["note"] = str(exc)
                logger.warning("Skipping unreadable image %s: %s", row["path"], exc)
                logs.append(rec)
                continue

            bgr_proc, _ = self.resize_fn(bgr)
            dh_bits = self.dhash_fn(bgr_proc)
            dh_hex = self.dhash_hex_fn(dh_bits)
            rec["dhash_hex"] = dh_hex

            try:
                faces = self.feature_extractor.detect_and_extract(bgr_proc, min_det_score=min_det_score)
            except Exception as exc:
                rec["status"] = "detection_error"
                rec["note"] = str(exc)
                logs.append(rec)
                continue

            rec["faces_detected"] = len(faces)
            chosen, status = self._select_face(faces, multi_face_strategy, dominant_area_ratio)
            if chosen is None:
                rec["status"] = status
                rec["note"] = f"Skipped ({status})"
                logs.append(rec)
                continue

            blur = self.blur_fn(bgr_proc, chosen.face.bbox)
            chosen.face.blur_score = float(blur)
            chosen.source_path = row["path"]
            chosen.label = row["label"]
            chosen.dhash_hex = dh_hex

            rec["det_score"] = round(float(chosen.face.det_score), 4)
            rec["blur_score"] = round(float(blur), 2)

            if min_blur_score > 0 and blur < min_blur_score:
                rec["status"] = "too_blurry"
                rec["note"] = f"Blur score {blur:.1f} < {min_blur_score:.1f}"
                logs.append(rec)
                continue

            rec["status"] = status
            logs.append(rec)
            extracted_embeddings.append(chosen)
            dhashes.append(dh_bits)

        # Optional read-only video frame extraction
        if include_video_frames and video_rows:
            for row in video_rows:
                if cancel_check and cancel_check():
                    raise TrainingCancelledError("Training cancelled during video frame extraction.")
                processed += 1
                if progress_cb:
                    progress_cb(processed, max(1, total), f"Video frames {row['label']}/{row['filename']}")
                try:
                    frames = self.dataset_repo.extract_video_frames(row["path"])
                except Exception as exc:
                    logs.append(
                        {
                            "label": row["label"],
                            "filename": row["filename"],
                            "path": row["path"],
                            "source_type": "video",
                            "status": "video_error",
                            "faces_detected": 0,
                            "det_score": 0.0,
                            "blur_score": 0.0,
                            "centroid_similarity": 0.0,
                            "sha256": "",
                            "dhash_hex": "",
                            "note": str(exc),
                        }
                    )
                    continue

                for frame_tag, frame_bgr in frames:
                    bgr_proc, _ = self.resize_fn(frame_bgr)
                    dh_bits = self.dhash_fn(bgr_proc)
                    faces = self.feature_extractor.detect_and_extract(bgr_proc, min_det_score=min_det_score)
                    chosen, status = self._select_face(faces, multi_face_strategy, dominant_area_ratio)
                    if chosen is None:
                        continue
                    blur = self.blur_fn(bgr_proc, chosen.face.bbox)
                    chosen.face.blur_score = float(blur)
                    chosen.source_path = f"{row['path']}::{frame_tag}"
                    chosen.label = row["label"]
                    chosen.dhash_hex = self.dhash_hex_fn(dh_bits)
                    logs.append(
                        {
                            "label": row["label"],
                            "filename": frame_tag,
                            "path": chosen.source_path,
                            "source_type": "video_frame",
                            "status": f"video_{status}",
                            "faces_detected": len(faces),
                            "det_score": round(float(chosen.face.det_score), 4),
                            "blur_score": round(float(blur), 2),
                            "centroid_similarity": 0.0,
                            "sha256": "",
                            "dhash_hex": chosen.dhash_hex,
                            "note": "Extracted quality video frame",
                        }
                    )
                    extracted_embeddings.append(chosen)
                    dhashes.append(dh_bits)

        return extracted_embeddings, dhashes, logs


class DetectUnknownPersonUseCase:
    """Open-set 3-tier verification gate for Group 1 Student Identification.

    Initial requested operating tiers (raw top-k ArcFace cosine similarity):
      - >= member_threshold (default 0.75):  GROUP 1 MEMBER – RECOGNIZED
      - near_match_threshold .. < member:    NEAR MATCH (manual review)
      - < near_match_threshold (0.50):       NOT A GROUP 1 MEMBER

    Never artificially inflates raw similarity scores and never reveals another
    student's ID or name inside rejection reasons for non-members.
    """

    def __init__(self, top_k: int = 5) -> None:
        self.top_k = top_k

    @staticmethod
    def _sigmoid(x: float) -> float:
        x_clipped = max(-30.0, min(30.0, float(x)))
        return float(1.0 / (1.0 + np.exp(-x_clipped)))

    def decide(
        self,
        embedding: np.ndarray,
        class_names: list[str],
        class_ref_embeddings: list[np.ndarray],
        centroids: np.ndarray,
        class_probs: np.ndarray,
        global_similarity_threshold: float = 0.50,
        class_thresholds: Optional[dict[str, float]] = None,
        probability_threshold: float = 0.50,
        face: Optional[Face] = None,
        member_threshold: Optional[float] = None,
        near_match_threshold: Optional[float] = None,
        use_class_thresholds: bool = False,
        sim_calibrator: Optional[tuple[float, float]] = None,
        roster_resolver: Optional[Callable[[str], tuple[str, str]]] = None,
    ) -> RecognitionResult:
        vec = np.asarray(embedding, dtype=np.float32)
        vec = vec / max(float(np.linalg.norm(vec)), 1e-8)

        near_thr = float(global_similarity_threshold if near_match_threshold is None else near_match_threshold)
        mem_thr = float(max(near_thr, 0.75 if member_threshold is None else member_threshold))

        all_scores: dict[str, dict[str, float]] = {}
        nearest_sim = -1.0
        nearest_name = class_names[0] if class_names else "NOT A GROUP 1 MEMBER"

        for idx, name in enumerate(class_names):
            ref = class_ref_embeddings[idx]
            if len(ref) == 0:
                topk_sim, max_sim, cent_sim = 0.0, 0.0, 0.0
            else:
                sims = ref @ vec
                k = min(self.top_k, len(sims))
                topk_sim = float(np.mean(np.sort(sims)[-k:]))
                max_sim = float(np.max(sims))
                cent_sim = float(centroids[idx] @ vec)
            prob_val = float(class_probs[idx]) if idx < len(class_probs) else 0.0
            all_scores[name] = {
                "topk_similarity": round(topk_sim, 4),
                "max_similarity": round(max_sim, 4),
                "centroid_similarity": round(cent_sim, 4),
                "calibrated_probability": round(prob_val, 4),
            }
            if topk_sim > nearest_sim:
                nearest_sim = topk_sim
                nearest_name = name

        # Primary candidate selected by classifier probability, cross-checked against nearest similarity
        clf_idx = int(np.argmax(class_probs)) if len(class_probs) else 0
        cand_name = class_names[clf_idx]
        cand_prob = float(class_probs[clf_idx])
        cand_sim = all_scores[cand_name]["topk_similarity"]
        cand_max = all_scores[cand_name]["max_similarity"]
        cand_cent = all_scores[cand_name]["centroid_similarity"]

        # Optional per-class calibrated threshold (only applied when explicitly enabled)
        active_near_thr = near_thr
        if use_class_thresholds and class_thresholds and cand_name in class_thresholds:
            active_near_thr = float(max(near_thr, min(mem_thr, class_thresholds[cand_name])))

        # Similarity-calibrated open-set confidence (distinct from raw cosine similarity & closed-set clf prob)
        sim_conf: Optional[float] = None
        if sim_calibrator is not None:
            coef, intercept = sim_calibrator
            sim_conf = round(self._sigmoid(coef * cand_sim + intercept), 4)

        agree_with_nearest = cand_name == nearest_name
        pass_prob = cand_prob >= probability_threshold

        # Tier 1: GROUP 1 MEMBER (Strong Match: >= 75% default)
        if agree_with_nearest and pass_prob and cand_sim >= mem_thr:
            sid, fname = roster_resolver(cand_name) if roster_resolver else ("", cand_name)
            return RecognitionResult(
                status=RecognitionStatus.RECOGNIZED,
                predicted_identity=cand_name,
                nearest_registered_identity=nearest_name,
                similarity_score=round(cand_sim, 4),
                max_similarity_score=round(cand_max, 4),
                centroid_similarity_score=round(cand_cent, 4),
                similarity_threshold_used=round(mem_thr, 3),
                calibrated_probability=round(cand_prob, 4),
                probability_threshold_used=round(probability_threshold, 3),
                is_unknown=False,
                decision_reason=(
                    f"High-confidence match to a registered Group 1 student "
                    f"(similarity {cand_sim * 100:.2f}% >= {mem_thr * 100:.0f}%)."
                ),
                face=face,
                all_identity_scores=all_scores,
                student_id=sid,
                full_name=fname,
                member_threshold_used=round(mem_thr, 3),
                near_match_threshold_used=round(active_near_thr, 3),
                similarity_confidence=sim_conf,
            )

        # Tier 2: GROUP 1 MEMBER (NEAR MATCH: 50% - 74.99% default; requires classifier agreement + prob gate)
        if agree_with_nearest and pass_prob and cand_sim >= active_near_thr:
            sid, fname = roster_resolver(cand_name) if roster_resolver else ("", cand_name)
            return RecognitionResult(
                status=RecognitionStatus.NEAR_MATCH,
                predicted_identity=cand_name,
                nearest_registered_identity=nearest_name,
                similarity_score=round(cand_sim, 4),
                max_similarity_score=round(cand_max, 4),
                centroid_similarity_score=round(cand_cent, 4),
                similarity_threshold_used=round(active_near_thr, 3),
                calibrated_probability=round(cand_prob, 4),
                probability_threshold_used=round(probability_threshold, 3),
                is_unknown=False,
                decision_reason=(
                    f"Matches a registered Group 1 member at a borderline similarity score "
                    f"({cand_sim * 100:.2f}%, range {active_near_thr * 100:.0f}%–{(mem_thr - 0.0001) * 100:.2f}%). "
                    f"Verification or better lighting/pose recommended."
                ),
                face=face,
                all_identity_scores=all_scores,
                student_id=sid,
                full_name=fname,
                member_threshold_used=round(mem_thr, 3),
                near_match_threshold_used=round(active_near_thr, 3),
                similarity_confidence=sim_conf,
            )

        # Tier 3: NOT A GROUP 1 MEMBER (never expose another student's ID or name in reason!)
        reasons = []
        if cand_sim < active_near_thr:
            reasons.append(
                f"cosine similarity {cand_sim * 100:.2f}% is below {active_near_thr * 100:.0f}%"
            )
        if not pass_prob:
            reasons.append(
                f"classifier probability {cand_prob * 100:.1f}% is below {probability_threshold * 100:.0f}%"
            )
        if not agree_with_nearest:
            reasons.append("classifier prediction disagreed with nearest ArcFace embedding match")

        return RecognitionResult(
            status=RecognitionStatus.UNKNOWN_PERSON,
            predicted_identity="NOT A GROUP 1 MEMBER",
            nearest_registered_identity=nearest_name,
            similarity_score=round(nearest_sim, 4),
            max_similarity_score=round(all_scores[nearest_name]["max_similarity"], 4),
            centroid_similarity_score=round(all_scores[nearest_name]["centroid_similarity"], 4),
            similarity_threshold_used=round(active_near_thr, 3),
            calibrated_probability=round(cand_prob, 4),
            probability_threshold_used=round(probability_threshold, 3),
            is_unknown=True,
            decision_reason="NOT A GROUP 1 MEMBER: " + "; ".join(reasons) + ".",
            face=face,
            all_identity_scores=all_scores,
            student_id="",
            full_name="",
            member_threshold_used=round(mem_thr, 3),
            near_match_threshold_used=round(active_near_thr, 3),
            similarity_confidence=sim_conf,
        )


class RecognizeUploadedImageUseCase:
    """Detect all faces in an uploaded image and perform open-set recognition on each."""

    def __init__(
        self,
        feature_extractor: FeatureExtractor,
        model_repo: ModelRepository,
        unknown_detector: DetectUnknownPersonUseCase,
        resize_fn: Callable[[np.ndarray], tuple[np.ndarray, float]],
        crop_fn: Callable[[np.ndarray, tuple[float, float, float, float]], np.ndarray],
        bundle: Optional[dict[str, Any]] = None,
        roster_resolver: Optional[Callable[[str], tuple[str, str]]] = None,
    ) -> None:
        self.feature_extractor = feature_extractor
        self.model_repo = model_repo
        self.unknown_detector = unknown_detector
        self.resize_fn = resize_fn
        self.crop_fn = crop_fn
        self._bundle = bundle
        self.roster_resolver = roster_resolver

    def _get_bundle(self) -> dict[str, Any]:
        if self._bundle is None:
            self._bundle = self.model_repo.load_bundle()
        return self._bundle

    @staticmethod
    def _assess_crop_quality(crop_rgb: np.ndarray) -> str:
        if crop_rgb is None or crop_rgb.size == 0:
            return ""
        # BT.601 luminance estimate without OpenCV import
        lum = float(
            np.mean(
                0.299 * crop_rgb[:, :, 0]
                + 0.587 * crop_rgb[:, :, 1]
                + 0.114 * crop_rgb[:, :, 2]
            )
        )
        notes: list[str] = []
        if lum < 65.0:
            notes.append(f"low lighting (brightness {lum:.0f}/255)")
        elif lum > 220.0:
            notes.append(f"overexposed lighting (brightness {lum:.0f}/255)")
        return "; ".join(notes)

    def execute(
        self,
        image_bgr: np.ndarray,
        image_rgb: np.ndarray,
        similarity_threshold: float = 0.50,
        probability_threshold: float = 0.50,
        min_det_score: float = 0.55,
        member_threshold: Optional[float] = None,
        near_match_threshold: Optional[float] = None,
        use_class_thresholds: bool = False,
    ) -> list[RecognitionResult]:
        bundle = self._get_bundle()
        classifier = bundle["classifier"]
        class_names: list[str] = bundle["class_names"]
        class_ref_embs: list[np.ndarray] = bundle["class_ref_embeddings"]
        centroids: np.ndarray = bundle["centroids"]
        meta: Optional[ModelMetadata] = bundle.get("metadata")
        class_thresholds = getattr(meta, "class_thresholds", None) if meta else None
        cal_coef = getattr(meta, "sim_calibrator_coef", None) if meta else None
        cal_int = getattr(meta, "sim_calibrator_intercept", None) if meta else None
        sim_calibrator = (
            (float(cal_coef), float(cal_int))
            if (cal_coef is not None and cal_int is not None)
            else None
        )
        eff_near = float(similarity_threshold if near_match_threshold is None else near_match_threshold)
        eff_mem = float(
            max(
                eff_near,
                float(getattr(meta, "default_member_threshold", 0.75) if meta else 0.75)
                if member_threshold is None
                else member_threshold,
            )
        )

        proc_bgr, scale = self.resize_fn(image_bgr)
        inv_scale = 1.0 / scale if scale > 0 else 1.0

        face_embeddings = self.feature_extractor.detect_and_extract(proc_bgr, min_det_score=min_det_score)
        if not face_embeddings:
            return []

        # Sort left-to-right for predictable numbering
        face_embeddings.sort(key=lambda fe: fe.face.bbox[0])

        results: list[RecognitionResult] = []
        for fe in face_embeddings:
            vec = fe.vector / max(float(np.linalg.norm(fe.vector)), 1e-8)
            probs = classifier.predict_proba(vec.reshape(1, -1))[0]

            ox1, oy1, ox2, oy2 = (v * inv_scale for v in fe.face.bbox)
            lmk_orig = fe.face.landmarks * inv_scale if fe.face.landmarks is not None else None
            crop = self.crop_fn(image_rgb, (ox1, oy1, ox2, oy2))
            qnote = self._assess_crop_quality(crop)
            scaled_face = Face(
                bbox=(float(ox1), float(oy1), float(ox2), float(oy2)),
                det_score=float(fe.face.det_score),
                landmarks=lmk_orig,
                blur_score=float(fe.face.blur_score),
                crop_rgb=crop,
            )

            res = self.unknown_detector.decide(
                embedding=vec,
                class_names=class_names,
                class_ref_embeddings=class_ref_embs,
                centroids=centroids,
                class_probs=probs,
                global_similarity_threshold=eff_near,
                class_thresholds=class_thresholds,
                probability_threshold=probability_threshold,
                face=scaled_face,
                member_threshold=eff_mem,
                near_match_threshold=eff_near,
                use_class_thresholds=use_class_thresholds,
                sim_calibrator=sim_calibrator,
                roster_resolver=self.roster_resolver,
            )
            res.quality_note = qnote
            results.append(res)
        return results


class RecognizeCameraImageUseCase(RecognizeUploadedImageUseCase):
    """Same open-set recognition pipeline tailored for webcam-captured frames."""


class EvaluateModelUseCase:
    """Delegate comprehensive closed-set + open-set evaluation and artifact export."""

    def __init__(self, evaluator_fn: Callable[..., dict[str, Any]]) -> None:
        self.evaluator_fn = evaluator_fn

    def execute(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        class_names: list[str],
        train_embeddings: np.ndarray,
        train_labels: np.ndarray,
        test_embeddings: np.ndarray,
        test_groups: Optional[np.ndarray] = None,
        y_pred_open_set: Optional[np.ndarray] = None,
        similarity_threshold: float = 0.50,
        top_k: int = 5,
        member_threshold: float = 0.75,
        near_match_threshold: float = 0.50,
        val_metrics: Optional[dict[str, Any]] = None,
        three_tier_test_summary: Optional[dict[str, Any]] = None,
    ) -> dict[str, Any]:
        return self.evaluator_fn(
            y_true=y_true,
            y_pred=y_pred,
            class_names=class_names,
            train_embeddings=train_embeddings,
            train_labels=train_labels,
            test_embeddings=test_embeddings,
            test_groups=test_groups,
            y_pred_open_set=y_pred_open_set,
            similarity_threshold=similarity_threshold,
            top_k=top_k,
            member_threshold=member_threshold,
            near_match_threshold=near_match_threshold,
            val_metrics=val_metrics,
            three_tier_test_summary=three_tier_test_summary,
        )


class TrainRecognitionModelUseCase:
    """Orchestrate full 8-stage training pipeline with real progress & cancellation."""

    def __init__(
        self,
        dataset_repo: DatasetRepository,
        model_repo: ModelRepository,
        scan_uc: ScanDatasetUseCase,
        preprocess_uc: PreprocessDatasetUseCase,
        extract_uc: ExtractFaceEmbeddingsUseCase,
        evaluate_uc: EvaluateModelUseCase,
        classifier_factory: Callable[[str], RecognitionClassifier],
        cv_benchmark_fn: Callable[[np.ndarray, np.ndarray, np.ndarray], dict[str, float]],
        split_fn: Callable[[np.ndarray, np.ndarray, float], tuple[np.ndarray, np.ndarray]],
        backend_name: str,
        embedding_model_name: str,
        unknown_detector: Optional[DetectUnknownPersonUseCase] = None,
        three_way_split_fn: Optional[Callable[[np.ndarray, np.ndarray, float, float], tuple[np.ndarray, np.ndarray, np.ndarray]]] = None,
        group_cos_threshold: float = 0.94,
    ) -> None:
        self.dataset_repo = dataset_repo
        self.model_repo = model_repo
        self.scan_uc = scan_uc
        self.preprocess_uc = preprocess_uc
        self.extract_uc = extract_uc
        self.evaluate_uc = evaluate_uc
        self.classifier_factory = classifier_factory
        self.cv_benchmark_fn = cv_benchmark_fn
        self.split_fn = split_fn
        self.three_way_split_fn = three_way_split_fn
        self.group_cos_threshold = float(group_cos_threshold)
        self.backend_name = backend_name
        self.embedding_model_name = embedding_model_name
        self.unknown_detector = unknown_detector or DetectUnknownPersonUseCase()

    @staticmethod
    def _fit_similarity_calibrator(genuine_scores: np.ndarray, impostor_scores: np.ndarray) -> Optional[tuple[float, float]]:
        """Fit a lightweight 1-D logistic calibrator P(member | top-k cosine sim) on VALIDATION scores."""
        if len(genuine_scores) < 5 or len(impostor_scores) < 5:
            return None
        x = np.concatenate([genuine_scores, impostor_scores]).astype(np.float64)
        y = np.concatenate([np.ones(len(genuine_scores)), np.zeros(len(impostor_scores))]).astype(np.float64)
        # Class-balanced L2-regularized Newton/gradient steps (pure NumPy)
        w = 10.0
        b = -5.0
        n_pos = max(1.0, float(y.sum()))
        n_neg = max(1.0, float(len(y) - n_pos))
        sw = np.where(y > 0.5, 0.5 * len(y) / n_pos, 0.5 * len(y) / n_neg)
        reg = 1e-2
        for _ in range(120):
            z = np.clip(w * x + b, -30.0, 30.0)
            p = 1.0 / (1.0 + np.exp(-z))
            err = (p - y) * sw
            gw = float(np.mean(err * x)) + reg * w
            gb = float(np.mean(err))
            pq = np.clip(p * (1.0 - p) * sw, 1e-6, None)
            hww = float(np.mean(pq * x * x)) + reg
            hwb = float(np.mean(pq * x))
            hbb = float(np.mean(pq)) + 1e-6
            det = hww * hbb - hwb * hwb
            if abs(det) < 1e-12:
                break
            dw = (hbb * gw - hwb * gb) / det
            db = (-hwb * gw + hww * gb) / det
            w -= dw
            b -= db
            if abs(dw) + abs(db) < 1e-6:
                break
        if w <= 0.0:
            return None
        return (round(float(w), 4), round(float(b), 4))

    @staticmethod
    def _compute_topk_gen_imp(
        ref_embeddings: np.ndarray,
        ref_labels: np.ndarray,
        query_embeddings: np.ndarray,
        query_labels: np.ndarray,
        num_classes: int,
        top_k: int = 5,
    ) -> tuple[np.ndarray, np.ndarray]:
        refs = [ref_embeddings[ref_labels == c] for c in range(num_classes)]
        gen, imp = [], []
        for i in range(len(query_embeddings)):
            q = query_embeddings[i]
            c = int(query_labels[i])
            if len(refs[c]) > 0:
                so = refs[c] @ q
                ko = min(top_k, len(so))
                gen.append(float(np.mean(np.sort(so)[-ko:])))
            best_o = -1.0
            for oc in range(num_classes):
                if oc == c or len(refs[oc]) == 0:
                    continue
                s = refs[oc] @ q
                ko = min(top_k, len(s))
                tk = float(np.mean(np.sort(s)[-ko:]))
                if tk > best_o:
                    best_o = tk
            if best_o >= -0.99:
                imp.append(best_o)
        return np.asarray(gen, dtype=np.float32), np.asarray(imp, dtype=np.float32)

    def execute(
        self,
        classifier_type: str = "svm_rbf",
        multi_face_strategy: str = "largest_dominant",
        dominant_area_ratio: float = 2.5,
        min_det_score: float = 0.55,
        min_blur_score: float = 0.0,
        enable_outlier_filter: bool = True,
        remove_near_duplicate_embeddings: bool = True,
        include_video_frames: bool = False,
        test_size: float = 0.20,
        state_cb: Optional[Callable[[PipelineState, int, int, str], None]] = None,
        cancel_check: Optional[Callable[[], bool]] = None,
    ) -> TrainingResult:
        t0 = time.time()

        # Stage 1: SCANNING
        if state_cb:
            state_cb(PipelineState.SCANNING, 0, 1, "Scanning identity folders (read-only)...")
        stats = self.scan_uc.execute(
            compute_hashes=False,
            persist=True,
            progress_cb=(lambda i, t, m: state_cb(PipelineState.SCANNING, i, t, m)) if state_cb else None,
        )
        if stats.num_identities < 2:
            raise RuntimeError(f"Expected at least 2 identity folders, found {stats.num_identities}.")

        # Stage 2: PREPROCESSING
        if state_cb:
            state_cb(PipelineState.PREPROCESSING, 0, max(1, stats.total_images), "Validating images & checking exact duplicates...")
        validated_imgs, pre_logs = self.preprocess_uc.execute(
            stats,
            cancel_check=cancel_check,
            progress_cb=(lambda i, t, m: state_cb(PipelineState.PREPROCESSING, i, t, m)) if state_cb else None,
        )

        # Stage 3: EXTRACTING FEATURES
        video_rows = [r for r in stats.scan_records if r.get("media_type") == "video"]
        if state_cb:
            state_cb(PipelineState.EXTRACTING_FEATURES, 0, max(1, len(validated_imgs)), "Detecting faces & extracting ArcFace embeddings...")
        face_embs, dhashes, ext_logs = self.extract_uc.execute(
            validated_images=validated_imgs,
            video_rows=video_rows,
            multi_face_strategy=multi_face_strategy,
            dominant_area_ratio=dominant_area_ratio,
            min_det_score=min_det_score,
            min_blur_score=min_blur_score,
            include_video_frames=include_video_frames,
            cancel_check=cancel_check,
            progress_cb=(lambda i, t, m: state_cb(PipelineState.EXTRACTING_FEATURES, i, t, m)) if state_cb else None,
        )

        all_logs = pre_logs + ext_logs
        if len(face_embs) < 12:
            raise RuntimeError(f"Too few valid face embeddings extracted ({len(face_embs)}).")

        emb_mat = _l2_normalize_rows(np.vstack([fe.vector for fe in face_embs]).astype(np.float32))
        dhash_mat = np.vstack(dhashes).astype(bool)
        labels_str = [str(fe.label) for fe in face_embs]
        paths = [fe.source_path for fe in face_embs]
        det_scores = np.asarray([fe.face.det_score for fe in face_embs], dtype=np.float32)
        blur_scores = np.asarray([fe.face.blur_score for fe in face_embs], dtype=np.float32)

        keep_mask = np.ones(len(labels_str), dtype=bool)
        centroid_sims = np.ones(len(labels_str), dtype=np.float32)

        # Conservative outlier filtering (keeps valid lighting/pose variations >= 0.50;
        # removes genuinely wrong-person/corrupted faces < 0.30 or extreme low tail < 0.50)
        if enable_outlier_filter:
            class_to_idxs: dict[str, list[int]] = {}
            for i, lbl in enumerate(labels_str):
                class_to_idxs.setdefault(lbl, []).append(i)
            for idxs in class_to_idxs.values():
                if len(idxs) < 8:
                    continue
                sub = emb_mat[idxs]
                mean_v = sub.mean(axis=0)
                mean_v /= max(float(np.linalg.norm(mean_v)), 1e-8)
                init_sim = sub @ mean_v
                core = sub[init_sim >= np.percentile(init_sim, 30)]
                cent = core.mean(axis=0)
                cent /= max(float(np.linalg.norm(cent)), 1e-8)
                c_sims = sub @ cent
                med = float(np.median(c_sims))
                mad = float(np.median(np.abs(c_sims - med)))
                rstd = max(1.4826 * mad, 0.05)
                for li, gi in enumerate(idxs):
                    s = float(c_sims[li])
                    centroid_sims[gi] = s
                    if s < 0.30 or (s < 0.50 and s < (med - 3.5 * rstd)):
                        keep_mask[gi] = False

        path_to_idx = {p: i for i, p in enumerate(paths)}
        path_to_log = {r["path"]: r for r in all_logs}
        for rec in all_logs:
            si = path_to_idx.get(rec["path"])
            if si is not None:
                rec["centroid_similarity"] = round(float(centroid_sims[si]), 4)
                if not keep_mask[si]:
                    rec["status"] = "outlier_wrong_face"
                    rec["note"] = f"Low similarity ({centroid_sims[si]:.2f}) to class centroid"

        # Near-duplicate embedding removal (keeps sharpest copy)
        if remove_near_duplicate_embeddings:
            class_to_idxs = {}
            for i, lbl in enumerate(labels_str):
                if keep_mask[i]:
                    class_to_idxs.setdefault(lbl, []).append(i)
            q_score = det_scores * 100.0 + np.log1p(np.clip(blur_scores, 0, None))
            for idxs in class_to_idxs.values():
                ordered = sorted(idxs, key=lambda idx: float(q_score[idx]), reverse=True)
                kept_vecs: list[np.ndarray] = []
                for idx in ordered:
                    v = emb_mat[idx]
                    if kept_vecs and float(np.max(np.asarray(kept_vecs) @ v)) >= 0.96:
                        keep_mask[idx] = False
                        rec = path_to_log.get(paths[idx])
                        if rec is not None:
                            rec["status"] = "near_duplicate_removed"
                            rec["note"] = "Cosine >= 0.96 to sharper copy"
                        continue
                    kept_vecs.append(v)

        self.dataset_repo.save_processing_log(all_logs)

        kept_idxs = np.where(keep_mask)[0]
        clean_embs = emb_mat[kept_idxs]
        clean_dhashes = dhash_mat[kept_idxs]
        clean_labels_str = [labels_str[i] for i in kept_idxs]
        clean_paths = [paths[i] for i in kept_idxs]

        # Build leakage-free groups (same class dHash <= 6 OR cos_sim >= 0.94 to prevent chaining)
        groups = self._build_groups(clean_labels_str, clean_dhashes, clean_embs, cos_thr=self.group_cos_threshold)
        return self.train_from_embeddings(
            embeddings=clean_embs,
            labels_str=clean_labels_str,
            groups=groups,
            paths=clean_paths,
            logs=all_logs,
            stats=stats,
            classifier_type=classifier_type,
            multi_face_strategy=multi_face_strategy,
            enable_outlier_filter=enable_outlier_filter,
            remove_near_duplicate_embeddings=remove_near_duplicate_embeddings,
            include_video_frames=include_video_frames,
            test_size=test_size,
            state_cb=state_cb,
            cancel_check=cancel_check,
            start_time=t0,
        )

    def train_from_embeddings(
        self,
        embeddings: np.ndarray,
        labels_str: list[str],
        groups: np.ndarray,
        paths: list[str],
        logs: list[dict[str, Any]],
        stats: DatasetStatistics,
        classifier_type: str = "svm_rbf",
        multi_face_strategy: str = "largest_dominant",
        enable_outlier_filter: bool = True,
        remove_near_duplicate_embeddings: bool = True,
        include_video_frames: bool = False,
        test_size: float = 0.20,
        state_cb: Optional[Callable[[PipelineState, int, int, str], None]] = None,
        cancel_check: Optional[Callable[[], bool]] = None,
        start_time: Optional[float] = None,
    ) -> TrainingResult:
        """Train classifier on Train split, calibrate thresholds strictly on Validation,
        and report untouched metrics on held-out Test split."""
        t0 = start_time if start_time is not None else time.time()
        if cancel_check and cancel_check():
            raise TrainingCancelledError("Training cancelled.")

        emb_norm = _l2_normalize_rows(np.asarray(embeddings, dtype=np.float32))
        work_labels = list(labels_str)
        work_paths = list(paths) if len(paths) == len(work_labels) else []
        work_groups = np.asarray(groups, dtype=np.int32)

        # If Fast Retrain received degenerate groups (e.g., np.arange(N)), rebuild true cosine groups!
        if len(work_groups) != len(work_labels) or len(set(work_groups.tolist())) == len(work_labels):
            dummy_hash = np.zeros((len(work_labels), 1), dtype=bool)
            # Only use embedding cosine similarity when no dHashes are passed
            work_groups = self._build_groups_cos_only(work_labels, emb_norm, cos_thr=self.group_cos_threshold)

        # Canonical case-insensitive ordering matching FileDatasetRepository
        class_names = sorted(set(work_labels), key=lambda s: s.lower())
        name_to_id = {n: i for i, n in enumerate(class_names)}
        y = np.asarray([name_to_id[n] for n in work_labels], dtype=np.int32)

        # Strict 3-way split: Train (~60%) / Validation (~20%) / Test (~20%)
        if self.three_way_split_fn is not None:
            train_idx, val_idx, test_idx = self.three_way_split_fn(y, work_groups, 0.20, test_size)
        else:
            train_idx, test_idx = self.split_fn(y, work_groups, test_size)
            val_idx = np.empty((0,), dtype=np.int32)

        X_train, y_train, g_train = emb_norm[train_idx], y[train_idx], work_groups[train_idx]
        X_val, y_val, g_val = emb_norm[val_idx], y[val_idx], work_groups[val_idx]
        X_test, y_test, g_test = emb_norm[test_idx], y[test_idx], work_groups[test_idx]
        train_paths = [work_paths[i] for i in train_idx] if work_paths else []
        val_paths = [work_paths[i] for i in val_idx] if work_paths else []
        test_paths = [work_paths[i] for i in test_idx] if work_paths else []

        # Stage 4: TRAINING (on Train split ONLY)
        if state_cb:
            state_cb(
                PipelineState.TRAINING,
                1,
                2,
                f"Training {classifier_type.upper()} head on {len(X_train)} train embeddings "
                f"(val={len(X_val)}, test={len(X_test)}, {len(class_names)} students)...",
            )
        clf = self.classifier_factory(classifier_type)
        clf.fit(X_train, y_train)

        if cancel_check and cancel_check():
            raise TrainingCancelledError("Training cancelled.")

        if state_cb:
            state_cb(PipelineState.TRAINING, 2, 2, "Benchmarking candidate classifiers via grouped cross-validation...")
        cv_comp = self.cv_benchmark_fn(X_train, y_train, g_train)

        # Stage 5: VALIDATION CALIBRATION (never touches Test!)
        if state_cb:
            state_cb(PipelineState.EVALUATING, 1, 2, "Calibrating thresholds on validation set & evaluating held-out test set...")
        centroids = np.zeros((len(class_names), emb_norm.shape[1]), dtype=np.float32)
        class_refs: list[np.ndarray] = []
        for c in range(len(class_names)):
            sub = X_train[y_train == c]
            class_refs.append(sub)
            if len(sub) > 0:
                mv = sub.mean(axis=0)
                mv /= max(float(np.linalg.norm(mv)), 1e-8)
                centroids[c] = mv

        top_k = self.unknown_detector.top_k
        cal_X = X_val if len(X_val) > 0 else X_train
        cal_y = y_val if len(y_val) > 0 else y_train

        val_gen, val_imp = self._compute_topk_gen_imp(X_train, y_train, cal_X, cal_y, len(class_names), top_k=top_k)
        sim_cal = self._fit_similarity_calibrator(val_gen, val_imp)

        # Optimal EER threshold strictly from VALIDATION genuine vs LORO impostor top-k scores
        val_eer = 0.0
        val_eer_thr = 0.50
        if len(val_gen) > 0 and len(val_imp) > 0:
            grid = np.linspace(0.20, 0.90, 141)
            best_diff = 999.0
            for t in grid:
                far = float((val_imp >= t).mean())
                frr = float((val_gen < t).mean())
                if abs(far - frr) < best_diff:
                    best_diff = abs(far - frr)
                    val_eer_thr = float(t)
                    val_eer = (far + frr) / 2.0
        rec_thr = round(float(max(0.40, min(0.70, val_eer_thr + 0.05))), 2)

        # Per-class thresholds computed from VALIDATION top-k genuine distribution (NOT nearest-neighbor max!)
        class_thresholds: dict[str, float] = {}
        for c, cname in enumerate(class_names):
            c_q = cal_X[cal_y == c]
            ref = class_refs[c]
            if len(c_q) >= 3 and len(ref) >= 1:
                sims_c = c_q @ ref.T
                k_c = min(top_k, sims_c.shape[1])
                tk_vals = np.mean(np.sort(sims_c, axis=1)[:, -k_c:], axis=1)
                p5 = float(np.percentile(tk_vals, 5))
                class_thresholds[cname] = round(max(0.45, min(0.75, p5 - 0.05)), 3)
            else:
                class_thresholds[cname] = 0.50

        val_metrics: dict[str, Any] = {
            "val_samples": int(len(X_val)),
            "val_eer": round(float(val_eer), 5),
            "val_eer_threshold": round(float(val_eer_thr), 3),
            "val_recommended_threshold": rec_thr,
            "val_genuine_min": round(float(val_gen.min()), 4) if len(val_gen) else 0.0,
            "val_genuine_median": round(float(np.median(val_gen)), 4) if len(val_gen) else 0.0,
            "val_genuine_max": round(float(val_gen.max()), 4) if len(val_gen) else 0.0,
            "val_impostor_median": round(float(np.median(val_imp)), 4) if len(val_imp) else 0.0,
            "val_impostor_max": round(float(val_imp.max()), 4) if len(val_imp) else 0.0,
        }

        # Evaluate untouched TEST split using frozen operating thresholds
        member_thr = 0.75
        near_thr = 0.50
        y_pred = clf.predict(X_test)
        probs_test = clf.predict_proba(X_test)

        open_set_preds = np.full(len(X_test), -1, dtype=np.int32)
        test_tier_counts = {"GROUP 1 MEMBER": 0, "NEAR MATCH": 0, "NOT A GROUP 1 MEMBER": 0}
        for i in range(len(X_test)):
            dec = self.unknown_detector.decide(
                embedding=X_test[i],
                class_names=class_names,
                class_ref_embeddings=class_refs,
                centroids=centroids,
                class_probs=probs_test[i],
                global_similarity_threshold=near_thr,
                probability_threshold=0.50,
                member_threshold=member_thr,
                near_match_threshold=near_thr,
                sim_calibrator=sim_cal,
            )
            if dec.status == RecognitionStatus.RECOGNIZED:
                open_set_preds[i] = name_to_id[dec.predicted_identity]
                test_tier_counts["GROUP 1 MEMBER"] += 1
            elif dec.status == RecognitionStatus.NEAR_MATCH:
                test_tier_counts["NEAR MATCH"] += 1
            else:
                test_tier_counts["NOT A GROUP 1 MEMBER"] += 1

        # Also measure LORO impostors on untouched TEST split against the 3-tier bands
        test_gen, test_imp = self._compute_topk_gen_imp(X_train, y_train, X_test, y_test, len(class_names), top_k=top_k)
        three_tier_test = {
            "member_threshold": member_thr,
            "near_match_threshold": near_thr,
            "genuine_total": int(len(test_gen)),
            "genuine_member_count": int((test_gen >= member_thr).sum()),
            "genuine_near_count": int(((test_gen >= near_thr) & (test_gen < member_thr)).sum()),
            "genuine_rejected_count": int((test_gen < near_thr).sum()),
            "impostor_total": int(len(test_imp)),
            "impostor_false_accept_member": int((test_imp >= member_thr).sum()),
            "impostor_near_match": int(((test_imp >= near_thr) & (test_imp < member_thr)).sum()),
            "impostor_rejected_count": int((test_imp < near_thr).sum()),
            "dual_gate_counts": test_tier_counts,
        }

        eval_metrics = self.evaluate_uc.execute(
            y_true=y_test,
            y_pred=y_pred,
            class_names=class_names,
            train_embeddings=X_train,
            train_labels=y_train,
            test_embeddings=X_test,
            test_groups=g_test,
            y_pred_open_set=open_set_preds,
            similarity_threshold=near_thr,
            top_k=top_k,
            member_threshold=member_thr,
            near_match_threshold=near_thr,
            val_metrics=val_metrics,
            three_tier_test_summary=three_tier_test,
        )
        eval_metrics["classifier_type"] = classifier_type
        eval_metrics["cv_comparison"] = cv_comp
        eval_metrics["train_samples"] = int(len(X_train))
        eval_metrics["val_samples"] = int(len(X_val))
        eval_metrics["train_groups"] = int(len(set(g_train.tolist())))
        eval_metrics["val_groups"] = int(len(set(g_val.tolist())))
        eval_metrics["test_groups"] = int(len(set(g_test.tolist())))
        eval_metrics["class_thresholds"] = class_thresholds
        eval_metrics["validation_metrics"] = val_metrics
        eval_metrics["three_tier_test_summary"] = three_tier_test
        eval_metrics["sim_calibrator"] = {"coef": sim_cal[0], "intercept": sim_cal[1]} if sim_cal else None

        open_rej_rate = float(eval_metrics.get("open_set_metrics", {}).get("unknown_rejection_rate", 0.0))

        # Status breakdown from logs
        status_counts: dict[str, int] = {}
        for rec in logs:
            st_key = str(rec.get("status", "unknown"))
            status_counts[st_key] = status_counts.get(st_key, 0) + 1

        now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        model_version = datetime.now().strftime("v%Y%m%d_%H%M%S")

        metadata = ModelMetadata(
            model_version=model_version,
            trained_at=now_str,
            embedding_backend=self.backend_name,
            embedding_model=self.embedding_model_name,
            embedding_dim=int(emb_norm.shape[1]),
            classifier_type=classifier_type,
            class_names=class_names,
            num_classes=len(class_names),
            total_dataset_files=stats.total_files,
            total_dataset_images=stats.total_images,
            total_dataset_videos=stats.total_videos,
            total_clean_embeddings=int(len(emb_norm)),
            train_samples=int(len(X_train)),
            test_samples=int(len(X_test)),
            train_groups=int(len(set(g_train.tolist()))),
            test_groups=int(len(set(g_test.tolist()))),
            per_class_clean_counts={c: int((y == i).sum()) for i, c in enumerate(class_names)},
            per_class_train_counts={c: int((y_train == i).sum()) for i, c in enumerate(class_names)},
            per_class_test_counts={c: int((y_test == i).sum()) for i, c in enumerate(class_names)},
            status_counts=status_counts,
            test_accuracy=float(eval_metrics["accuracy"]),
            test_precision_macro=float(eval_metrics["precision_macro"]),
            test_recall_macro=float(eval_metrics["recall_macro"]),
            test_f1_macro=float(eval_metrics["f1_macro"]),
            recommended_similarity_threshold=rec_thr,
            class_thresholds=class_thresholds,
            default_probability_threshold=0.50,
            multi_face_strategy=multi_face_strategy,
            enable_outlier_filter=enable_outlier_filter,
            remove_near_duplicate_embeddings=remove_near_duplicate_embeddings,
            include_video_frames=include_video_frames,
            cv_comparison=cv_comp,
            open_set_unknown_rejection_rate=open_rej_rate,
            notes=(
                "Frozen pretrained ArcFace (buffalo_l) feature extractor + locally trained "
                f"{classifier_type.upper()} head. Strict 3-way grouped split "
                f"(train={len(X_train)}, val={len(X_val)}, test={len(X_test)}, cos_group>={self.group_cos_threshold:.2f})."
            ),
            val_samples=int(len(X_val)),
            val_groups=int(len(set(g_val.tolist()))),
            default_member_threshold=member_thr,
            default_near_match_threshold=near_thr,
            sim_calibrator_coef=(sim_cal[0] if sim_cal else None),
            sim_calibrator_intercept=(sim_cal[1] if sim_cal else None),
        )

        # Stage 5b: Save versioned artifacts
        if state_cb:
            state_cb(PipelineState.EVALUATING, 2, 2, "Saving versioned model, reports & PDF evaluation summary...")
        self.model_repo.save(
            classifier=clf,
            class_names=class_names,
            train_embeddings=X_train,
            train_labels=y_train,
            test_embeddings=X_test,
            test_labels=y_test,
            centroids=centroids,
            metadata=metadata,
            evaluation_metrics=eval_metrics,
            train_paths=train_paths,
            test_paths=test_paths,
            train_groups=g_train,
            test_groups=g_test,
            val_embeddings=X_val,
            val_labels=y_val,
            val_paths=val_paths,
            val_groups=g_val,
        )

        elapsed = time.time() - t0
        if state_cb:
            state_cb(PipelineState.COMPLETED, 1, 1, f"Completed {len(class_names)}-student training ({model_version}) in {elapsed:.1f}s.")

        return TrainingResult(
            metadata=metadata,
            evaluation_metrics=eval_metrics,
            processing_logs=logs,
            dataset_statistics=stats,
            elapsed_seconds=elapsed,
        )

    @staticmethod
    def _build_groups_cos_only(labels: list[str], embeddings: np.ndarray, cos_thr: float = 0.94) -> np.ndarray:
        n = len(labels)
        uf = _UnionFind(n)
        by_cls: dict[str, list[int]] = {}
        for i, lbl in enumerate(labels):
            by_cls.setdefault(lbl, []).append(i)
        emb_norm = _l2_normalize_rows(embeddings)
        for idxs in by_cls.values():
            m = len(idxs)
            if m <= 1:
                continue
            cos = emb_norm[idxs] @ emb_norm[idxs].T
            for a in range(m):
                for b in range(a + 1, m):
                    if cos[a, b] >= cos_thr:
                        uf.union(idxs[a], idxs[b])
        roots = [uf.find(i) for i in range(n)]
        remap = {r: gid for gid, r in enumerate(sorted(set(roots)))}
        return np.asarray([remap[r] for r in roots], dtype=np.int32)

    @staticmethod
    def _build_groups(
        labels: list[str],
        dhashes: np.ndarray,
        embeddings: np.ndarray,
        cos_thr: float = 0.94,
    ) -> np.ndarray:
        n = len(labels)
        uf = _UnionFind(n)
        by_cls: dict[str, list[int]] = {}
        for i, lbl in enumerate(labels):
            by_cls.setdefault(lbl, []).append(i)
        emb_norm = _l2_normalize_rows(embeddings)
        for idxs in by_cls.values():
            m = len(idxs)
            if m <= 1:
                continue
            sub_h = dhashes[idxs].astype(np.float32)
            hs = sub_h.sum(axis=1, keepdims=True)
            ham = hs + hs.T - 2.0 * (sub_h @ sub_h.T)
            cos = emb_norm[idxs] @ emb_norm[idxs].T
            for a in range(m):
                for b in range(a + 1, m):
                    if ham[a, b] <= 6 or cos[a, b] >= cos_thr:
                        uf.union(idxs[a], idxs[b])
        roots = [uf.find(i) for i in range(n)]
        remap = {r: gid for gid, r in enumerate(sorted(set(roots)))}
        return np.asarray([remap[r] for r in roots], dtype=np.int32)


class GetDashboardStatisticsUseCase:
    """Aggregate live dynamic dataset stats + model status for Overview & Analytics."""

    def __init__(self, dataset_repo: DatasetRepository, model_repo: ModelRepository) -> None:
        self.dataset_repo = dataset_repo
        self.model_repo = model_repo

    def execute(self, force_rescan: bool = False) -> dict[str, Any]:
        stats = None if force_rescan else self.dataset_repo.load_saved_scan_statistics()
        if stats is None:
            stats = self.dataset_repo.scan(compute_hashes=False)
            self.dataset_repo.save_scan_report(stats)

        logs = self.dataset_repo.load_processing_log()
        if logs:
            status_map: dict[str, int] = {}
            for r in logs:
                st_k = str(r.get("status", ""))
                status_map[st_k] = status_map.get(st_k, 0) + 1
            stats.valid_face_images = status_map.get("ok_single_face", 0) + status_map.get("ok_multi_face_dominant", 0)
            stats.no_face_images = status_map.get("no_face", 0)
            stats.multi_face_images = (
                status_map.get("ok_multi_face_dominant", 0)
                + status_map.get("multi_face_ambiguous", 0)
                + status_map.get("multi_face_skipped", 0)
            )
            stats.duplicate_images = status_map.get("exact_duplicate", 0) + status_map.get("near_duplicate_removed", 0)
            stats.outlier_images = status_map.get("outlier_wrong_face", 0)
            stats.invalid_images = (
                status_map.get("invalid_empty", 0)
                + status_map.get("read_error", 0)
                + status_map.get("decode_error", 0)
                + status_map.get("detection_error", 0)
                + status_map.get("too_blurry", 0)
            )
            stats.processing_success_rate = (
                round((stats.valid_face_images / stats.total_images) * 100.0, 2) if stats.total_images > 0 else 0.0
            )

        meta = self.model_repo.load_metadata()
        metrics = self.model_repo.load_evaluation_metrics()
        return {
            "dataset_statistics": stats,
            "model_available": self.model_repo.exists(),
            "model_metadata": meta,
            "evaluation_metrics": metrics,
            "processing_logs": logs,
        }
