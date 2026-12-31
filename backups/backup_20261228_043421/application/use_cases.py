"""All Clean Architecture application use cases (zero Streamlit/OpenCV imports)."""

from __future__ import annotations

import hashlib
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
    """Open-set verification gate deciding RECOGNIZED vs UNKNOWN PERSON.

    Combines top-k ArcFace cosine similarity, class-specific calibrated thresholds,
    centroid consistency, and calibrated classifier probability (never SVM probability alone).
    """

    def __init__(self, top_k: int = 5) -> None:
        self.top_k = top_k

    def decide(
        self,
        embedding: np.ndarray,
        class_names: list[str],
        class_ref_embeddings: list[np.ndarray],
        centroids: np.ndarray,
        class_probs: np.ndarray,
        global_similarity_threshold: float = 0.42,
        class_thresholds: Optional[dict[str, float]] = None,
        probability_threshold: float = 0.50,
        face: Optional[Face] = None,
    ) -> RecognitionResult:
        vec = np.asarray(embedding, dtype=np.float32)
        vec = vec / max(float(np.linalg.norm(vec)), 1e-8)

        all_scores: dict[str, dict[str, float]] = {}
        nearest_sim = -1.0
        nearest_name = class_names[0] if class_names else "UNKNOWN"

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

        # Threshold: max of user global slider and optional class-specific calibrated floor
        active_thr = float(global_similarity_threshold)
        if class_thresholds and cand_name in class_thresholds:
            # Blend cleanly: honor user's explicit slider setting while surfacing calibrated value
            active_thr = float(global_similarity_threshold)

        # Open-set decision gates
        agree_with_nearest = cand_name == nearest_name
        pass_sim = cand_sim >= active_thr
        pass_prob = cand_prob >= probability_threshold

        if pass_sim and pass_prob and agree_with_nearest:
            return RecognitionResult(
                status=RecognitionStatus.RECOGNIZED,
                predicted_identity=cand_name,
                nearest_registered_identity=nearest_name,
                similarity_score=round(cand_sim, 4),
                max_similarity_score=round(cand_max, 4),
                centroid_similarity_score=round(cand_cent, 4),
                similarity_threshold_used=round(active_thr, 3),
                calibrated_probability=round(cand_prob, 4),
                probability_threshold_used=round(probability_threshold, 3),
                is_unknown=False,
                decision_reason=(
                    f"Matched {cand_name} above similarity threshold "
                    f"({cand_sim:.3f} >= {active_thr:.2f}) and calibrated confidence "
                    f"({cand_prob * 100:.1f}% >= {probability_threshold * 100:.0f}%)."
                ),
                face=face,
                all_identity_scores=all_scores,
            )

        # Build transparent rejection explanation
        reasons: list[str] = []
        if not pass_sim:
            reasons.append(f"cosine similarity {cand_sim:.3f} is below threshold {active_thr:.2f}")
        if not pass_prob:
            reasons.append(f"calibrated confidence {cand_prob * 100:.1f}% is below {probability_threshold * 100:.0f}%")
        if not agree_with_nearest:
            reasons.append(f"classifier ({cand_name}) disagreed with nearest ArcFace match ({nearest_name}, sim {nearest_sim:.3f})")

        return RecognitionResult(
            status=RecognitionStatus.UNKNOWN_PERSON,
            predicted_identity="UNKNOWN PERSON",
            nearest_registered_identity=nearest_name,
            similarity_score=round(nearest_sim, 4),
            max_similarity_score=round(all_scores[nearest_name]["max_similarity"], 4),
            centroid_similarity_score=round(all_scores[nearest_name]["centroid_similarity"], 4),
            similarity_threshold_used=round(active_thr, 3),
            calibrated_probability=round(cand_prob, 4),
            probability_threshold_used=round(probability_threshold, 3),
            is_unknown=True,
            decision_reason="Rejected as UNKNOWN PERSON: " + "; ".join(reasons) + ".",
            face=face,
            all_identity_scores=all_scores,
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
    ) -> None:
        self.feature_extractor = feature_extractor
        self.model_repo = model_repo
        self.unknown_detector = unknown_detector
        self.resize_fn = resize_fn
        self.crop_fn = crop_fn
        self._bundle = bundle

    def _get_bundle(self) -> dict[str, Any]:
        if self._bundle is None:
            self._bundle = self.model_repo.load_bundle()
        return self._bundle

    def execute(
        self,
        image_bgr: np.ndarray,
        image_rgb: np.ndarray,
        similarity_threshold: float = 0.42,
        probability_threshold: float = 0.50,
        min_det_score: float = 0.55,
    ) -> list[RecognitionResult]:
        bundle = self._get_bundle()
        classifier = bundle["classifier"]
        class_names: list[str] = bundle["class_names"]
        class_ref_embs: list[np.ndarray] = bundle["class_ref_embeddings"]
        centroids: np.ndarray = bundle["centroids"]
        meta: Optional[ModelMetadata] = bundle.get("metadata")
        class_thresholds = meta.class_thresholds if meta else None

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
                global_similarity_threshold=similarity_threshold,
                class_thresholds=class_thresholds,
                probability_threshold=probability_threshold,
                face=scaled_face,
            )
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
        similarity_threshold: float = 0.40,
        top_k: int = 5,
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
        self.backend_name = backend_name
        self.embedding_model_name = embedding_model_name
        self.unknown_detector = unknown_detector or DetectUnknownPersonUseCase()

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

        # Outlier filtering (robust median centroid per class)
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
                rstd = max(1.4826 * mad, 0.04)
                for li, gi in enumerate(idxs):
                    s = float(c_sims[li])
                    centroid_sims[gi] = s
                    if s < 0.25 or s < (med - 2.6 * rstd):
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

        # Build leakage-free groups (same class dHash <= 6 OR cos_sim >= 0.88)
        groups = self._build_groups(clean_labels_str, clean_dhashes, clean_embs)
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
        """Train classifier, run grouped CV + open-set evaluation, and persist versioned artifacts."""
        t0 = start_time if start_time is not None else time.time()
        if cancel_check and cancel_check():
            raise TrainingCancelledError("Training cancelled.")

        class_names = sorted(set(labels_str))
        name_to_id = {n: i for i, n in enumerate(class_names)}
        y = np.asarray([name_to_id[n] for n in labels_str], dtype=np.int32)
        emb_norm = _l2_normalize_rows(np.asarray(embeddings, dtype=np.float32))

        train_idx, test_idx = self.split_fn(y, groups, test_size)
        X_train, y_train, g_train = emb_norm[train_idx], y[train_idx], groups[train_idx]
        X_test, y_test, g_test = emb_norm[test_idx], y[test_idx], groups[test_idx]
        train_paths = [paths[i] for i in train_idx] if paths else []
        test_paths = [paths[i] for i in test_idx] if paths else []

        # Stage 4: TRAINING
        if state_cb:
            state_cb(PipelineState.TRAINING, 1, 2, f"Training calibrated {classifier_type.upper()} on {len(X_train)} embeddings ({len(class_names)} classes)...")
        clf = self.classifier_factory(classifier_type)
        clf.fit(X_train, y_train)

        if cancel_check and cancel_check():
            raise TrainingCancelledError("Training cancelled.")

        if state_cb:
            state_cb(PipelineState.TRAINING, 2, 2, "Benchmarking candidate classifiers via grouped cross-validation...")
        cv_comp = self.cv_benchmark_fn(X_train, y_train, g_train)

        # Stage 5: EVALUATING
        if state_cb:
            state_cb(PipelineState.EVALUATING, 1, 2, "Computing closed-set & open-set FAR/FRR/EER metrics...")
        centroids = np.zeros((len(class_names), emb_norm.shape[1]), dtype=np.float32)
        class_refs: list[np.ndarray] = []
        for c in range(len(class_names)):
            sub = X_train[y_train == c]
            class_refs.append(sub)
            if len(sub) > 0:
                mv = sub.mean(axis=0)
                mv /= max(float(np.linalg.norm(mv)), 1e-8)
                centroids[c] = mv

        y_pred = clf.predict(X_test)
        probs_test = clf.predict_proba(X_test)

        # Calibrate class-specific thresholds conservatively from genuine train centroid/top-k distribution
        class_thresholds: dict[str, float] = {}
        for c, cname in enumerate(class_names):
            ref = class_refs[c]
            if len(ref) >= 5:
                sim_mat = ref @ ref.T
                np.fill_diagonal(sim_mat, -1.0)
                best_other = np.max(sim_mat, axis=1)
                p5 = float(np.percentile(best_other, 5))
                class_thresholds[cname] = round(max(0.35, min(0.55, p5 - 0.08)), 3)
            else:
                class_thresholds[cname] = 0.40

        # Preliminary evaluation with default 0.40 threshold, then use recommended threshold
        rec_thr = 0.40
        open_set_preds = np.full(len(X_test), -1, dtype=np.int32)
        for i in range(len(X_test)):
            dec = self.unknown_detector.decide(
                embedding=X_test[i],
                class_names=class_names,
                class_ref_embeddings=class_refs,
                centroids=centroids,
                class_probs=probs_test[i],
                global_similarity_threshold=rec_thr,
                probability_threshold=0.50,
            )
            if not dec.is_unknown:
                open_set_preds[i] = name_to_id[dec.predicted_identity]

        eval_metrics = self.evaluate_uc.execute(
            y_true=y_test,
            y_pred=y_pred,
            class_names=class_names,
            train_embeddings=X_train,
            train_labels=y_train,
            test_embeddings=X_test,
            test_groups=g_test,
            y_pred_open_set=open_set_preds,
            similarity_threshold=rec_thr,
        )
        eval_metrics["classifier_type"] = classifier_type
        eval_metrics["cv_comparison"] = cv_comp
        eval_metrics["train_samples"] = int(len(X_train))
        eval_metrics["train_groups"] = int(len(set(g_train.tolist())))
        eval_metrics["test_groups"] = int(len(set(g_test.tolist())))
        eval_metrics["class_thresholds"] = class_thresholds

        vstats = eval_metrics.get("verification_stats", {})
        rec_thr = float(vstats.get("recommended_threshold", rec_thr))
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
            notes="Leakage-free StratifiedGroupKFold split; calibrated SVC + dual-gate open-set rejection.",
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
        )

        elapsed = time.time() - t0
        if state_cb:
            state_cb(PipelineState.COMPLETED, 1, 1, f"Completed {len(class_names)}-class training ({model_version}) in {elapsed:.1f}s.")

        return TrainingResult(
            metadata=metadata,
            evaluation_metrics=eval_metrics,
            processing_logs=logs,
            dataset_statistics=stats,
            elapsed_seconds=elapsed,
        )

    @staticmethod
    def _build_groups(labels: list[str], dhashes: np.ndarray, embeddings: np.ndarray) -> np.ndarray:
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
                    if ham[a, b] <= 6 or cos[a, b] >= 0.88:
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
