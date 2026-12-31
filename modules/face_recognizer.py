"""Face recognition inference engine with dual-gate UNKNOWN rejection."""

from __future__ import annotations

from typing import Any

import joblib
import numpy as np

import config
from modules.face_detector import FaceDetector
from modules.feature_extractor import FeatureExtractor
from utils.helpers import load_json, model_artifacts_exist
from utils.image_utils import crop_face, resize_max_side


class FaceRecognizer:
    """Loads saved ArcFace embeddings + classifier and recognizes faces in images."""

    def __init__(
        self,
        extractor: FeatureExtractor | None = None,
        min_face_size: int = config.MIN_FACE_SIZE_PX,
        min_det_score: float = config.MIN_DET_SCORE,
    ) -> None:
        if not model_artifacts_exist():
            raise FileNotFoundError(
                "Trained model artifacts not found. Please train the model on the Model Training page first."
            )

        self.classifier = joblib.load(config.CLASSIFIER_PATH)
        self.label_encoder = joblib.load(config.LABEL_ENCODER_PATH)
        self.metadata = load_json(config.MODEL_METADATA_PATH) or {}

        db = np.load(config.EMBEDDINGS_DB_PATH, allow_pickle=True)
        train_embs = db["train_embeddings"].astype(np.float32)
        norms = np.linalg.norm(train_embs, axis=1, keepdims=True)
        self.train_embeddings = train_embs / np.clip(norms, 1e-8, None)
        self.train_labels = db["train_labels"].astype(np.int32)
        self.centroids = db["centroids"].astype(np.float32)
        self.class_names = [str(c) for c in self.label_encoder.classes_]

        self.class_ref_embeddings: list[np.ndarray] = [
            self.train_embeddings[self.train_labels == i] for i in range(len(self.class_names))
        ]

        self.extractor = extractor if extractor is not None else FeatureExtractor()
        self.detector = FaceDetector(
            extractor=self.extractor,
            min_face_size=min_face_size,
            min_det_score=min_det_score,
        )

    def recognize_image(
        self,
        image_bgr: np.ndarray,
        image_rgb: np.ndarray | None = None,
        similarity_threshold: float = config.DEFAULT_SIMILARITY_THRESHOLD,
        probability_threshold: float = config.DEFAULT_PROBABILITY_THRESHOLD,
        top_k: int = config.TOP_K_SIMILARITY,
        min_det_score: float | None = None,
    ) -> list[dict[str, Any]]:
        """Detect all faces in an image and identify each face with unknown rejection.

        Returns a list of result dicts ordered left-to-right.
        """
        if image_rgb is None:
            image_rgb = image_bgr[:, :, ::-1].copy()

        proc_bgr, scale = resize_max_side(image_bgr, config.MAX_IMAGE_SIDE)
        inv_scale = 1.0 / scale if scale > 0 else 1.0

        prev_det = self.detector.min_det_score
        if min_det_score is not None:
            self.detector.min_det_score = float(min_det_score)
        try:
            faces = self.detector.detect(proc_bgr, extract_embedding=True)
        finally:
            self.detector.min_det_score = prev_det

        # Sort left-to-right for consistent numbering (#1, #2, ...)
        faces.sort(key=lambda f: f.bbox[0])

        results: list[dict[str, Any]] = []
        for face in faces:
            if face.embedding is None:
                continue

            emb = face.embedding.astype(np.float32)
            emb = emb / max(float(np.linalg.norm(emb)), 1e-8)

            # Classifier probabilities across all registered identities
            probs = self.classifier.predict_proba(emb.reshape(1, -1))[0]
            best_idx = int(np.argmax(probs))
            best_prob = float(probs[best_idx])
            candidate_name = self.class_names[best_idx]

            # ArcFace cosine similarity against EVERY registered class (for full transparency)
            all_scores: dict[str, dict[str, float]] = {}
            best_sim_overall = -1.0
            best_sim_class = candidate_name

            for c_idx, c_name in enumerate(self.class_names):
                ref = self.class_ref_embeddings[c_idx]
                if len(ref) == 0:
                    topk_sim = 0.0
                    max_sim = 0.0
                    cent_sim = 0.0
                else:
                    sims = ref @ emb
                    k = min(top_k, len(sims))
                    topk_sim = float(np.mean(np.sort(sims)[-k:]))
                    max_sim = float(np.max(sims))
                    cent_sim = float(self.centroids[c_idx] @ emb)
                all_scores[c_name] = {
                    "probability": round(float(probs[c_idx]), 4),
                    "topk_similarity": round(topk_sim, 4),
                    "max_similarity": round(max_sim, 4),
                    "centroid_similarity": round(cent_sim, 4),
                }
                if topk_sim > best_sim_overall:
                    best_sim_overall = topk_sim
                    best_sim_class = c_name

            cand_sim = all_scores[candidate_name]["topk_similarity"]
            cand_max_sim = all_scores[candidate_name]["max_similarity"]
            cand_cent_sim = all_scores[candidate_name]["centroid_similarity"]

            # Dual-gate unknown face rejection
            pass_sim = cand_sim >= similarity_threshold
            pass_prob = best_prob >= probability_threshold
            is_unknown = not (pass_sim and pass_prob)

            if is_unknown:
                if not pass_sim and not pass_prob:
                    reason = f"Below both similarity ({cand_sim:.2f} < {similarity_threshold:.2f}) and confidence ({best_prob * 100:.1f}% < {probability_threshold * 100:.0f}%)"
                elif not pass_sim:
                    reason = f"Low ArcFace similarity ({cand_sim:.2f} < {similarity_threshold:.2f})"
                else:
                    reason = f"Low classifier confidence ({best_prob * 100:.1f}% < {probability_threshold * 100:.0f}%)"
                final_label = "UNKNOWN"
            else:
                reason = "Matched above both similarity and confidence thresholds"
                final_label = candidate_name

            # Map bbox & landmarks back to original image resolution
            ox1, oy1, ox2, oy2 = [v * inv_scale for v in face.bbox]
            kps_orig = face.kps * inv_scale if face.kps is not None else None
            face_crop = crop_face(image_rgb, (ox1, oy1, ox2, oy2), margin=0.20)

            results.append(
                {
                    "bbox": (float(ox1), float(oy1), float(ox2), float(oy2)),
                    "kps": kps_orig,
                    "det_score": round(float(face.det_score), 4),
                    "label": final_label,
                    "candidate_name": candidate_name,
                    "closest_similarity_name": best_sim_class,
                    "is_unknown": is_unknown,
                    "similarity": round(cand_sim, 4),
                    "max_similarity": round(cand_max_sim, 4),
                    "centroid_similarity": round(cand_cent_sim, 4),
                    "probability": round(best_prob, 4),
                    "decision_reason": reason,
                    "all_scores": all_scores,
                    "crop_rgb": face_crop,
                }
            )

        return results
