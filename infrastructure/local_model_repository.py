"""Disk-backed ModelRepository with versioning, training history log, and safe serialization."""

from __future__ import annotations

import json
import shutil
from typing import Any, Optional

import joblib
import numpy as np

import config
from infrastructure.logging_config import get_logger
from domain.entities import ModelMetadata
from domain.interfaces import ModelRepository
from infrastructure.reporting import save_evaluation_reports

logger = get_logger("faceid_ai.model_repo")


class LocalModelRepository(ModelRepository):
    """Persists trained models, embeddings, metadata, and history strictly locally."""

    @staticmethod
    def _backup_current_model() -> Optional[str]:
        """Preserve the active classifier and its label/embedding metadata before replacement."""
        artifacts = (
            config.CLASSIFIER_PATH,
            config.LABEL_ENCODER_PATH,
            config.EMBEDDINGS_DB_PATH,
            config.MODEL_METADATA_PATH,
        )
        existing = [path for path in artifacts if path.is_file()]
        if not existing:
            return None

        from datetime import datetime

        backup_dir = config.MODEL_BACKUPS_DIR / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        backup_dir.mkdir(parents=True, exist_ok=False)
        for path in existing:
            shutil.copy2(path, backup_dir / path.name)
        logger.info("Backed up %d active model artifacts to %s", len(existing), backup_dir)
        return str(backup_dir)

    def exists(self) -> bool:
        return all(
            p.exists()
            for p in (
                config.CLASSIFIER_PATH,
                config.LABEL_ENCODER_PATH,
                config.EMBEDDINGS_DB_PATH,
                config.MODEL_METADATA_PATH,
            )
        )

    def latest_mtime(self) -> float:
        mtimes = [
            p.stat().st_mtime
            for p in (
                config.CLASSIFIER_PATH,
                config.LABEL_ENCODER_PATH,
                config.EMBEDDINGS_DB_PATH,
                config.MODEL_METADATA_PATH,
            )
            if p.exists()
        ]
        return max(mtimes) if mtimes else 0.0

    def save(
        self,
        classifier: Any,
        class_names: list[str],
        train_embeddings: np.ndarray,
        train_labels: np.ndarray,
        test_embeddings: np.ndarray,
        test_labels: np.ndarray,
        centroids: np.ndarray,
        metadata: ModelMetadata,
        evaluation_metrics: dict[str, Any],
        train_paths: list[str] | None = None,
        test_paths: list[str] | None = None,
        train_groups: np.ndarray | None = None,
        test_groups: np.ndarray | None = None,
        val_embeddings: np.ndarray | None = None,
        val_labels: np.ndarray | None = None,
        val_paths: list[str] | None = None,
        val_groups: np.ndarray | None = None,
    ) -> None:
        config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
        config.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
        self._backup_current_model()

        # Save raw sklearn pipeline if wrapped in SklearnRecognitionClassifier
        clf_obj = getattr(classifier, "pipeline", classifier)
        joblib.dump(clf_obj, config.CLASSIFIER_PATH)

        from sklearn.preprocessing import LabelEncoder

        le = LabelEncoder()
        le.classes_ = np.asarray(class_names, dtype=object)
        joblib.dump(le, config.LABEL_ENCODER_PATH)

        save_kwargs: dict[str, Any] = {
            "train_embeddings": train_embeddings.astype(np.float32),
            "train_labels": train_labels.astype(np.int32),
            "test_embeddings": test_embeddings.astype(np.float32),
            "test_labels": test_labels.astype(np.int32),
            "centroids": centroids.astype(np.float32),
            "class_names": np.asarray(class_names, dtype=object),
        }
        if train_paths is not None:
            save_kwargs["train_paths"] = np.asarray(train_paths, dtype=object)
        if test_paths is not None:
            save_kwargs["test_paths"] = np.asarray(test_paths, dtype=object)
        if train_groups is not None:
            save_kwargs["train_groups"] = train_groups.astype(np.int32)
        if test_groups is not None:
            save_kwargs["test_groups"] = test_groups.astype(np.int32)
        if val_embeddings is not None:
            save_kwargs["val_embeddings"] = val_embeddings.astype(np.float32)
        if val_labels is not None:
            save_kwargs["val_labels"] = val_labels.astype(np.int32)
        if val_paths is not None:
            save_kwargs["val_paths"] = np.asarray(val_paths, dtype=object)
        if val_groups is not None:
            save_kwargs["val_groups"] = val_groups.astype(np.int32)
        np.savez_compressed(config.EMBEDDINGS_DB_PATH, **save_kwargs)

        meta_dict = metadata.to_dict()
        with open(config.MODEL_METADATA_PATH, "w", encoding="utf-8") as f:
            json.dump(meta_dict, f, indent=2, ensure_ascii=False)

        # Append to training history log
        history = self.load_training_history()
        history.append(
            {
                "model_version": metadata.model_version,
                "trained_at": metadata.trained_at,
                "num_classes": metadata.num_classes,
                "class_names": metadata.class_names,
                "classifier_type": metadata.classifier_type,
                "clean_embeddings": metadata.total_clean_embeddings,
                "test_accuracy": metadata.test_accuracy,
                "test_f1_macro": metadata.test_f1_macro,
                "unknown_rejection_rate": metadata.open_set_unknown_rejection_rate,
                "threshold": metadata.recommended_similarity_threshold,
            }
        )
        with open(config.MODEL_HISTORY_PATH, "w", encoding="utf-8") as f:
            json.dump(history[-25:], f, indent=2, ensure_ascii=False)

        save_evaluation_reports(meta_dict, evaluation_metrics)
        logger.info(
            "Saved model %s (%d classes, acc=%.4f, open_set_rej=%.4f)",
            metadata.model_version,
            metadata.num_classes,
            metadata.test_accuracy,
            metadata.open_set_unknown_rejection_rate,
        )

    def load_bundle(self) -> dict[str, Any]:
        if not self.exists():
            raise FileNotFoundError("Trained model artifacts not found. Run Model Training first.")
        clf = joblib.load(config.CLASSIFIER_PATH)
        le = joblib.load(config.LABEL_ENCODER_PATH)
        class_names = [str(c) for c in le.classes_]

        db = np.load(config.EMBEDDINGS_DB_PATH, allow_pickle=True)
        tr_e = db["train_embeddings"].astype(np.float32)
        tr_e = tr_e / np.clip(np.linalg.norm(tr_e, axis=1, keepdims=True), 1e-8, None)
        tr_l = db["train_labels"].astype(np.int32)
        centroids = db["centroids"].astype(np.float32)
        class_refs = [tr_e[tr_l == i] for i in range(len(class_names))]

        tr_p = [str(p) for p in db["train_paths"]] if "train_paths" in db else []
        class_ref_paths: dict[str, str] = {}
        if len(tr_p) == len(tr_l):
            for i, cname in enumerate(class_names):
                idxs = np.where(tr_l == i)[0]
                if len(idxs) > 0:
                    class_ref_paths[cname] = tr_p[int(idxs[0])]

        return {
            "classifier": clf,
            "label_encoder": le,
            "class_names": class_names,
            "train_embeddings": tr_e,
            "train_labels": tr_l,
            "test_embeddings": db["test_embeddings"].astype(np.float32),
            "test_labels": db["test_labels"].astype(np.int32),
            "val_embeddings": db["val_embeddings"].astype(np.float32) if "val_embeddings" in db else np.empty((0, tr_e.shape[1]), dtype=np.float32),
            "val_labels": db["val_labels"].astype(np.int32) if "val_labels" in db else np.empty((0,), dtype=np.int32),
            "centroids": centroids,
            "class_ref_embeddings": class_refs,
            "class_ref_paths": class_ref_paths,
            "metadata": self.load_metadata(),
        }

    def load_metadata(self) -> Optional[ModelMetadata]:
        if not config.MODEL_METADATA_PATH.exists():
            return None
        try:
            with open(config.MODEL_METADATA_PATH, "r", encoding="utf-8") as f:
                data = json.load(f)
        except Exception:
            return None
        return ModelMetadata(
            model_version=str(data.get("model_version", "v1")),
            trained_at=str(data.get("trained_at", "—")),
            embedding_backend=str(data.get("embedding_backend", "InsightFace")),
            embedding_model=str(data.get("embedding_model", config.INSIGHTFACE_MODEL_NAME)),
            embedding_dim=int(data.get("embedding_dim", config.EMBEDDING_DIM)),
            classifier_type=str(data.get("classifier_type", config.DEFAULT_CLASSIFIER_TYPE)),
            class_names=[str(c) for c in data.get("class_names", [])],
            num_classes=int(data.get("num_classes", len(data.get("class_names", [])))),
            total_dataset_files=int(data.get("total_dataset_files", 0)),
            total_dataset_images=int(data.get("total_dataset_images", 0)),
            total_dataset_videos=int(data.get("total_dataset_videos", 0)),
            total_clean_embeddings=int(data.get("total_clean_embeddings", 0)),
            train_samples=int(data.get("train_samples", 0)),
            test_samples=int(data.get("test_samples", 0)),
            train_groups=int(data.get("train_groups", 0)),
            test_groups=int(data.get("test_groups", 0)),
            per_class_clean_counts=dict(data.get("per_class_clean_counts", {})),
            per_class_train_counts=dict(data.get("per_class_train_counts", {})),
            per_class_test_counts=dict(data.get("per_class_test_counts", {})),
            status_counts=dict(data.get("status_counts", {})),
            test_accuracy=float(data.get("test_accuracy", 0.0)),
            test_precision_macro=float(data.get("test_precision_macro", 0.0)),
            test_recall_macro=float(data.get("test_recall_macro", 0.0)),
            test_f1_macro=float(data.get("test_f1_macro", 0.0)),
            recommended_similarity_threshold=float(data.get("recommended_similarity_threshold", config.DEFAULT_SIMILARITY_THRESHOLD)),
            class_thresholds=dict(data.get("class_thresholds", {})),
            default_probability_threshold=float(data.get("default_probability_threshold", config.DEFAULT_PROBABILITY_THRESHOLD)),
            multi_face_strategy=str(data.get("multi_face_strategy", config.MULTI_FACE_STRATEGY)),
            enable_outlier_filter=bool(data.get("enable_outlier_filter", True)),
            remove_near_duplicate_embeddings=bool(data.get("remove_near_duplicate_embeddings", True)),
            include_video_frames=bool(data.get("include_video_frames", False)),
            cv_comparison=dict(data.get("cv_comparison", {})),
            open_set_unknown_rejection_rate=float(data.get("open_set_unknown_rejection_rate", 0.0)),
            notes=str(data.get("notes", "")),
            val_samples=int(data.get("val_samples", 0)),
            val_groups=int(data.get("val_groups", 0)),
            default_member_threshold=float(data.get("default_member_threshold", config.DEFAULT_MEMBER_THRESHOLD)),
            default_near_match_threshold=float(data.get("default_near_match_threshold", config.DEFAULT_NEAR_MATCH_THRESHOLD)),
            sim_calibrator_coef=(float(data["sim_calibrator_coef"]) if data.get("sim_calibrator_coef") is not None else None),
            sim_calibrator_intercept=(float(data["sim_calibrator_intercept"]) if data.get("sim_calibrator_intercept") is not None else None),
        )

    def load_evaluation_metrics(self) -> Optional[dict[str, Any]]:
        if not config.EVALUATION_METRICS_PATH.exists():
            return None
        try:
            with open(config.EVALUATION_METRICS_PATH, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return None

    def load_training_history(self) -> list[dict[str, Any]]:
        if not config.MODEL_HISTORY_PATH.exists():
            return []
        try:
            with open(config.MODEL_HISTORY_PATH, "r", encoding="utf-8") as f:
                val = json.load(f)
                return val if isinstance(val, list) else []
        except Exception:
            return []
