"""Pure domain entities and value objects (zero framework dependencies)."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Optional

import numpy as np


class PipelineState(str, Enum):
    """Strict state machine for dataset processing and model training lifecycle."""

    IDLE = "IDLE"
    SCANNING = "SCANNING"
    PREPROCESSING = "PREPROCESSING"
    EXTRACTING_FEATURES = "EXTRACTING FEATURES"
    TRAINING = "TRAINING"
    EVALUATING = "EVALUATING"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"
    CANCELLED = "CANCELLED"


class RecognitionStatus(str, Enum):
    """Explicit open-set Group 1 recognition outcomes."""

    RECOGNIZED = "GROUP 1 MEMBER"
    NEAR_MATCH = "GROUP 1 MEMBER (NEAR MATCH)"
    UNKNOWN_PERSON = "NOT A GROUP 1 MEMBER"
    FACE_NOT_DETECTED = "FACE NOT DETECTED"


@dataclass(frozen=True)
class Person:
    """Registered identity entity derived dynamically from a dataset folder."""

    identity_id: str
    display_name: str
    folder_path: str
    image_count: int = 0
    video_count: int = 0
    size_bytes: int = 0


@dataclass
class Face:
    """Detected face bounding box, landmarks, quality score, and optional crop."""

    bbox: tuple[float, float, float, float]
    det_score: float
    landmarks: Optional[np.ndarray] = None
    blur_score: float = 0.0
    crop_rgb: Optional[np.ndarray] = None


@dataclass
class FaceEmbedding:
    """L2-normalized facial identity embedding extracted from a detected Face."""

    vector: np.ndarray
    face: Face
    source_path: str = ""
    label: Optional[str] = None
    group_id: Optional[int] = None
    dhash_hex: str = ""


@dataclass
class RecognitionResult:
    """Structured open-set recognition decision for a single detected face."""

    status: RecognitionStatus
    predicted_identity: str
    nearest_registered_identity: str
    similarity_score: float
    max_similarity_score: float
    centroid_similarity_score: float
    similarity_threshold_used: float
    calibrated_probability: Optional[float]
    probability_threshold_used: float
    is_unknown: bool
    decision_reason: str
    face: Optional[Face] = None
    all_identity_scores: dict[str, dict[str, float]] = field(default_factory=dict)
    student_id: str = ""
    full_name: str = ""
    member_threshold_used: float = 0.75
    near_match_threshold_used: float = 0.50
    similarity_confidence: Optional[float] = None
    quality_note: str = ""


@dataclass
class DatasetStatistics:
    """Aggregated read-only dataset statistics discovered dynamically."""

    dataset_root: str
    identities: list[Person]
    total_files: int
    total_images: int
    total_videos: int
    total_unsupported: int
    total_size_bytes: int
    format_counts: dict[str, int] = field(default_factory=dict)
    valid_face_images: int = 0
    invalid_images: int = 0
    no_face_images: int = 0
    multi_face_images: int = 0
    duplicate_images: int = 0
    outlier_images: int = 0
    processing_success_rate: float = 0.0
    per_identity_records: list[dict[str, Any]] = field(default_factory=list)
    scan_records: list[dict[str, Any]] = field(default_factory=list)

    @property
    def num_identities(self) -> int:
        return len(self.identities)

    @property
    def identity_names(self) -> list[str]:
        return [p.identity_id for p in self.identities]


@dataclass
class ModelMetadata:
    """Persistent versioned metadata describing a trained recognition model."""

    model_version: str
    trained_at: str
    embedding_backend: str
    embedding_model: str
    embedding_dim: int
    classifier_type: str
    class_names: list[str]
    num_classes: int
    total_dataset_files: int
    total_dataset_images: int
    total_dataset_videos: int
    total_clean_embeddings: int
    train_samples: int
    test_samples: int
    train_groups: int
    test_groups: int
    per_class_clean_counts: dict[str, int] = field(default_factory=dict)
    per_class_train_counts: dict[str, int] = field(default_factory=dict)
    per_class_test_counts: dict[str, int] = field(default_factory=dict)
    status_counts: dict[str, int] = field(default_factory=dict)
    test_accuracy: float = 0.0
    test_precision_macro: float = 0.0
    test_recall_macro: float = 0.0
    test_f1_macro: float = 0.0
    recommended_similarity_threshold: float = 0.50
    class_thresholds: dict[str, float] = field(default_factory=dict)
    default_probability_threshold: float = 0.50
    multi_face_strategy: str = "largest_dominant"
    enable_outlier_filter: bool = True
    remove_near_duplicate_embeddings: bool = True
    include_video_frames: bool = False
    cv_comparison: dict[str, float] = field(default_factory=dict)
    open_set_unknown_rejection_rate: float = 0.0
    notes: str = ""
    val_samples: int = 0
    val_groups: int = 0
    default_member_threshold: float = 0.75
    default_near_match_threshold: float = 0.50
    sim_calibrator_coef: Optional[float] = None
    sim_calibrator_intercept: Optional[float] = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_version": self.model_version,
            "trained_at": self.trained_at,
            "embedding_backend": self.embedding_backend,
            "embedding_model": self.embedding_model,
            "embedding_dim": self.embedding_dim,
            "classifier_type": self.classifier_type,
            "class_names": self.class_names,
            "num_classes": self.num_classes,
            "total_dataset_files": self.total_dataset_files,
            "total_dataset_images": self.total_dataset_images,
            "total_dataset_videos": self.total_dataset_videos,
            "total_clean_embeddings": self.total_clean_embeddings,
            "train_samples": self.train_samples,
            "test_samples": self.test_samples,
            "train_groups": self.train_groups,
            "test_groups": self.test_groups,
            "per_class_clean_counts": self.per_class_clean_counts,
            "per_class_train_counts": self.per_class_train_counts,
            "per_class_test_counts": self.per_class_test_counts,
            "status_counts": self.status_counts,
            "test_accuracy": self.test_accuracy,
            "test_precision_macro": self.test_precision_macro,
            "test_recall_macro": self.test_recall_macro,
            "test_f1_macro": self.test_f1_macro,
            "recommended_similarity_threshold": self.recommended_similarity_threshold,
            "class_thresholds": self.class_thresholds,
            "default_probability_threshold": self.default_probability_threshold,
            "multi_face_strategy": self.multi_face_strategy,
            "enable_outlier_filter": self.enable_outlier_filter,
            "remove_near_duplicate_embeddings": self.remove_near_duplicate_embeddings,
            "include_video_frames": self.include_video_frames,
            "cv_comparison": self.cv_comparison,
            "open_set_unknown_rejection_rate": self.open_set_unknown_rejection_rate,
            "notes": self.notes,
            "val_samples": self.val_samples,
            "val_groups": self.val_groups,
            "default_member_threshold": self.default_member_threshold,
            "default_near_match_threshold": self.default_near_match_threshold,
            "sim_calibrator_coef": self.sim_calibrator_coef,
            "sim_calibrator_intercept": self.sim_calibrator_intercept,
        }


@dataclass
class TrainingResult:
    """Outcome of a complete training and evaluation run."""

    metadata: ModelMetadata
    evaluation_metrics: dict[str, Any]
    processing_logs: list[dict[str, Any]]
    dataset_statistics: DatasetStatistics
    elapsed_seconds: float
    cancelled: bool = False
