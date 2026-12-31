"""Abstract interfaces (ports) enforcing Clean Architecture dependency inversion."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Callable, Optional

import numpy as np

from domain.entities import DatasetStatistics, Face, FaceEmbedding, ModelMetadata, Person


class FaceDetector(ABC):
    """Port for detecting faces in an image."""

    @abstractmethod
    def detect(self, image_bgr: np.ndarray) -> list[Face]:
        """Detect valid faces in a BGR image."""


class FeatureExtractor(ABC):
    """Port for extracting aligned L2-normalized face embeddings."""

    @property
    @abstractmethod
    def backend_name(self) -> str:
        """Human-readable name of the underlying embedding model & runtime."""

    @abstractmethod
    def detect_and_extract(self, image_bgr: np.ndarray, min_det_score: float | None = None) -> list[FaceEmbedding]:
        """Detect faces and return corresponding L2-normalized embeddings."""


class RecognitionClassifier(ABC):
    """Port for supervised closed-set identity classification over embeddings."""

    @property
    @abstractmethod
    def classifier_type(self) -> str:
        """Identifier of the classifier algorithm."""

    @abstractmethod
    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        """Fit classifier on L2-normalized embeddings X and integer labels y."""

    @abstractmethod
    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict integer class indices for embeddings X."""

    @abstractmethod
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Predict calibrated class probabilities for embeddings X."""


class DatasetRepository(ABC):
    """Port for read-only dataset discovery and loading."""

    @abstractmethod
    def discover_identities(self) -> list[Person]:
        """Dynamically discover all identity folders without hardcoding count."""

    @abstractmethod
    def scan(
        self,
        compute_hashes: bool = False,
        progress_cb: Optional[Callable[[int, int, str], None]] = None,
    ) -> DatasetStatistics:
        """Scan all identity folders read-only and return DatasetStatistics."""

    @abstractmethod
    def load_image_bgr(self, path: str) -> np.ndarray:
        """Load image safely as uint8 BGR array."""

    @abstractmethod
    def load_image_rgb(self, path: str) -> np.ndarray:
        """Load image safely as uint8 RGB array."""

    @abstractmethod
    def extract_video_frames(self, video_path: str) -> list[tuple[str, np.ndarray]]:
        """Optionally extract quality non-duplicate BGR frames from a video."""

    @abstractmethod
    def save_scan_report(self, stats: DatasetStatistics) -> None:
        """Persist scan inventory CSV without touching original folders."""

    @abstractmethod
    def save_processing_log(self, records: list[dict[str, Any]]) -> None:
        """Persist detailed image validation & processing log CSV."""

    @abstractmethod
    def load_processing_log(self) -> list[dict[str, Any]]:
        """Load saved processing log rows if available."""

    @abstractmethod
    def load_saved_scan_statistics(self) -> Optional[DatasetStatistics]:
        """Load cached scan CSV as DatasetStatistics if available."""


class ModelRepository(ABC):
    """Port for persisting and loading versioned models, embeddings, and reports."""

    @abstractmethod
    def exists(self) -> bool:
        """Return True when all required trained artifacts exist."""

    @abstractmethod
    def latest_mtime(self) -> float:
        """Return newest modification timestamp across saved model artifacts."""

    @abstractmethod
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
    ) -> None:
        """Persist trained classifier, reference embeddings, metadata, and evaluation artifacts."""

    @abstractmethod
    def load_bundle(self) -> dict[str, Any]:
        """Load trained classifier, embeddings DB, class names, and metadata."""

    @abstractmethod
    def load_metadata(self) -> Optional[ModelMetadata]:
        """Load ModelMetadata if present."""

    @abstractmethod
    def load_evaluation_metrics(self) -> Optional[dict[str, Any]]:
        """Load latest evaluation metrics JSON if present."""
