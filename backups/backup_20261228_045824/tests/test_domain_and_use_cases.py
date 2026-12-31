"""Unit tests for Domain entities, PipelineState transitions, and Application use cases."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from application.use_cases import (
    DetectUnknownPersonUseCase,
    GetDashboardStatisticsUseCase,
    PreprocessDatasetUseCase,
)
from domain.entities import (
    DatasetStatistics,
    Face,
    ModelMetadata,
    Person,
    PipelineState,
    RecognitionStatus,
)


class _FakeDatasetRepo:
    def __init__(self, stats: DatasetStatistics, logs: list[dict]) -> None:
        self._stats = stats
        self._logs = logs

    def discover_identities(self):
        return self._stats.identities

    def scan(self, compute_hashes=False, progress_cb=None):
        return self._stats

    def load_image_bgr(self, path):
        return np.zeros((10, 10, 3), dtype=np.uint8)

    def load_image_rgb(self, path):
        return np.zeros((10, 10, 3), dtype=np.uint8)

    def extract_video_frames(self, video_path):
        return []

    def save_scan_report(self, stats):
        pass

    def save_processing_log(self, records):
        pass

    def load_processing_log(self):
        return self._logs

    def load_saved_scan_statistics(self):
        return self._stats


class _FakeModelRepo:
    def exists(self):
        return True

    def latest_mtime(self):
        return 1.0

    def save(self, *args, **kwargs):
        pass

    def load_bundle(self):
        return {}

    def load_metadata(self):
        return ModelMetadata(
            model_version="vtest",
            trained_at="2026-12-28",
            embedding_backend="fake",
            embedding_model="buffalo_l",
            embedding_dim=512,
            classifier_type="svm_rbf",
            class_names=["Tigist", "abel"],
            num_classes=2,
            total_dataset_files=10,
            total_dataset_images=10,
            total_dataset_videos=0,
            total_clean_embeddings=8,
            train_samples=6,
            test_samples=2,
            train_groups=6,
            test_groups=2,
        )

    def load_evaluation_metrics(self):
        return {"accuracy": 1.0}


class TestDomainAndUseCases(unittest.TestCase):
    def test_pipeline_states_exist(self) -> None:
        expected = {
            "IDLE",
            "SCANNING",
            "PREPROCESSING",
            "EXTRACTING FEATURES",
            "TRAINING",
            "EVALUATING",
            "COMPLETED",
            "FAILED",
            "CANCELLED",
        }
        self.assertEqual({s.value for s in PipelineState}, expected)

    def test_unknown_person_accepted_for_clear_match(self) -> None:
        rng = np.random.default_rng(7)
        c0 = np.zeros(8, dtype=np.float32); c0[0] = 1.0
        c1 = np.zeros(8, dtype=np.float32); c1[1] = 1.0
        ref0 = np.repeat(c0[None, :], 5, axis=0)
        ref1 = np.repeat(c1[None, :], 5, axis=0)
        query = c0 + rng.normal(0, 0.02, size=8).astype(np.float32)
        query /= np.linalg.norm(query)

        uc = DetectUnknownPersonUseCase(top_k=5)
        res = uc.decide(
            embedding=query,
            class_names=["Tigist", "abel"],
            class_ref_embeddings=[ref0, ref1],
            centroids=np.vstack([c0, c1]),
            class_probs=np.asarray([0.96, 0.04], dtype=np.float32),
            global_similarity_threshold=0.40,
            probability_threshold=0.50,
            face=Face(bbox=(0, 0, 100, 100), det_score=0.98),
        )
        self.assertEqual(res.status, RecognitionStatus.RECOGNIZED)
        self.assertEqual(res.predicted_identity, "Tigist")
        self.assertFalse(res.is_unknown)

    def test_near_match_borderline_tier(self) -> None:
        c0 = np.zeros(8, dtype=np.float32); c0[0] = 1.0
        c1 = np.zeros(8, dtype=np.float32); c1[1] = 1.0
        # Build vector with exact cosine similarity ~0.62 to c0 (inside 0.50-0.7499 NEAR MATCH band)
        q = np.zeros(8, dtype=np.float32)
        q[0] = 0.62
        q[2] = float(np.sqrt(1.0 - 0.62 ** 2))
        uc = DetectUnknownPersonUseCase(top_k=5)
        res = uc.decide(
            embedding=q,
            class_names=["Tigist", "abel"],
            class_ref_embeddings=[np.repeat(c0[None, :], 5, axis=0), np.repeat(c1[None, :], 5, axis=0)],
            centroids=np.vstack([c0, c1]),
            class_probs=np.asarray([0.85, 0.15], dtype=np.float32),
            member_threshold=0.75,
            near_match_threshold=0.50,
            probability_threshold=0.50,
        )
        self.assertEqual(res.status, RecognitionStatus.NEAR_MATCH)
        self.assertTrue(res.is_unknown)

    def test_unknown_person_rejected_even_if_svm_prob_high(self) -> None:
        c0 = np.zeros(8, dtype=np.float32); c0[0] = 1.0
        c1 = np.zeros(8, dtype=np.float32); c1[1] = 1.0
        # Orthogonal vector (unregistered stranger!)
        stranger = np.zeros(8, dtype=np.float32); stranger[7] = 1.0

        uc = DetectUnknownPersonUseCase(top_k=5)
        res = uc.decide(
            embedding=stranger,
            class_names=["Tigist", "abel"],
            class_ref_embeddings=[np.repeat(c0[None, :], 5, axis=0), np.repeat(c1[None, :], 5, axis=0)],
            centroids=np.vstack([c0, c1]),
            # Even if a closed-set classifier forces 0.99 probability, similarity gate MUST reject!
            class_probs=np.asarray([0.99, 0.01], dtype=np.float32),
            global_similarity_threshold=0.40,
            probability_threshold=0.50,
        )
        self.assertEqual(res.status, RecognitionStatus.UNKNOWN_PERSON)
        self.assertEqual(res.predicted_identity, "NOT A GROUP 1 MEMBER")
        self.assertTrue(res.is_unknown)
        self.assertNotIn("Tigist", res.decision_reason)
        self.assertNotIn("abel", res.decision_reason)

    def test_dashboard_statistics_aggregates_logs(self) -> None:
        stats = DatasetStatistics(
            dataset_root=".",
            identities=[Person("Tigist", "Tigist", "Tigist", 5), Person("abel", "abel", "abel", 5)],
            total_files=10,
            total_images=10,
            total_videos=0,
            total_unsupported=0,
            total_size_bytes=1024,
        )
        logs = [
            {"status": "ok_single_face"},
            {"status": "ok_multi_face_dominant"},
            {"status": "exact_duplicate"},
            {"status": "no_face"},
            {"status": "outlier_wrong_face"},
        ]
        uc = GetDashboardStatisticsUseCase(_FakeDatasetRepo(stats, logs), _FakeModelRepo())
        out = uc.execute()
        ds = out["dataset_statistics"]
        self.assertEqual(ds.num_identities, 2)
        self.assertEqual(ds.valid_face_images, 2)
        self.assertEqual(ds.duplicate_images, 1)
        self.assertEqual(ds.no_face_images, 1)
        self.assertEqual(ds.outlier_images, 1)
        self.assertEqual(ds.processing_success_rate, 20.0)

    def test_preprocess_rejects_empty_and_duplicate(self) -> None:
        stats = DatasetStatistics(
            dataset_root=".",
            identities=[],
            total_files=3,
            total_images=3,
            total_videos=0,
            total_unsupported=0,
            total_size_bytes=200,
            scan_records=[
                {"label": "a", "filename": "1.jpg", "path": "1.jpg", "media_type": "image", "size_bytes": 100, "sha256": "abc"},
                {"label": "a", "filename": "2.jpg", "path": "2.jpg", "media_type": "image", "size_bytes": 100, "sha256": "abc"},
                {"label": "a", "filename": "3.jpg", "path": "3.jpg", "media_type": "image", "size_bytes": 0, "sha256": ""},
            ],
        )
        accepted, logs = PreprocessDatasetUseCase(_FakeDatasetRepo(stats, [])).execute(stats)
        self.assertEqual(len(accepted), 1)
        self.assertEqual({l["status"] for l in logs}, {"exact_duplicate", "invalid_empty"})


if __name__ == "__main__":
    unittest.main(verbosity=2)
