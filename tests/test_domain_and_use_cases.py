"""Unit tests for Domain entities, PipelineState transitions, and Application use cases."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from application.use_cases import (
    DetectUnknownPersonUseCase,
    ExtractFaceEmbeddingsUseCase,
    GetDashboardStatisticsUseCase,
    PreprocessDatasetUseCase,
)
from domain.entities import (
    DatasetStatistics,
    Face,
    ModelMetadata,
    Person,
    PipelineState,
    RecognitionResult,
    RecognitionStatus,
)
from infrastructure.local_model_repository import LocalModelRepository
from infrastructure.roster import load_student_roster
from presentation.components import build_recognition_roster_rows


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
        self.assertEqual(res.status.value, "GROUP 1 MEMBER (NEAR MATCH)")
        self.assertFalse(res.is_unknown)

    def test_near_match_rejected_if_classifier_prob_low(self) -> None:
        c0 = np.zeros(8, dtype=np.float32); c0[0] = 1.0
        c1 = np.zeros(8, dtype=np.float32); c1[1] = 1.0
        q = np.zeros(8, dtype=np.float32)
        q[0] = 0.62
        q[2] = float(np.sqrt(1.0 - 0.62 ** 2))
        uc = DetectUnknownPersonUseCase(top_k=5)
        res = uc.decide(
            embedding=q,
            class_names=["Tigist", "abel"],
            class_ref_embeddings=[np.repeat(c0[None, :], 5, axis=0), np.repeat(c1[None, :], 5, axis=0)],
            centroids=np.vstack([c0, c1]),
            class_probs=np.asarray([0.40, 0.35], dtype=np.float32),
            member_threshold=0.75,
            near_match_threshold=0.50,
            probability_threshold=0.50,
        )
        self.assertEqual(res.status, RecognitionStatus.UNKNOWN_PERSON)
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

    def test_extract_skips_corrupted_image_and_logs_warning(self) -> None:
        class CorruptImageRepo(_FakeDatasetRepo):
            def load_image_bgr(self, path):
                raise ValueError("invalid image data")

        stats = DatasetStatistics(".", [], 1, 1, 0, 0, 1)
        uc = ExtractFaceEmbeddingsUseCase(
            dataset_repo=CorruptImageRepo(stats, []),
            feature_extractor=None,
            dhash_fn=lambda image: np.zeros(64, dtype=bool),
            dhash_hex_fn=lambda bits: "",
            resize_fn=lambda image: (image, 1.0),
            blur_fn=lambda image, bbox: 0.0,
        )
        with self.assertLogs("faceid_ai.training", level="WARNING") as captured:
            embeddings, _, logs = uc.execute(
                [{"label": "person", "filename": "broken.jpg", "path": "broken.jpg"}]
            )
        self.assertEqual(embeddings, [])
        self.assertEqual(logs[0]["status"], "decode_error")
        self.assertIn("Skipping unreadable image", captured.output[0])

    def test_existing_model_files_are_backed_up(self) -> None:
        artifact_names = (
            "face_classifier.joblib",
            "label_encoder.joblib",
            "embeddings_db.npz",
            "model_metadata.json",
        )
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            artifact_paths = [root / name for name in artifact_names]
            for path in artifact_paths:
                path.write_bytes(("old-" + path.name).encode("utf-8"))
            backup_root = root / "backups"

            with (
                patch("config.CLASSIFIER_PATH", artifact_paths[0]),
                patch("config.LABEL_ENCODER_PATH", artifact_paths[1]),
                patch("config.EMBEDDINGS_DB_PATH", artifact_paths[2]),
                patch("config.MODEL_METADATA_PATH", artifact_paths[3]),
                patch("config.MODEL_BACKUPS_DIR", backup_root),
            ):
                backup_path = LocalModelRepository._backup_current_model()

            self.assertIsNotNone(backup_path)
            backup_dir = Path(backup_path)
            self.assertTrue(backup_dir.is_dir())
            for path in artifact_paths:
                self.assertEqual((backup_dir / path.name).read_bytes(), ("old-" + path.name).encode("utf-8"))

    def test_roster_table_uses_exact_roster_and_deduplicates_people(self) -> None:
        def result(status, identity, similarity, full_name=""):
            return RecognitionResult(
                status=status,
                predicted_identity=identity,
                nearest_registered_identity=identity,
                similarity_score=similarity,
                max_similarity_score=similarity,
                centroid_similarity_score=similarity,
                similarity_threshold_used=0.5,
                calibrated_probability=0.9,
                probability_threshold_used=0.5,
                is_unknown=status == RecognitionStatus.UNKNOWN_PERSON,
                decision_reason="",
                full_name=full_name,
            )

        roster = load_student_roster()
        rows = build_recognition_roster_rows(
            [
                result(RecognitionStatus.NEAR_MATCH, "abel", 0.62),
                result(RecognitionStatus.RECOGNIZED, "ABEL", 0.91),
                result(RecognitionStatus.RECOGNIZED, "new_person", 0.88, "New Person"),
                result(RecognitionStatus.UNKNOWN_PERSON, "NOT A GROUP 1 MEMBER", 0.23),
                result(RecognitionStatus.UNKNOWN_PERSON, "NOT A GROUP 1 MEMBER", 0.18),
            ],
            roster,
        )

        self.assertEqual(len(rows), 3)
        self.assertEqual(
            rows[0],
            {
                "NO": "1",
                "Name": "Abel Shewangzaw",
                "Id": "1600024",
                "Group": "Group 1 Student",
                "Status": "Recognized",
                "Confidence": "91.0%",
            },
        )
        self.assertEqual(rows[1]["Name"], "New Person")
        self.assertEqual(rows[1]["Id"], "N/A")
        self.assertEqual(rows[1]["Group"], "Other")
        self.assertEqual(rows[2]["Name"], "Not A Group 1 student")
        self.assertEqual(rows[2]["Status"], "Unmatched (2 face(s))")


if __name__ == "__main__":
    unittest.main(verbosity=2)
