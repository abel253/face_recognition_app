"""Integration tests against the real 7-person dataset and trained model."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import config
from application.container import (
    create_dataset_repository,
    create_feature_extractor,
    create_model_repository,
    create_recognition_use_case,
)
from domain.entities import RecognitionStatus
from infrastructure.image_codec import load_image_bgr, load_image_rgb


class TestIntegrationSevenClasses(unittest.TestCase):
    EXPECTED_SEVEN = {"Tigist", "abel", "beyene", "eyerus", "fetenech", "henok", "yesuf"}

    @classmethod
    def setUpClass(cls) -> None:
        cls.ds_repo = create_dataset_repository()
        cls.model_repo = create_model_repository()
        cls.extractor = create_feature_extractor()
        cls.bundle = cls.model_repo.load_bundle()
        cls.rec_uc = create_recognition_use_case(feature_extractor=cls.extractor, bundle=cls.bundle)
        cls.log_df = pd.read_csv(config.PROCESSING_LOG_CSV)

    def test_discovers_all_seven_identities_dynamically(self) -> None:
        names = {p.identity_id for p in self.ds_repo.discover_identities()}
        self.assertEqual(names, self.EXPECTED_SEVEN)
        self.assertEqual(set(self.bundle["class_names"]), self.EXPECTED_SEVEN)

    def test_recognizes_all_seven_registered_people(self) -> None:
        for cls_name in sorted(self.EXPECTED_SEVEN):
            row = self.log_df[(self.log_df["label"] == cls_name) & (self.log_df["status"] == "ok_single_face")].iloc[0]
            res = self.rec_uc.execute(load_image_bgr(row["path"]), load_image_rgb(row["path"]), similarity_threshold=0.40)
            self.assertGreaterEqual(len(res), 1, f"No face in {cls_name}/{row['filename']}")
            self.assertEqual(res[0].status, RecognitionStatus.RECOGNIZED, f"Failed {cls_name}: {res[0].decision_reason}")
            self.assertEqual(res[0].predicted_identity, cls_name)

    def test_rejects_unknown_outlier_face(self) -> None:
        unk = self.log_df[(self.log_df["status"] == "outlier_wrong_face") & (self.log_df["centroid_similarity"] < 0.10)].iloc[0]
        res = self.rec_uc.execute(load_image_bgr(unk["path"]), load_image_rgb(unk["path"]), similarity_threshold=0.40)
        self.assertGreaterEqual(len(res), 1)
        self.assertEqual(res[0].status, RecognitionStatus.UNKNOWN_PERSON)
        self.assertTrue(res[0].is_unknown)

    def test_handles_no_face_image(self) -> None:
        nf = self.log_df[self.log_df["status"] == "no_face"].iloc[0]
        res = self.rec_uc.execute(load_image_bgr(nf["path"]), load_image_rgb(nf["path"]))
        self.assertEqual(len(res), 0)

    def test_handles_heic_and_png(self) -> None:
        heic = self.log_df[(self.log_df["filename"].str.lower().str.endswith(".heic")) & (self.log_df["status"].str.startswith("ok_"))].iloc[0]
        png = self.log_df[(self.log_df["filename"].str.lower().str.endswith(".png")) & (self.log_df["status"].str.startswith("ok_"))].iloc[0]
        for row in (heic, png):
            res = self.rec_uc.execute(load_image_bgr(row["path"]), load_image_rgb(row["path"]), similarity_threshold=0.40)
            self.assertGreaterEqual(len(res), 1)
            self.assertEqual(res[0].status, RecognitionStatus.RECOGNIZED)
            self.assertEqual(res[0].predicted_identity, row["label"])

    def test_pdf_evaluation_report_generated(self) -> None:
        self.assertTrue(config.EVALUATION_PDF_PATH.exists())
        self.assertGreater(config.EVALUATION_PDF_PATH.stat().st_size, 5000)


if __name__ == "__main__":
    unittest.main(verbosity=2)
