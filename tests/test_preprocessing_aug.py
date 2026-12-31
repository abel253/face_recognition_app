"""Focused tests for face preprocessing and evaluation-only augmentation."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

try:
    import cv2  # type: ignore
except ImportError as exc:
    cv2 = None
    _CV2_IMPORT_ERROR = exc
else:
    _CV2_IMPORT_ERROR = None
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from preprocessing_aug import apply_patch_occlusion, make_comparison_grid, preprocess_face


class TestPreprocessingAug(unittest.TestCase):
    def test_prealigned_crop_is_normalized_and_quality_flagged(self) -> None:
        image = np.zeros((112, 112, 3), dtype=np.uint8)

        result = preprocess_face(image, min_sharpness=1.0)

        self.assertEqual(result.image_bgr.shape, (112, 112, 3))
        self.assertEqual(result.image_bgr.dtype, np.uint8)
        self.assertEqual(result.sharpness, 0.0)
        self.assertFalse(result.quality_passed)
        self.assertEqual(result.landmarks.shape, (5, 2))

    def test_landmark_alignment_returns_arcface_size(self) -> None:
        image = np.full((224, 224, 3), 127, dtype=np.uint8)
        landmarks = np.asarray(
            [
                [76.5892, 103.3926],
                [147.0636, 103.0028],
                [112.0504, 143.4726],
                [83.0990, 184.7310],
                [141.4598, 184.4082],
            ],
            dtype=np.float32,
        )

        result = preprocess_face(image, landmarks=landmarks)

        self.assertEqual(result.image_bgr.shape, (112, 112, 3))
        self.assertTrue(np.isfinite(result.image_bgr).all())

    def test_face_analyzer_landmarks_are_used(self) -> None:
        landmarks = np.asarray(
            [
                [76.5892, 103.3926],
                [147.0636, 103.0028],
                [112.0504, 143.4726],
                [83.0990, 184.7310],
                [141.4598, 184.4082],
            ],
            dtype=np.float32,
        )

        class FakeAnalyzer:
            def get(self, image):
                return [SimpleNamespace(kps=landmarks, det_score=0.95)]

        result = preprocess_face(
            np.full((224, 224, 3), 127, dtype=np.uint8),
            face_analyzer=FakeAnalyzer(),
        )

        self.assertEqual(result.image_bgr.shape, (112, 112, 3))
        np.testing.assert_array_equal(result.landmarks, landmarks)

    def test_occlusion_is_reproducible_and_can_preserve_eye_regions(self) -> None:
        image = np.full((112, 112, 3), 180, dtype=np.uint8)
        landmarks = np.asarray(
            [[38, 51], [74, 51], [56, 72], [42, 92], [71, 92]],
            dtype=np.float32,
        )
        kwargs = {
            "grid_range": (1, 1),
            "drop_prob": 1.0,
            "mode": "dark",
            "landmarks": landmarks,
            "preserve_eyes": True,
        }
        first = apply_patch_occlusion(image, rng=np.random.default_rng(4), **kwargs)
        second = apply_patch_occlusion(image, rng=np.random.default_rng(4), **kwargs)

        self.assertTrue(np.array_equal(first, second))
        self.assertTrue(np.array_equal(first[48:55, 34:43], image[48:55, 34:43]))
        self.assertFalse(np.array_equal(first, image))

    def test_default_occlusion_modes_preserve_shape_and_dtype(self) -> None:
        image = np.arange(112 * 112 * 3, dtype=np.uint8).reshape((112, 112, 3))

        for mode in ("mosaic_or_mean", "mosaic", "mean"):
            result = apply_patch_occlusion(
                image,
                grid_range=(4, 4),
                drop_prob=1.0,
                mode=mode,
                rng=np.random.default_rng(12),
            )
            self.assertEqual(result.shape, image.shape)
            self.assertEqual(result.dtype, image.dtype)
            self.assertFalse(np.array_equal(result, image))

    def test_comparison_grid_is_written_as_png(self) -> None:
        clean = np.full((32, 32, 3), 90, dtype=np.uint8)
        aug = np.full((32, 32, 3), 20, dtype=np.uint8)
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "comparison.png"

            saved = make_comparison_grid([clean], [aug], path)
            decoded = cv2.imread(str(saved), cv2.IMREAD_COLOR)

        self.assertEqual(saved, path)
        self.assertIsNotNone(decoded)
        self.assertGreater(decoded.shape[1], clean.shape[1] * 2)

    def test_non_aligned_image_requires_landmarks_or_analyzer(self) -> None:
        with self.assertRaisesRegex(ValueError, "Provide five landmarks"):
            preprocess_face(np.zeros((160, 160, 3), dtype=np.uint8))


if __name__ == "__main__":
    unittest.main()
