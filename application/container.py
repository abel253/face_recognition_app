"""Dependency Injection container wiring Infrastructure adapters to Application use cases."""

from __future__ import annotations

from functools import partial
from typing import Any, Optional

import config
from application.use_cases import (
    DetectUnknownPersonUseCase,
    EvaluateModelUseCase,
    ExtractFaceEmbeddingsUseCase,
    GetDashboardStatisticsUseCase,
    PreprocessDatasetUseCase,
    RecognizeCameraImageUseCase,
    RecognizeUploadedImageUseCase,
    ScanDatasetUseCase,
    TrainRecognitionModelUseCase,
)
from infrastructure.file_dataset_repository import FileDatasetRepository
from infrastructure.image_codec import compute_blur_score, compute_dhash, crop_face, dhash_to_hex, resize_max_side
from infrastructure.insightface_adapter import InsightFaceFeatureExtractor
from infrastructure.local_model_repository import LocalModelRepository
from infrastructure.reporting import evaluate_full_model
from infrastructure.roster import resolve_student_identity
from infrastructure.sklearn_classifier import (
    SklearnRecognitionClassifier,
    benchmark_classifiers_cv,
    split_stratified_grouped,
    split_three_way_grouped,
)


def create_dataset_repository() -> FileDatasetRepository:
    return FileDatasetRepository(config.DATASET_ROOT)


def create_model_repository() -> LocalModelRepository:
    return LocalModelRepository()


def create_scan_use_case() -> ScanDatasetUseCase:
    return ScanDatasetUseCase(create_dataset_repository())


def create_dashboard_use_case() -> GetDashboardStatisticsUseCase:
    return GetDashboardStatisticsUseCase(create_dataset_repository(), create_model_repository())


def create_unknown_detector() -> DetectUnknownPersonUseCase:
    return DetectUnknownPersonUseCase(top_k=config.TOP_K_SIMILARITY)


def create_feature_extractor() -> InsightFaceFeatureExtractor:
    return InsightFaceFeatureExtractor(
        model_name=config.INSIGHTFACE_MODEL_NAME,
        det_size=config.DET_SIZE,
        min_face_size=config.MIN_FACE_SIZE_PX,
        default_min_det_score=config.MIN_DET_SCORE,
    )


def create_recognition_use_case(
    feature_extractor: Optional[InsightFaceFeatureExtractor] = None,
    bundle: Optional[dict[str, Any]] = None,
    camera: bool = False,
) -> RecognizeUploadedImageUseCase:
    ext = feature_extractor or create_feature_extractor()
    model_repo = create_model_repository()
    unk = create_unknown_detector()
    cls = RecognizeCameraImageUseCase if camera else RecognizeUploadedImageUseCase
    return cls(
        feature_extractor=ext,
        model_repo=model_repo,
        unknown_detector=unk,
        resize_fn=partial(resize_max_side, max_side=config.MAX_IMAGE_SIDE),
        crop_fn=partial(crop_face, margin=0.20),
        bundle=bundle,
        roster_resolver=resolve_student_identity,
    )


def create_fast_retrain_use_case() -> TrainRecognitionModelUseCase:
    """Create training use case reusing cached embeddings (avoids loading InsightFace ONNX)."""
    return TrainRecognitionModelUseCase(
        dataset_repo=create_dataset_repository(),
        model_repo=create_model_repository(),
        scan_uc=None,          # type: ignore[arg-type]
        preprocess_uc=None,    # type: ignore[arg-type]
        extract_uc=None,       # type: ignore[arg-type]
        evaluate_uc=EvaluateModelUseCase(evaluate_full_model),
        classifier_factory=lambda clf_t: SklearnRecognitionClassifier(clf_t, random_state=config.RANDOM_STATE),
        cv_benchmark_fn=partial(benchmark_classifiers_cv, random_state=config.RANDOM_STATE),
        split_fn=lambda y, g, ts: split_stratified_grouped(y, g, test_size=ts, random_state=config.RANDOM_STATE),
        three_way_split_fn=lambda y, g, vs, ts: split_three_way_grouped(y, g, val_size=vs, test_size=ts, random_state=config.RANDOM_STATE),
        group_cos_threshold=config.GROUP_COSINE_THRESHOLD,
        backend_name=f"InsightFace ({config.INSIGHTFACE_MODEL_NAME}) / frozen embeddings (cached)",
        embedding_model_name=config.INSIGHTFACE_MODEL_NAME,
        unknown_detector=create_unknown_detector(),
    )


def create_training_use_case(feature_extractor: Optional[InsightFaceFeatureExtractor] = None) -> TrainRecognitionModelUseCase:
    ds_repo = create_dataset_repository()
    model_repo = create_model_repository()
    ext = feature_extractor or create_feature_extractor()

    scan_uc = ScanDatasetUseCase(ds_repo)
    pre_uc = PreprocessDatasetUseCase(ds_repo)
    ext_uc = ExtractFaceEmbeddingsUseCase(
        dataset_repo=ds_repo,
        feature_extractor=ext,
        dhash_fn=compute_dhash,
        dhash_hex_fn=dhash_to_hex,
        resize_fn=partial(resize_max_side, max_side=config.MAX_IMAGE_SIDE),
        blur_fn=compute_blur_score,
    )
    eval_uc = EvaluateModelUseCase(evaluate_full_model)
    return TrainRecognitionModelUseCase(
        dataset_repo=ds_repo,
        model_repo=model_repo,
        scan_uc=scan_uc,
        preprocess_uc=pre_uc,
        extract_uc=ext_uc,
        evaluate_uc=eval_uc,
        classifier_factory=lambda clf_t: SklearnRecognitionClassifier(clf_t, random_state=config.RANDOM_STATE),
        cv_benchmark_fn=partial(benchmark_classifiers_cv, random_state=config.RANDOM_STATE),
        split_fn=lambda y, g, ts: split_stratified_grouped(y, g, test_size=ts, random_state=config.RANDOM_STATE),
        three_way_split_fn=lambda y, g, vs, ts: split_three_way_grouped(y, g, val_size=vs, test_size=ts, random_state=config.RANDOM_STATE),
        group_cos_threshold=config.GROUP_COSINE_THRESHOLD,
        backend_name=ext.backend_name,
        embedding_model_name=config.INSIGHTFACE_MODEL_NAME,
        unknown_detector=create_unknown_detector(),
    )
