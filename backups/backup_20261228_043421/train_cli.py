"""CLI runner wired to the Clean Architecture use cases."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import config
from application.container import create_dashboard_use_case, create_training_use_case
from domain.entities import PipelineState


def _print_state(state: PipelineState, cur: int, tot: int, msg: str) -> None:
    pct = (cur / tot * 100.0) if tot > 0 else 0.0
    print(f"[{state.value:<19}] ({cur}/{tot} | {pct:5.1f}%) {msg}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the FaceID AI recognition model.")
    parser.add_argument("--classifier", default=config.DEFAULT_CLASSIFIER_TYPE, choices=["svm_rbf", "svm_linear", "logistic_regression", "knn"])
    parser.add_argument("--multi-face", default=config.MULTI_FACE_STRATEGY, choices=["largest_dominant", "skip"])
    parser.add_argument("--include-videos", action="store_true")
    parser.add_argument("--test-size", type=float, default=config.TEST_SIZE)
    parser.add_argument("--fast-retrain", action="store_true", help="Reuse cached extracted ArcFace embeddings from models/embeddings_db.npz.")
    args = parser.parse_args()

    if args.fast_retrain:
        if not config.EMBEDDINGS_DB_PATH.exists():
            raise FileNotFoundError("No cached embeddings_db.npz found; run without --fast-retrain first.")
        dash = create_dashboard_use_case().execute(force_rescan=True)
        stats = dash["dataset_statistics"]
        logs = dash["processing_logs"]
        db = np.load(config.EMBEDDINGS_DB_PATH, allow_pickle=True)
        tr_e, tr_l = db["train_embeddings"], db["train_labels"]
        te_e, te_l = db["test_embeddings"], db["test_labels"]
        cnames = [str(c) for c in db["class_names"]]
        all_e = np.vstack([tr_e, te_e]).astype(np.float32)
        all_l = [cnames[int(i)] for i in np.concatenate([tr_l, te_l])]
        all_g = np.concatenate([db["train_groups"], db["test_groups"]]) if ("train_groups" in db and "test_groups" in db) else np.arange(len(all_l), dtype=np.int32)
        all_p = (list(db["train_paths"]) + list(db["test_paths"])) if ("train_paths" in db and "test_paths" in db) else []

        # Avoid loading InsightFace ONNX when retraining from cached embeddings
        from application.use_cases import DetectUnknownPersonUseCase, EvaluateModelUseCase, TrainRecognitionModelUseCase
        from application.container import create_dataset_repository, create_model_repository
        from infrastructure.reporting import evaluate_full_model
        from infrastructure.sklearn_classifier import SklearnRecognitionClassifier, benchmark_classifiers_cv, split_stratified_grouped

        uc = TrainRecognitionModelUseCase(
            dataset_repo=create_dataset_repository(),
            model_repo=create_model_repository(),
            scan_uc=None,          # type: ignore[arg-type]
            preprocess_uc=None,    # type: ignore[arg-type]
            extract_uc=None,       # type: ignore[arg-type]
            evaluate_uc=EvaluateModelUseCase(evaluate_full_model),
            classifier_factory=lambda t: SklearnRecognitionClassifier(t, random_state=config.RANDOM_STATE),
            cv_benchmark_fn=lambda X, y, g: benchmark_classifiers_cv(X, y, g, random_state=config.RANDOM_STATE),
            split_fn=lambda y, g, ts: split_stratified_grouped(y, g, test_size=ts, random_state=config.RANDOM_STATE),
            backend_name="InsightFace (buffalo_l) / ONNXRuntime (cached embeddings)",
            embedding_model_name=config.INSIGHTFACE_MODEL_NAME,
            unknown_detector=DetectUnknownPersonUseCase(top_k=config.TOP_K_SIMILARITY),
        )
        res = uc.train_from_embeddings(
            embeddings=all_e,
            labels_str=all_l,
            groups=all_g,
            paths=all_p,
            logs=logs,
            stats=stats,
            classifier_type=args.classifier,
            multi_face_strategy=args.multi_face,
            include_video_frames=args.include_videos,
            test_size=args.test_size,
            state_cb=_print_state,
        )
    else:
        uc = create_training_use_case()
        res = uc.execute(
            classifier_type=args.classifier,
            multi_face_strategy=args.multi_face,
            include_video_frames=args.include_videos,
            test_size=args.test_size,
            state_cb=_print_state,
        )

    m = res.metadata
    os_m = res.evaluation_metrics.get("open_set_metrics", {})
    vs = res.evaluation_metrics.get("verification_stats", {})
    print("\n================ TRAINING SUMMARY ================")
    print(f"Model version:             {m.model_version}")
    print(f"Elapsed:                   {res.elapsed_seconds:.2f}s")
    print(f"Identities ({m.num_classes}):            {', '.join(m.class_names)}")
    print(f"Clean embeddings:          {m.total_clean_embeddings} (train={m.train_samples}, test={m.test_samples})")
    print(f"Closed-set Accuracy:       {m.test_accuracy * 100:.2f}%")
    print(f"Macro P / R / F1:          {m.test_precision_macro*100:.2f}% / {m.test_recall_macro*100:.2f}% / {m.test_f1_macro*100:.2f}%")
    print(f"CV Comparison:             {m.cv_comparison}")
    print(f"Pairwise EER:              {vs.get('eer', 0)*100:.3f}% (thr {vs.get('eer_threshold', 0):.2f})")
    print(f"LORO Unknown Rej. Rate:    {os_m.get('unknown_rejection_rate', 0)*100:.2f}% ({os_m.get('unknown_rejected_count', 0)}/{os_m.get('loro_queries', 0)})")
    print(f"LORO FAR / FRR / Coverage: {os_m.get('false_accept_rate_loro', 0)*100:.2f}% / {os_m.get('false_reject_rate', 0)*100:.2f}% / {os_m.get('recognition_coverage', 0)*100:.2f}%")
    print(f"Recommended Sim Thr:       {m.recommended_similarity_threshold:.2f}")
    print(f"Class thresholds:          {m.class_thresholds}")
    print(f"PDF Report:                {config.EVALUATION_PDF_PATH} ({config.EVALUATION_PDF_PATH.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
