"""CLI runner wired to the Clean Architecture use cases."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import config
from application.container import (
    create_dashboard_use_case,
    create_fast_retrain_use_case,
    create_model_repository,
    create_training_use_case,
)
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

    previous_metadata = create_model_repository().load_metadata()
    if args.fast_retrain:
        if not config.EMBEDDINGS_DB_PATH.exists():
            raise FileNotFoundError("No cached embeddings_db.npz found; run without --fast-retrain first.")
        dash = create_dashboard_use_case().execute(force_rescan=True)
        stats = dash["dataset_statistics"]
        logs = dash["processing_logs"]
        db = np.load(config.EMBEDDINGS_DB_PATH, allow_pickle=True)
        parts_e = [db["train_embeddings"], db["test_embeddings"]]
        parts_l = [db["train_labels"], db["test_labels"]]
        parts_g = [db["train_groups"], db["test_groups"]] if ("train_groups" in db and "test_groups" in db) else []
        parts_p = [list(db["train_paths"]), list(db["test_paths"])] if ("train_paths" in db and "test_paths" in db) else []
        if "val_embeddings" in db and len(db["val_embeddings"]) > 0:
            parts_e.append(db["val_embeddings"])
            parts_l.append(db["val_labels"])
            if parts_g and "val_groups" in db:
                parts_g.append(db["val_groups"])
            if parts_p and "val_paths" in db:
                parts_p.append(list(db["val_paths"]))
        cnames = [str(c) for c in db["class_names"]]
        all_e = np.vstack(parts_e).astype(np.float32)
        all_l = [cnames[int(i)] for i in np.concatenate(parts_l)]
        all_g = np.concatenate(parts_g) if parts_g else np.arange(len(all_l), dtype=np.int32)
        all_p = [p for sub in parts_p for p in sub] if parts_p else []

        uc = create_fast_retrain_use_case()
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
    print(f"Clean embeddings:          {m.total_clean_embeddings} (train={m.train_samples}, val={m.val_samples}, test={m.test_samples})")
    image_logs = [row for row in res.processing_logs if row.get("source_type") == "image"]
    used_images = sum(
        row.get("status") in {"ok_single_face", "ok_multi_face_dominant"}
        for row in image_logs
    )
    skipped_images = max(0, res.dataset_statistics.total_images - used_images)
    skipped_statuses: dict[str, int] = {}
    for row in image_logs:
        status = str(row.get("status", "unknown"))
        if status not in {"ok_single_face", "ok_multi_face_dominant"}:
            skipped_statuses[status] = skipped_statuses.get(status, 0) + 1
    print(
        f"Images scanned / used / skipped: {res.dataset_statistics.total_images} / "
        f"{used_images} / {skipped_images}"
    )
    if skipped_statuses:
        print("Skipped image reasons:        " + ", ".join(
            f"{status}={count}" for status, count in sorted(skipped_statuses.items())
        ))
    previous_counts = previous_metadata.per_class_clean_counts if previous_metadata else {}
    previous_by_key = {
        name.casefold(): (name, int(previous_counts.get(name, 0)))
        for name in previous_metadata.class_names
    } if previous_metadata else {}
    current_by_key = {
        name.casefold(): (name, int(m.per_class_clean_counts.get(name, 0)))
        for name in m.class_names
    }
    added_names = [
        name for key, (name, _) in current_by_key.items() if key not in previous_by_key
    ] if previous_metadata else m.class_names
    removed_names = [
        name for key, (name, _) in previous_by_key.items() if key not in current_by_key
    ]
    changed_counts = [
        f"{name} ({previous_by_key[key][1]} -> {count} clean samples)"
        for key, (name, count) in current_by_key.items()
        if key in previous_by_key and previous_by_key[key][1] != count
    ]
    print(f"New identities:             {', '.join(added_names) if added_names else 'none'}")
    print(f"Removed identities:         {', '.join(removed_names) if removed_names else 'none'}")
    print(f"Changed identity image counts: {', '.join(changed_counts) if changed_counts else 'none'}")
    print(f"Closed-set Accuracy:       {m.test_accuracy * 100:.2f}%")
    print(f"Macro P / R / F1:          {m.test_precision_macro*100:.2f}% / {m.test_recall_macro*100:.2f}% / {m.test_f1_macro*100:.2f}%")
    print(f"CV Comparison:             {m.cv_comparison}")
    tt = res.evaluation_metrics.get("three_tier_test_summary", {})
    if tt:
        print(f"Test 3-Tier (75%/50%):     Member={tt['genuine_member_count']}/{tt['genuine_total']} | Near={tt['genuine_near_count']}/{tt['genuine_total']} | FRR={tt['genuine_rejected_count']}/{tt['genuine_total']} | Imp FA={tt['impostor_false_accept_member']}/{tt['impostor_total']}")
    print(f"Pairwise EER:              {vs.get('eer', 0)*100:.3f}% (thr {vs.get('eer_threshold', 0):.2f})")
    print(f"LORO Unknown Rej. Rate:    {os_m.get('unknown_rejection_rate', 0)*100:.2f}% ({os_m.get('unknown_rejected_count', 0)}/{os_m.get('loro_queries', 0)})")
    print(f"LORO FAR / FRR / Coverage: {os_m.get('false_accept_rate_loro', 0)*100:.2f}% / {os_m.get('false_reject_rate', 0)*100:.2f}% / {os_m.get('recognition_coverage', 0)*100:.2f}%")
    print(f"Val-Calibrated Sim Thr:    {m.recommended_similarity_threshold:.2f}")
    print(f"Class thresholds:          {m.class_thresholds}")
    print(f"PDF Report:                {config.EVALUATION_PDF_PATH} ({config.EVALUATION_PDF_PATH.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
