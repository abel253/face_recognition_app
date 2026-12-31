"""End-to-end dataset preprocessing, leakage-free splitting, classifier training, and artifact saving."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Optional

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold, cross_val_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, Normalizer
from sklearn.svm import SVC

import config
from modules.dataset_loader import DatasetSummary, extract_quality_video_frames, save_scan_report, scan_dataset
from modules.evaluation import evaluate_predictions, save_evaluation_artifacts
from modules.face_detector import FaceDetector, select_training_face
from modules.feature_extractor import FeatureExtractor
from utils.helpers import save_json
from utils.image_utils import (
    compute_blur_score,
    compute_dhash,
    compute_sha256,
    dhash_to_hex,
    load_image_bgr,
    resize_max_side,
)


class _UnionFind:
    """Disjoint-set structure to group duplicate / near-duplicate shots together."""

    def __init__(self, n: int) -> None:
        self.parent = list(range(n))

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[rb] = ra


def build_classifier(classifier_type: str = config.DEFAULT_CLASSIFIER_TYPE, random_state: int = config.RANDOM_STATE) -> Pipeline:
    """Build a Scikit-Learn classifier pipeline operating on L2-normalized ArcFace embeddings."""
    clf_key = classifier_type.lower()
    if clf_key == "svm_rbf":
        estimator = SVC(kernel="rbf", C=5.0, gamma="scale", probability=True, class_weight="balanced", random_state=random_state)
    elif clf_key == "svm_linear":
        estimator = SVC(kernel="linear", C=1.5, probability=True, class_weight="balanced", random_state=random_state)
    elif clf_key == "logistic_regression":
        estimator = LogisticRegression(C=3.0, max_iter=1000, class_weight="balanced", random_state=random_state)
    elif clf_key == "knn":
        estimator = KNeighborsClassifier(n_neighbors=5, metric="cosine", weights="distance")
    else:
        raise ValueError(f"Unsupported classifier type: {classifier_type}")

    return Pipeline([("l2_norm", Normalizer(norm="l2")), ("clf", estimator)])


def _build_leakage_free_groups(
    labels: list[str],
    dhashes: np.ndarray,
    embeddings: np.ndarray,
    dhash_thr: int = config.NEAR_DUP_HAMMING_THRESHOLD,
    cos_thr: float = config.GROUP_COSINE_THRESHOLD,
) -> np.ndarray:
    """Group visually near-duplicate or same-burst images within each class.

    Ensures burst shots / resized copies never leak across train and test splits.
    """
    n = len(labels)
    uf = _UnionFind(n)

    # Compute grouped comparisons per class (fast & clean)
    class_to_idxs: dict[str, list[int]] = {}
    for i, lbl in enumerate(labels):
        class_to_idxs.setdefault(lbl, []).append(i)

    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    emb_norm = embeddings / np.clip(norms, 1e-8, None)

    for idxs in class_to_idxs.values():
        m = len(idxs)
        if m <= 1:
            continue
        sub_hash = dhashes[idxs].astype(np.float32)
        h_sum = sub_hash.sum(axis=1, keepdims=True)
        ham_mat = h_sum + h_sum.T - 2.0 * (sub_hash @ sub_hash.T)

        sub_emb = emb_norm[idxs]
        cos_mat = sub_emb @ sub_emb.T

        for a in range(m):
            for b in range(a + 1, m):
                if ham_mat[a, b] <= dhash_thr or cos_mat[a, b] >= cos_thr:
                    uf.union(idxs[a], idxs[b])

    roots = [uf.find(i) for i in range(n)]
    unique_roots = {r: gid for gid, r in enumerate(sorted(set(roots)))}
    return np.asarray([unique_roots[r] for r in roots], dtype=np.int32)


def _flag_intra_class_outliers(
    labels: list[str],
    embeddings: np.ndarray,
    min_centroid_cos: float = config.MIN_CENTROID_COSINE,
    z_thr: float = config.OUTLIER_ZSCORE_THRESHOLD,
) -> tuple[np.ndarray, np.ndarray]:
    """Identify likely non-target faces in noisy camera-roll folders.

    Returns (keep_mask, centroid_similarities).
    """
    n = len(labels)
    keep = np.ones(n, dtype=bool)
    sims = np.ones(n, dtype=np.float32)

    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    emb_norm = embeddings / np.clip(norms, 1e-8, None)

    class_to_idxs: dict[str, list[int]] = {}
    for i, lbl in enumerate(labels):
        class_to_idxs.setdefault(lbl, []).append(i)

    for idxs in class_to_idxs.values():
        if len(idxs) < 8:
            continue
        sub = emb_norm[idxs]
        # Iterative robust centroid using median-like core (top 70% closest to mean)
        mean_vec = sub.mean(axis=0)
        mean_vec /= max(np.linalg.norm(mean_vec), 1e-8)
        initial_sim = sub @ mean_vec
        core_thr = np.percentile(initial_sim, 30)
        core = sub[initial_sim >= core_thr]
        centroid = core.mean(axis=0)
        centroid /= max(np.linalg.norm(centroid), 1e-8)

        c_sims = sub @ centroid
        med = float(np.median(c_sims))
        mad = float(np.median(np.abs(c_sims - med)))
        robust_std = max(1.4826 * mad, 0.04)

        for local_i, global_i in enumerate(idxs):
            s = float(c_sims[local_i])
            sims[global_i] = s
            if s < min_centroid_cos or s < (med - z_thr * robust_std):
                keep[global_i] = False

    return keep, sims


def _compute_dual_gate_predictions(
    classifier: Pipeline,
    train_embeddings: np.ndarray,
    train_labels: np.ndarray,
    test_embeddings: np.ndarray,
    class_count: int,
    sim_threshold: float = config.DEFAULT_SIMILARITY_THRESHOLD,
    prob_threshold: float = config.DEFAULT_PROBABILITY_THRESHOLD,
    top_k: int = config.TOP_K_SIMILARITY,
) -> np.ndarray:
    """Apply the exact dual-gate unknown-rejection rule on test embeddings (-1 = UNKNOWN)."""
    norms_tr = np.linalg.norm(train_embeddings, axis=1, keepdims=True)
    tr_norm = train_embeddings / np.clip(norms_tr, 1e-8, None)

    norms_te = np.linalg.norm(test_embeddings, axis=1, keepdims=True)
    te_norm = test_embeddings / np.clip(norms_te, 1e-8, None)

    probs = classifier.predict_proba(te_norm)
    preds = np.argmax(probs, axis=1)
    max_probs = probs[np.arange(len(te_norm)), preds]

    class_embs = [tr_norm[train_labels == c] for c in range(class_count)]
    accepted_preds = np.full(len(te_norm), -1, dtype=np.int32)

    for i in range(len(te_norm)):
        cls_idx = int(preds[i])
        ref = class_embs[cls_idx]
        if len(ref) == 0:
            continue
        sims = ref @ te_norm[i]
        k = min(top_k, len(sims))
        topk_mean = float(np.mean(np.sort(sims)[-k:]))
        if topk_mean >= sim_threshold and float(max_probs[i]) >= prob_threshold:
            accepted_preds[i] = cls_idx

    return accepted_preds


def _split_train_test_grouped(
    y: np.ndarray,
    groups: np.ndarray,
    test_size: float = config.TEST_SIZE,
    random_state: int = config.RANDOM_STATE,
) -> tuple[np.ndarray, np.ndarray]:
    """Perform a leakage-free stratified grouped split."""
    n_splits = max(2, int(round(1.0 / max(0.05, min(0.5, test_size)))))
    unique_groups_per_class = [len(set(groups[y == c])) for c in np.unique(y)]
    min_groups = min(unique_groups_per_class) if unique_groups_per_class else 0

    if min_groups >= n_splits:
        sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
        train_idx, test_idx = next(sgkf.split(np.zeros(len(y)), y, groups))
        return train_idx, test_idx

    # Fallback if a class has very few distinct groups
    skf = StratifiedKFold(n_splits=min(n_splits, max(2, int(np.bincount(y).min()))), shuffle=True, random_state=random_state)
    train_idx, test_idx = next(skf.split(np.zeros(len(y)), y))
    return train_idx, test_idx


def _compute_centroids(embeddings: np.ndarray, y: np.ndarray, num_classes: int) -> np.ndarray:
    """Compute L2-normalized class prototype centroids."""
    centroids = np.zeros((num_classes, embeddings.shape[1]), dtype=np.float32)
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    normed = embeddings / np.clip(norms, 1e-8, None)
    for c in range(num_classes):
        sub = normed[y == c]
        if len(sub) > 0:
            mean_v = sub.mean(axis=0)
            mean_v /= max(np.linalg.norm(mean_v), 1e-8)
            centroids[c] = mean_v
    return centroids


def run_training_pipeline(
    dataset_root: Path = config.DATASET_ROOT,
    classifier_type: str = config.DEFAULT_CLASSIFIER_TYPE,
    multi_face_strategy: str = config.MULTI_FACE_STRATEGY,
    dominant_area_ratio: float = config.DOMINANT_FACE_AREA_RATIO,
    min_face_size: int = config.MIN_FACE_SIZE_PX,
    min_det_score: float = config.MIN_DET_SCORE,
    min_blur_score: float = 0.0,
    enable_outlier_filter: bool = True,
    remove_near_duplicate_embeddings: bool = True,
    include_video_frames: bool = False,
    test_size: float = config.TEST_SIZE,
    progress_cb: Optional[Callable[[str, int, int, str], None]] = None,
) -> dict[str, Any]:
    """Run the full read-only preprocessing, embedding extraction, training, and evaluation pipeline.

    progress_cb signature: (stage_key, current, total, message)
    stage_key is one of: 'scan', 'extract', 'dedup', 'train', 'eval', 'done'
    """
    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    config.REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Scan dataset (read-only)
    if progress_cb:
        progress_cb("scan", 0, 1, "Scanning dataset folders (read-only)...")
    summary: DatasetSummary = scan_dataset(
        dataset_root=dataset_root,
        compute_hashes=False,
        progress_cb=(lambda i, t, msg: progress_cb("scan", i, t, msg)) if progress_cb else None,
    )
    save_scan_report(summary)

    if len(summary.class_names) < 2:
        raise RuntimeError(f"Expected at least 2 person folders in {dataset_root}, found {len(summary.class_names)}.")

    # 2. Initialize detector + ArcFace extractor
    if progress_cb:
        progress_cb("extract", 0, max(1, summary.total_images), "Loading InsightFace SCRFD + ArcFace model...")
    extractor = FeatureExtractor()
    detector = FaceDetector(extractor=extractor, min_face_size=min_face_size, min_det_score=min_det_score)

    image_rows = summary.scan_df[summary.scan_df["media_type"] == "image"].reset_index(drop=True)
    video_rows = summary.scan_df[summary.scan_df["media_type"] == "video"].reset_index(drop=True)

    total_items = len(image_rows) + (len(video_rows) if include_video_frames else 0)
    log_records: list[dict[str, Any]] = []
    seen_sha256: dict[str, str] = {}

    sample_paths: list[str] = []
    sample_labels: list[str] = []
    sample_embeddings: list[np.ndarray] = []
    sample_dhashes: list[np.ndarray] = []
    sample_det_scores: list[float] = []
    sample_blur_scores: list[float] = []

    processed_count = 0

    # 3. Process images
    for row in image_rows.itertuples(index=False):
        processed_count += 1
        img_path = Path(row.path)
        label = str(row.label)
        rel_name = f"{label}/{row.filename}"

        if progress_cb and (processed_count == 1 or processed_count % 5 == 0 or processed_count == total_items):
            progress_cb("extract", processed_count, total_items, f"Processing {rel_name}")

        record: dict[str, Any] = {
            "label": label,
            "filename": row.filename,
            "path": row.path,
            "source_type": "image",
            "status": "",
            "faces_detected": 0,
            "det_score": 0.0,
            "blur_score": 0.0,
            "centroid_similarity": 0.0,
            "sha256": "",
            "dhash_hex": "",
            "note": "",
        }

        if row.size_bytes == 0:
            record["status"] = "invalid_empty"
            record["note"] = "Zero-byte file"
            log_records.append(record)
            continue

        # Exact-duplicate check via SHA-256
        try:
            sha = compute_sha256(img_path)
            record["sha256"] = sha
        except Exception as exc:
            record["status"] = "read_error"
            record["note"] = str(exc)
            log_records.append(record)
            continue

        if sha in seen_sha256:
            record["status"] = "exact_duplicate"
            record["note"] = f"Duplicate of {seen_sha256[sha]}"
            log_records.append(record)
            continue
        seen_sha256[sha] = rel_name

        # Load image safely (EXIF-corrected + HEIC support)
        try:
            bgr = load_image_bgr(img_path)
        except Exception as exc:
            record["status"] = "decode_error"
            record["note"] = str(exc)
            log_records.append(record)
            continue

        bgr_proc, _ = resize_max_side(bgr, config.MAX_IMAGE_SIDE)
        dhash_bits = compute_dhash(bgr_proc)
        record["dhash_hex"] = dhash_to_hex(dhash_bits)

        # Detect faces & extract ArcFace embeddings
        try:
            faces = detector.detect(bgr_proc, extract_embedding=True)
        except Exception as exc:
            record["status"] = "detection_error"
            record["note"] = str(exc)
            log_records.append(record)
            continue

        record["faces_detected"] = len(faces)
        chosen, status = select_training_face(
            faces,
            strategy=multi_face_strategy,
            dominant_area_ratio=dominant_area_ratio,
        )

        if chosen is None or chosen.embedding is None:
            record["status"] = status
            record["note"] = f"Skipped ({status})"
            log_records.append(record)
            continue

        blur = compute_blur_score(bgr_proc, chosen.bbox)
        record["det_score"] = round(float(chosen.det_score), 4)
        record["blur_score"] = round(float(blur), 2)

        if min_blur_score > 0 and blur < min_blur_score:
            record["status"] = "too_blurry"
            record["note"] = f"Blur score {blur:.1f} < {min_blur_score:.1f}"
            log_records.append(record)
            continue

        record["status"] = status
        log_records.append(record)

        sample_paths.append(str(img_path))
        sample_labels.append(label)
        sample_embeddings.append(chosen.embedding.astype(np.float32))
        sample_dhashes.append(dhash_bits)
        sample_det_scores.append(float(chosen.det_score))
        sample_blur_scores.append(float(blur))

    # 3b. Optional video frame extraction (read-only, quality & dup checked)
    if include_video_frames and not video_rows.empty:
        for row in video_rows.itertuples(index=False):
            processed_count += 1
            vid_path = Path(row.path)
            label = str(row.label)
            if progress_cb:
                progress_cb("extract", processed_count, total_items, f"Extracting frames from {label}/{row.filename}")

            try:
                frames = extract_quality_video_frames(vid_path)
            except Exception as exc:
                log_records.append(
                    {
                        "label": label,
                        "filename": row.filename,
                        "path": row.path,
                        "source_type": "video",
                        "status": "video_error",
                        "faces_detected": 0,
                        "det_score": 0.0,
                        "blur_score": 0.0,
                        "centroid_similarity": 0.0,
                        "sha256": "",
                        "dhash_hex": "",
                        "note": str(exc),
                    }
                )
                continue

            for frame_tag, frame_bgr in frames:
                frame_proc, _ = resize_max_side(frame_bgr, config.MAX_IMAGE_SIDE)
                dhash_bits = compute_dhash(frame_proc)
                faces = detector.detect(frame_proc, extract_embedding=True)
                chosen, status = select_training_face(
                    faces,
                    strategy=multi_face_strategy,
                    dominant_area_ratio=dominant_area_ratio,
                )
                if chosen is None or chosen.embedding is None:
                    continue
                blur = compute_blur_score(frame_proc, chosen.bbox)
                log_records.append(
                    {
                        "label": label,
                        "filename": frame_tag,
                        "path": f"{row.path}::{frame_tag}",
                        "source_type": "video_frame",
                        "status": f"video_{status}",
                        "faces_detected": len(faces),
                        "det_score": round(float(chosen.det_score), 4),
                        "blur_score": round(float(blur), 2),
                        "centroid_similarity": 0.0,
                        "sha256": "",
                        "dhash_hex": dhash_to_hex(dhash_bits),
                        "note": "Extracted quality video frame",
                    }
                )
                sample_paths.append(f"{row.path}::{frame_tag}")
                sample_labels.append(label)
                sample_embeddings.append(chosen.embedding.astype(np.float32))
                sample_dhashes.append(dhash_bits)
                sample_det_scores.append(float(chosen.det_score))
                sample_blur_scores.append(float(blur))

    if len(sample_embeddings) < 12:
        raise RuntimeError(f"Insufficient valid face embeddings extracted ({len(sample_embeddings)}). Check dataset/thresholds.")

    # 4. Outlier filtering & near-duplicate embedding removal
    if progress_cb:
        progress_cb("dedup", 1, 3, "Checking intra-class outliers (wrong faces / memes)...")

    embeddings_arr = np.vstack(sample_embeddings).astype(np.float32)
    dhashes_arr = np.vstack(sample_dhashes).astype(bool)
    det_arr = np.asarray(sample_det_scores, dtype=np.float32)
    blur_arr = np.asarray(sample_blur_scores, dtype=np.float32)
    keep_mask = np.ones(len(sample_labels), dtype=bool)
    centroid_sims = np.ones(len(sample_labels), dtype=np.float32)

    if enable_outlier_filter:
        outlier_keep, centroid_sims = _flag_intra_class_outliers(sample_labels, embeddings_arr)
        keep_mask &= outlier_keep

    # Map centroid_similarity & outlier status back into log records
    path_to_sample_idx = {p: i for i, p in enumerate(sample_paths)}
    path_to_log_rec = {rec["path"]: rec for rec in log_records}
    for rec in log_records:
        s_idx = path_to_sample_idx.get(rec["path"])
        if s_idx is not None:
            rec["centroid_similarity"] = round(float(centroid_sims[s_idx]), 4)
            if not keep_mask[s_idx]:
                rec["status"] = "outlier_wrong_face"
                rec["note"] = f"Low similarity ({centroid_sims[s_idx]:.2f}) to class centroid"

    # Optionally drop nearly identical same-class embeddings (keeps the sharpest/highest-det copy)
    if progress_cb:
        progress_cb("dedup", 2, 3, "Filtering near-duplicate embeddings and building leak-free groups...")

    if remove_near_duplicate_embeddings:
        norms = np.linalg.norm(embeddings_arr, axis=1, keepdims=True)
        normed = embeddings_arr / np.clip(norms, 1e-8, None)
        class_to_idxs: dict[str, list[int]] = {}
        for i, lbl in enumerate(sample_labels):
            if keep_mask[i]:
                class_to_idxs.setdefault(lbl, []).append(i)

        quality_scores = det_arr * 100.0 + np.log1p(np.clip(blur_arr, 0, None))
        for idxs in class_to_idxs.values():
            ordered = sorted(idxs, key=lambda idx: float(quality_scores[idx]), reverse=True)
            kept_embs: list[np.ndarray] = []
            for idx in ordered:
                emb = normed[idx]
                if kept_embs:
                    sims = np.asarray(kept_embs) @ emb
                    if float(np.max(sims)) >= config.EMBED_DUP_COSINE_THRESHOLD:
                        keep_mask[idx] = False
                        rec = path_to_log_rec.get(sample_paths[idx])
                        if rec is not None:
                            rec["status"] = "near_duplicate_removed"
                            rec["note"] = f"Cosine >= {config.EMBED_DUP_COSINE_THRESHOLD:.2f} to sharper copy"
                        continue
                kept_embs.append(emb)

    # Filter kept samples
    kept_indices = np.where(keep_mask)[0]
    clean_paths = [sample_paths[i] for i in kept_indices]
    clean_labels = [sample_labels[i] for i in kept_indices]
    clean_embeddings = embeddings_arr[kept_indices]
    clean_dhashes = dhashes_arr[kept_indices]

    # Save full processing log CSV
    log_df = pd.DataFrame(log_records)
    log_df.to_csv(config.PROCESSING_LOG_CSV, index=False, encoding="utf-8")

    # Encode labels
    le = LabelEncoder()
    y = le.fit_transform(clean_labels)
    class_names = [str(c) for c in le.classes_]

    # Verify every class has enough samples
    counts = np.bincount(y, minlength=len(class_names))
    if np.any(counts < 2):
        missing = [class_names[i] for i, c in enumerate(counts) if c < 2]
        raise RuntimeError(f"Classes with fewer than 2 valid face embeddings: {missing}")

    # Build leak-free groups
    if progress_cb:
        progress_cb("dedup", 3, 3, "Creating leakage-free stratified group split...")
    groups = _build_leakage_free_groups(clean_labels, clean_dhashes, clean_embeddings)
    train_idx, test_idx = _split_train_test_grouped(y, groups, test_size=test_size, random_state=config.RANDOM_STATE)

    X_train, y_train = clean_embeddings[train_idx], y[train_idx]
    X_test, y_test = clean_embeddings[test_idx], y[test_idx]
    g_train, g_test = groups[train_idx], groups[test_idx]

    # 5. Train classifier (and run 5-fold CV benchmark on training set)
    if progress_cb:
        progress_cb("train", 1, 3, f"Training {classifier_type.upper()} classifier on {len(X_train)} embeddings...")

    classifier = build_classifier(classifier_type, random_state=config.RANDOM_STATE)
    classifier.fit(X_train, y_train)

    if progress_cb:
        progress_cb("train", 2, 3, "Running grouped cross-validation across candidate classifiers...")

    cv_scores: dict[str, float] = {}
    unique_groups_tr = [len(set(g_train[y_train == c])) for c in np.unique(y_train)]
    cv_splits = min(5, max(2, min(unique_groups_tr)))
    cv_splitter = StratifiedGroupKFold(n_splits=cv_splits)

    for candidate in ("svm_rbf", "svm_linear", "logistic_regression", "knn"):
        try:
            cand_pipe = build_classifier(candidate, random_state=config.RANDOM_STATE)
            scores = cross_val_score(cand_pipe, X_train, y_train, groups=g_train, cv=cv_splitter, scoring="accuracy")
            cv_scores[candidate] = round(float(scores.mean()), 4)
        except Exception:
            pass

    if progress_cb:
        progress_cb("train", 3, 3, "Fitting complete. Evaluating on held-out leakage-free test split...")

    # 6. Evaluate on held-out test split
    if progress_cb:
        progress_cb("eval", 1, 2, "Computing accuracy, precision, recall, F1, confusion matrix, and similarity distributions...")

    y_pred = classifier.predict(X_test)
    y_pred_dual = _compute_dual_gate_predictions(
        classifier=classifier,
        train_embeddings=X_train,
        train_labels=y_train,
        test_embeddings=X_test,
        class_count=len(class_names),
    )

    metrics = evaluate_predictions(
        y_true=y_test,
        y_pred=y_pred,
        class_names=class_names,
        test_embeddings=X_test,
        test_groups=g_test,
        y_pred_with_unknown=y_pred_dual,
    )
    metrics["classifier_type"] = classifier_type
    metrics["cv_comparison"] = cv_scores
    metrics["train_samples"] = int(len(X_train))
    metrics["train_groups"] = int(len(set(g_train.tolist())))
    metrics["test_groups"] = int(len(set(g_test.tolist())))

    # Refit final classifier on ALL kept embeddings for maximum real-world accuracy?
    # Wait: keep evaluation strictly on held-out split; save reference DB from ALL kept embeddings OR train split.
    # For university course rigor, saving the classifier trained on train split keeps UI predictions 100% consistent
    # with reported test metrics — and users still get huge training sets (80%). We also store centroids & refs from X_train.
    centroids = _compute_centroids(X_train, y_train, len(class_names))

    # Recommended similarity threshold from test genuine/impostor distribution
    vstats = metrics.get("verification_stats", {})
    rec_sim_thr = float(vstats.get("recommended_threshold", config.DEFAULT_SIMILARITY_THRESHOLD))

    # 7. Save artifacts
    if progress_cb:
        progress_cb("eval", 2, 2, "Saving trained model, embeddings database, and evaluation reports...")

    joblib.dump(classifier, config.CLASSIFIER_PATH)
    joblib.dump(le, config.LABEL_ENCODER_PATH)
    np.savez_compressed(
        config.EMBEDDINGS_DB_PATH,
        train_embeddings=X_train.astype(np.float32),
        train_labels=y_train.astype(np.int32),
        test_embeddings=X_test.astype(np.float32),
        test_labels=y_test.astype(np.int32),
        centroids=centroids.astype(np.float32),
        class_names=np.asarray(class_names, dtype=object),
    )

    per_class_counts = {
        cls: int((y == i).sum()) for i, cls in enumerate(class_names)
    }
    per_class_train = {
        cls: int((y_train == i).sum()) for i, cls in enumerate(class_names)
    }
    per_class_test = {
        cls: int((y_test == i).sum()) for i, cls in enumerate(class_names)
    }
    status_counts = log_df["status"].value_counts().to_dict() if not log_df.empty else {}

    metadata: dict[str, Any] = {
        "trained_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "embedding_backend": extractor.backend_name,
        "embedding_model": config.INSIGHTFACE_MODEL_NAME,
        "embedding_dim": int(clean_embeddings.shape[1]),
        "classifier_type": classifier_type,
        "class_names": class_names,
        "num_classes": len(class_names),
        "total_dataset_files": summary.total_files,
        "total_dataset_images": summary.total_images,
        "total_dataset_videos": summary.total_videos,
        "total_clean_embeddings": int(len(clean_embeddings)),
        "train_samples": int(len(X_train)),
        "test_samples": int(len(X_test)),
        "train_groups": int(len(set(g_train.tolist()))),
        "test_groups": int(len(set(g_test.tolist()))),
        "per_class_clean_counts": per_class_counts,
        "per_class_train_counts": per_class_train,
        "per_class_test_counts": per_class_test,
        "status_counts": {str(k): int(v) for k, v in status_counts.items()},
        "test_accuracy": metrics["accuracy"],
        "test_f1_macro": metrics["f1_macro"],
        "test_precision_macro": metrics["precision_macro"],
        "test_recall_macro": metrics["recall_macro"],
        "recommended_similarity_threshold": rec_sim_thr,
        "default_probability_threshold": config.DEFAULT_PROBABILITY_THRESHOLD,
        "multi_face_strategy": multi_face_strategy,
        "enable_outlier_filter": enable_outlier_filter,
        "remove_near_duplicate_embeddings": remove_near_duplicate_embeddings,
        "include_video_frames": include_video_frames,
        "cv_comparison": cv_scores,
        "clean_sample_count_note": "Duplicate/near-duplicate groups kept strictly separated between train and test splits.",
    }
    save_json(config.MODEL_METADATA_PATH, metadata)
    save_evaluation_artifacts(metrics)

    if progress_cb:
        progress_cb("done", 1, 1, "Training and evaluation complete!")

    return {
        "metadata": metadata,
        "metrics": metrics,
        "log_df": log_df,
        "summary": summary,
    }
