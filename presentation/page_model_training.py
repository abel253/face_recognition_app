"""PAGE 5: Model Training Dashboard — real 8-stage progress, cancellation-safe, fast cache re-train."""

from __future__ import annotations

import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

APP_DIR = Path(__file__).resolve().parent.parent
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

import config
from application.container import (
    create_dashboard_use_case,
    create_fast_retrain_use_case,
    create_feature_extractor,
    create_model_repository,
    create_training_use_case,
)
from application.use_cases import TrainingCancelledError
from domain.entities import PipelineState
from presentation.components import render_bottom_status_bar, render_hero
from presentation.state import (
    add_error,
    set_model_updated,
    set_pipeline_state,
)


def render_page() -> None:
    theme = st.session_state.get("ui_theme", "dark")
    dark = theme == "dark"

    render_hero(
        badge="Pipeline State Machine · Calibrated Classifier Head",
        title="Model Training Dashboard",
        subtitle=(
            "Frozen pretrained <b>InsightFace ArcFace (512-D)</b> feature extractor + locally trained "
            "<b>Scikit-Learn</b> classifier head with leakage-free 3-way <b>Train / Val / Test</b> splitting."
        ),
    )

    repo = create_model_repository()
    if repo.exists():
        meta = repo.load_metadata()
        if meta:
            st.success(
                f"Active model: **`{meta.model_version}`** · **{meta.num_classes} identities** ({', '.join(meta.class_names)}) · "
                f"Classifier: `{meta.classifier_type}` · Closed-set Acc: **{meta.test_accuracy * 100:.2f}%** · "
                f"Open-set Unknown Rej: **{meta.open_set_unknown_rejection_rate * 100:.2f}%**"
            )

    has_cached_embeddings = config.EMBEDDINGS_DB_PATH.exists()

    with st.form("train_form"):
        st.markdown("### Training Configuration")
        c1, c2, c3 = st.columns(3)
        with c1:
            clf_type = st.selectbox("Classifier Algorithm", ["svm_rbf", "svm_linear", "logistic_regression", "knn"], index=0)
            multi_face = st.selectbox("Multi-Face Policy", ["largest_dominant", "skip"], index=0)
        with c2:
            min_det = st.slider("Min Detection Confidence", 0.35, 0.85, float(config.MIN_DET_SCORE), 0.05)
            test_size = st.slider("Test Split Ratio", 0.15, 0.30, float(config.TEST_SIZE), 0.05)
        with c3:
            outlier_filter = st.checkbox("Filter intra-class outliers", value=True)
            dedup_emb = st.checkbox("Remove near-duplicate embeddings", value=True)
            include_videos = st.checkbox("Include quality frames from MP4 videos", value=False)

        mode = st.radio(
            "Execution Mode",
            options=(
                ["Full End-to-End Pipeline (scan → detect → align → extract → train → eval)", "Fast Classifier Retrain (reuse extracted ArcFace embeddings)"]
                if has_cached_embeddings
                else ["Full End-to-End Pipeline (scan → detect → align → extract → train → eval)"]
            ),
            index=1 if has_cached_embeddings else 0,
            help="Use Full End-to-End whenever dataset photos or folders change. Fast Retrain takes ~3s to test classifier algorithms.",
        )
        b1, b2 = st.columns([0.75, 0.25])
        start_btn = b1.form_submit_button("🚀 Start Real Training", type="primary", width="stretch")
        cancel_btn = b2.form_submit_button("⛔ Cancel", width="stretch")

    if cancel_btn:
        st.session_state["training_cancel_requested"] = True
        set_pipeline_state(PipelineState.CANCELLED, 0.0, "Cancellation requested by user.")
        st.warning("Training state set to **CANCELLED**.")

    if start_btn:
        st.session_state["training_cancel_requested"] = False
        st.markdown("### Live Training Status")
        stage_text = st.empty()
        main_bar = st.progress(0.0, text="Initializing pipeline...")
        metrics_row = st.empty()
        t0 = time.time()

        stage_ranges = {
            PipelineState.SCANNING: (0.00, 0.08),
            PipelineState.PREPROCESSING: (0.08, 0.16),
            PipelineState.EXTRACTING_FEATURES: (0.16, 0.78),
            PipelineState.TRAINING: (0.78, 0.90),
            PipelineState.EVALUATING: (0.90, 0.98),
            PipelineState.COMPLETED: (1.00, 1.00),
        }

        def _on_state(state: PipelineState, cur: int, tot: int, msg: str) -> None:
            lo, hi = stage_ranges.get(state, (0.0, 1.0))
            frac = lo + (hi - lo) * min(1.0, max(0.0, cur / max(1, tot)))
            set_pipeline_state(state, frac, msg)
            elapsed = time.time() - t0
            rem = max(0, tot - cur)
            main_bar.progress(frac, text=f"[{state.value}] {msg}")
            stage_text.markdown(
                f"**Stage:** `{state.value}` · **Processed:** `{cur}/{tot}` · **Remaining:** `{rem}` · **Elapsed:** `{elapsed:.1f}s`"
            )

        def _is_cancelled() -> bool:
            return bool(st.session_state.get("training_cancel_requested", False))

        try:
            if mode.startswith("Fast Classifier Retrain"):
                dash = create_dashboard_use_case().execute(force_rescan=False)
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
                result = uc.train_from_embeddings(
                    embeddings=all_e,
                    labels_str=all_l,
                    groups=all_g,
                    paths=all_p,
                    logs=logs,
                    stats=stats,
                    classifier_type=clf_type,
                    multi_face_strategy=multi_face,
                    enable_outlier_filter=outlier_filter,
                    remove_near_duplicate_embeddings=dedup_emb,
                    include_video_frames=include_videos,
                    test_size=test_size,
                    state_cb=_on_state,
                    cancel_check=_is_cancelled,
                )
            else:
                uc = create_training_use_case(feature_extractor=create_feature_extractor())
                result = uc.execute(
                    classifier_type=clf_type,
                    multi_face_strategy=multi_face,
                    min_det_score=min_det,
                    enable_outlier_filter=outlier_filter,
                    remove_near_duplicate_embeddings=dedup_emb,
                    include_video_frames=include_videos,
                    test_size=test_size,
                    state_cb=_on_state,
                    cancel_check=_is_cancelled,
                )

            set_model_updated(result.metadata)
            st.session_state["evaluation_results"] = result.evaluation_metrics
            st.success(
                f"🎉 Training COMPLETED in **{result.elapsed_seconds:.1f}s** — "
                f"Version `{result.metadata.model_version}` saved for **{result.metadata.num_classes} identities**!"
            )
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Closed-Set Accuracy", f"{result.metadata.test_accuracy * 100:.2f}%")
            m2.metric("Macro F1-Score", f"{result.metadata.test_f1_macro * 100:.2f}%")
            m3.metric("Open-Set Unknown Rej.", f"{result.metadata.open_set_unknown_rejection_rate * 100:.2f}%")
            m4.metric("Recommended Thr", f"{result.metadata.recommended_similarity_threshold:.2f}")

            cv = result.evaluation_metrics.get("cv_comparison", {})
            if cv:
                fig, ax = plt.subplots(figsize=(6.8, 3.3))
                bg = "#0F172A" if dark else "#FFFFFF"
                fg = "#F1F5F9" if dark else "#0F172A"
                fig.patch.set_facecolor(bg)
                ax.set_facecolor(bg)
                names, vals = list(cv.keys()), [v * 100 for v in cv.values()]
                bars = ax.bar(names, vals, color=["#3B82F6", "#8B5CF6", "#06B6D4", "#22C55E"][: len(names)], width=0.52)
                for b, v in zip(bars, vals):
                    ax.text(b.get_x() + b.get_width() / 2, v + 0.5, f"{v:.2f}%", ha="center", color=fg, fontweight="bold")
                ax.set_ylim(max(0, min(vals) - 8), min(102, max(vals) + 4))
                ax.set_ylabel("Grouped CV Acc (%)", color=fg)
                ax.tick_params(colors=fg)
                ax.grid(axis="y", alpha=0.22)
                fig.tight_layout()
                st.pyplot(fig, width="stretch")
                plt.close(fig)

        except TrainingCancelledError as exc:
            set_pipeline_state(PipelineState.CANCELLED, 0.0, str(exc))
            st.warning(str(exc))
        except Exception as exc:
            set_pipeline_state(PipelineState.FAILED, 0.0, str(exc))
            add_error(str(exc))
            st.error(f"Training FAILED: {exc}")

    # Training history table
    history = repo.load_training_history()
    if history:
        st.markdown("### Training Version History")
        st.dataframe(pd.DataFrame(history)[::-1], hide_index=True, use_container_width=True)

    render_bottom_status_bar()
