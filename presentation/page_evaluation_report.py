"""PAGE 7: Evaluation Report — closed-set vs open-set FAR/FRR/EER/LORO metrics + PDF/CSV/PNG exports."""

from __future__ import annotations

import json
import sys
from io import BytesIO
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

APP_DIR = Path(__file__).resolve().parent.parent
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

import config
from application.container import create_model_repository
from infrastructure.reporting import (
    generate_pdf_report,
    plot_confusion_matrix,
    plot_far_frr_curve,
    plot_similarity_distribution,
)
from presentation.components import render_bottom_status_bar, render_hero, render_kpi_card
from presentation.theme import navigate_to_page


def render_page() -> None:
    theme = st.session_state.get("ui_theme", "dark")
    dark = theme == "dark"

    render_hero(
        badge="Closed-Set & Open-Set Verification Research Report",
        title="Model Evaluation Report",
        subtitle=(
            "Clearly distinguishes <b>closed-set classification accuracy</b> (choosing among registered people) "
            "from <b>open-set face verification performance</b> (FAR, FRR, EER, coverage & Leave-One-Identity-Out unknown rejection)."
        ),
    )

    repo = create_model_repository()
    metrics = repo.load_evaluation_metrics()
    meta = repo.load_metadata()

    if not metrics or not meta:
        st.warning("No evaluation report found yet. Run **Model Training** first.")
        st.button("Go to Model Training", on_click=navigate_to_page, args=("model_training",))
        st.stop()

    vstats = metrics.get("verification_stats", {})
    os_m = metrics.get("open_set_metrics", {})
    val_m = metrics.get("validation_metrics", {})
    tt_m = metrics.get("three_tier_test_summary", {})

    if val_m:
        st.markdown("### 0. Validation-Set Threshold Calibration (Independent of Test Set)")
        v1, v2, v3, v4 = st.columns(4)
        with v1:
            render_kpi_card("Validation Samples", str(val_m.get("val_samples", 0)), "Group-disjoint held-out fold")
        with v2:
            render_kpi_card("Val EER / Thr", f"{val_m.get('val_eer', 0)*100:.2f}%", f"Optimal EER thr: {val_m.get('val_eer_threshold', 0):.2f}")
        with v3:
            render_kpi_card("Val Genuine Med", f"{val_m.get('val_genuine_median', 0)*100:.1f}%", f"Min {val_m.get('val_genuine_min', 0)*100:.1f}% · Max {val_m.get('val_genuine_max', 0)*100:.1f}%")
        with v4:
            render_kpi_card("Val Impostor Max", f"{val_m.get('val_impostor_max', 0)*100:.1f}%", f"Recommended thr: {val_m.get('val_recommended_threshold', 0)*100:.0f}%")

    if tt_m:
        st.markdown("### 0b. Requested 3-Tier Operating Bands on Untouched Test Set (75% / 50%)")
        gt = max(1, int(tt_m.get("genuine_total", 1)))
        it = max(1, int(tt_m.get("impostor_total", 1)))
        t1, t2, t3, t4 = st.columns(4)
        with t1:
            render_kpi_card("GROUP 1 MEMBER (>=75%)", f"{tt_m['genuine_member_count']}/{gt}", f"{tt_m['genuine_member_count']/gt*100:.2f}% of genuine test photos", value_color="#22C55E")
        with t2:
            render_kpi_card("NEAR MATCH (50–74.99%)", f"{tt_m['genuine_near_count']}/{gt}", f"{tt_m['genuine_near_count']/gt*100:.2f}% genuine borderline", value_color="#F59E0B")
        with t3:
            render_kpi_card("False Reject (<50%)", f"{tt_m['genuine_rejected_count']}/{gt}", f"FRR: {tt_m['genuine_rejected_count']/gt*100:.2f}%", value_color="#EF4444")
        with t4:
            render_kpi_card("LORO Impostor FA (>=75%)", f"{tt_m['impostor_false_accept_member']}/{it}", f"FAR: {tt_m['impostor_false_accept_member']/it*100:.2f}% (internal LORO)", value_color="#38BDF8")

    st.markdown("### 1. Closed-Set Classification Performance (Leakage-Free Held-Out Test Split)")
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_kpi_card("Accuracy", f"{metrics['accuracy'] * 100:.2f}%", f"{metrics['test_samples']} test faces · {meta.num_classes} identities")
    with c2:
        render_kpi_card("Precision (Macro)", f"{metrics['precision_macro'] * 100:.2f}%", f"Weighted: {metrics.get('precision_weighted', 0) * 100:.2f}%")
    with c3:
        render_kpi_card("Recall (Macro)", f"{metrics['recall_macro'] * 100:.2f}%", f"Weighted: {metrics.get('recall_weighted', 0) * 100:.2f}%")
    with c4:
        render_kpi_card("F1-Score (Macro)", f"{metrics['f1_macro'] * 100:.2f}%", f"Weighted: {metrics.get('f1_weighted', 0) * 100:.2f}%")

    st.markdown("### 2. Open-Set Face Recognition & Unknown Rejection (LORO Benchmark)")
    o1, o2, o3, o4 = st.columns(4)
    with o1:
        render_kpi_card("Unknown Rejection Rate", f"{os_m.get('unknown_rejection_rate', 0) * 100:.2f}%", f"{os_m.get('unknown_rejected_count', 0)}/{os_m.get('loro_queries', 0)} LORO queries")
    with o2:
        render_kpi_card("FAR (LORO) / Pairwise", f"{os_m.get('false_accept_rate_loro', 0) * 100:.2f}%", f"Pairwise @thr: {vstats.get('far_at_threshold', 0) * 100:.3f}%")
    with o3:
        render_kpi_card("FRR / Coverage", f"{os_m.get('false_reject_rate', 0) * 100:.2f}%", f"Coverage: {os_m.get('recognition_coverage', 0) * 100:.2f}%")
    with o4:
        render_kpi_card("Pairwise EER", f"{vstats.get('eer', 0) * 100:.3f}%", f"EER thr {vstats.get('eer_threshold', '—')} · Rec thr {meta.recommended_similarity_threshold:.2f}")

    st.markdown("---")
    cm_col, sim_col = st.columns(2)
    with cm_col:
        st.subheader(f"Confusion Matrix ({meta.num_classes} Identities)")
        norm_on = st.toggle("Normalize rows (Recall %)", value=False)
        fig_cm = plot_confusion_matrix(metrics["confusion_matrix"], metrics["class_names"], normalize=norm_on, dark_mode=dark)
        st.pyplot(fig_cm, width="stretch")
        cm_buf = BytesIO()
        fig_cm.savefig(cm_buf, format="png", dpi=150, bbox_inches="tight")
        plt.close(fig_cm)

    with sim_col:
        st.subheader("Genuine vs Impostor Cosine Similarity")
        active_thr = st.slider("Inspect Threshold", 0.15, 0.80, float(meta.recommended_similarity_threshold), 0.01)
        if vstats:
            fig_sim = plot_similarity_distribution(vstats, active_threshold=active_thr, dark_mode=dark)
            st.pyplot(fig_sim, width="stretch")
            plt.close(fig_sim)
            st.caption(
                f"Genuine mean: **{vstats['genuine_mean']:.4f}** (±{vstats['genuine_std']:.4f}) over {vstats['genuine_count']:,} pairs · "
                f"Impostor mean: **{vstats['impostor_mean']:.4f}** (±{vstats['impostor_std']:.4f}) over {vstats['impostor_count']:,} pairs"
            )

    if vstats and vstats.get("threshold_grid"):
        st.subheader("Open-Set FAR vs FRR Operating Curve")
        fig_far = plot_far_frr_curve(vstats, active_threshold=active_thr, dark_mode=dark)
        st.pyplot(fig_far, width="stretch")
        plt.close(fig_far)

    st.markdown("---")
    st.subheader("Per-Identity Classification Report & LORO Unknown Rejection")
    rep_df = pd.DataFrame(metrics.get("classification_report", {})).T.round(4)
    st.dataframe(rep_df, width="stretch")

    if os_m.get("per_identity_loro"):
        loro_rows = [{"Identity": k, **v} for k, v in os_m["per_identity_loro"].items()]
        st.dataframe(pd.DataFrame(loro_rows), hide_index=True, width="stretch")

    st.markdown("### Downloadable Research Artifacts")
    d1, d2, d3, d4 = st.columns(4)
    with d1:
        pdf_bytes = config.EVALUATION_PDF_PATH.read_bytes() if config.EVALUATION_PDF_PATH.exists() else generate_pdf_report(meta.to_dict(), metrics)
        st.download_button("📄 Evaluation Report (PDF)", data=pdf_bytes, file_name="evaluation_report.pdf", mime="application/pdf", width="stretch")
    with d2:
        st.download_button("📊 Classification Report (CSV)", data=rep_df.to_csv().encode("utf-8"), file_name="classification_report.csv", mime="text/csv", width="stretch")
    with d3:
        st.download_button("🖼️ Confusion Matrix (PNG)", data=cm_buf.getvalue(), file_name="confusion_matrix.png", mime="image/png", width="stretch")
    with d4:
        st.download_button("🧾 Training Summary (JSON)", data=json.dumps(meta.to_dict(), indent=2), file_name="training_summary.json", mime="application/json", width="stretch")

    st.info(
        "ℹ️ **Scientific Note:** ArcFace (`buffalo_l` / `w600k_r50`) is used as a **frozen pretrained feature extractor** "
        "— it is not retrained from scratch. Local training fits the Scikit-Learn classifier head, per-student centroids, "
        "and validation-set thresholds. LORO simulates non-members using the other registered students; for real-world "
        "FAR measurement, also test with a separate folder of non-member faces outside Group 1."
    )
    render_bottom_status_bar()
