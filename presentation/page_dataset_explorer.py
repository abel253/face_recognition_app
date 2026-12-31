"""PAGE 4: Dataset Explorer — strictly read-only inspection, issue log, and preview."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import streamlit as st

APP_DIR = Path(__file__).resolve().parent.parent
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

import config
from application.container import create_dashboard_use_case, create_dataset_repository, create_scan_use_case
from infrastructure.image_codec import load_image_rgb
from presentation.components import render_bottom_status_bar, render_hero, render_kpi_card
from presentation.theme import format_bytes


def render_page() -> None:

    render_hero(
        badge="Read-Only Dataset Discovery",
        title="Dataset Explorer",
        subtitle=f"Dynamically inspecting identity folders inside <code>{config.DATASET_ROOT}</code>. Original files are never deleted, moved, renamed, or modified.",
    )

    c_btn, _ = st.columns([0.32, 0.68])
    with c_btn:
        if st.button("🔄 Refresh / Rescan Folders", type="primary", width="stretch"):
            prog = st.progress(0.0, text="Scanning folders...")
            create_scan_use_case().execute(
                compute_hashes=False,
                persist=True,
                progress_cb=lambda i, t, m: prog.progress(min(1.0, i / max(1, t)), text=m),
            )
            prog.progress(1.0, text="Dataset scan updated ✓")
            st.cache_data.clear()

    snap = create_dashboard_use_case().execute(force_rescan=False)
    stats = snap["dataset_statistics"]
    logs = snap["processing_logs"]

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_kpi_card("Registered Identities", str(stats.num_identities), "Auto-discovered folders")
    with k2:
        render_kpi_card("Total Image Files", f"{stats.total_images:,}", f"{stats.total_videos} video(s)")
    with k3:
        render_kpi_card("Valid Face Images", f"{stats.valid_face_images:,}", f"Success rate: {stats.processing_success_rate:.1f}%")
    with k4:
        render_kpi_card("Dataset Size", format_bytes(stats.total_size_bytes), f"{stats.duplicate_images} duplicates flagged")

    st.markdown("### Identity Folder Inventory")
    if stats.per_identity_records:
        df_id = pd.DataFrame(stats.per_identity_records)
        df_id.columns = ["Identity", "Total Files", "Images", "Videos", "Unsupported", "Size (MB)", "Formats"]
        st.dataframe(df_id, hide_index=True, width="stretch")

        st.download_button(
            "⬇️ Download Dataset Summary CSV",
            data=df_id.to_csv(index=False).encode("utf-8"),
            file_name="dataset_summary.csv",
            mime="text/csv",
        )

    st.markdown("### Processing Quality & Issue Inspector")
    if logs:
        log_df = pd.DataFrame(logs)
        f1, f2 = st.columns(2)
        sel_person = f1.selectbox("Filter by identity", ["All"] + stats.identity_names)
        statuses = sorted(log_df["status"].astype(str).unique().tolist())
        sel_status = f2.selectbox("Filter by status", ["Issues Only (non-ok)", "All"] + statuses)

        view = log_df.copy()
        if sel_person != "All":
            view = view[view["label"].astype(str) == sel_person]
        if sel_status == "Issues Only (non-ok)":
            view = view[~view["status"].astype(str).str.startswith("ok_")]
        elif sel_status != "All":
            view = view[view["status"].astype(str) == sel_status]

        st.dataframe(
            view[["label", "filename", "status", "faces_detected", "det_score", "blur_score", "centroid_similarity", "note"]],
            hide_index=True,
            width="stretch",
            height=320,
        )
        st.download_button(
            "⬇️ Download Full Processing Log CSV",
            data=log_df.to_csv(index=False).encode("utf-8"),
            file_name="processing_log.csv",
            mime="text/csv",
        )
    else:
        st.info("No processing log found yet. Run **Model Training** to inspect face detection, duplicates, and outliers.")

    st.markdown("### Read-Only Sample Preview")
    if stats.identity_names and stats.scan_records:
        p_name = st.selectbox("Select identity to preview", stats.identity_names)
        samples = [r for r in stats.scan_records if r.get("label") == p_name and r.get("media_type") == "image"][:6]
        cols = st.columns(min(6, max(1, len(samples))))
        for col, row in zip(cols, samples):
            with col:
                try:
                    st.image(load_image_rgb(row["path"]), caption=str(row["filename"])[:20], width="stretch")
                except Exception as exc:
                    st.error(f"Decode error: {exc}")

    render_bottom_status_bar()
