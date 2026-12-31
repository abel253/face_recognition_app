"""PAGE 6: Model Analytics — rich real-data visualizations for dataset & model distributions."""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

APP_DIR = Path(__file__).resolve().parent.parent
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

from application.container import create_dashboard_use_case
from presentation.components import render_bottom_status_bar, render_hero, render_kpi_card


def render_page() -> None:
    theme = st.session_state.get("ui_theme", "dark")
    dark = theme == "dark"
    bg = "#0F172A" if dark else "#FFFFFF"
    fg = "#F1F5F9" if dark else "#0F172A"

    render_hero(
        badge="100% Calculated From Real Dataset & Logs",
        title="Model & Dataset Analytics",
        subtitle="Interactive visual breakdown of identity counts, file formats, face detection success, duplicates, outliers, and train/test distribution.",
    )

    snap = create_dashboard_use_case().execute(force_rescan=False)
    stats = snap["dataset_statistics"]
    meta = snap["model_metadata"]
    logs = snap["processing_logs"]

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_kpi_card("Registered Identities", str(stats.num_identities), "Dynamically detected")
    with k2:
        render_kpi_card("Valid Face Images", f"{stats.valid_face_images:,}", f"Out of {stats.total_images:,} images")
    with k3:
        render_kpi_card("Processing Success", f"{stats.processing_success_rate:.1f}%", f"{stats.no_face_images} no-face · {stats.invalid_images} invalid")
    with k4:
        render_kpi_card("Duplicates / Outliers", f"{stats.duplicate_images} / {stats.outlier_images}", f"{stats.multi_face_images} multi-face photos")

    st.markdown("---")
    r1c1, r1c2 = st.columns(2)

    # 1. Dataset distribution bar chart
    with r1c1:
        st.markdown("#### Dataset Distribution by Identity")
        if stats.per_identity_records:
            df_id = pd.DataFrame(stats.per_identity_records)
            fig, ax = plt.subplots(figsize=(6.8, 4.0))
            fig.patch.set_facecolor(bg)
            ax.set_facecolor(bg)
            colors = ["#3B82F6", "#8B5CF6", "#06B6D4", "#22C55E", "#F59E0B", "#EC4899", "#6366F1"]
            bars = ax.bar(df_id["label"], df_id["images"], color=[colors[i % len(colors)] for i in range(len(df_id))])
            for b, v in zip(bars, df_id["images"]):
                ax.text(b.get_x() + b.get_width() / 2, v + df_id["images"].max() * 0.025, str(v), ha="center", color=fg, fontweight="bold", fontsize=9)
            ax.set_ylabel("Images", color=fg)
            ax.tick_params(colors=fg)
            ax.grid(axis="y", alpha=0.22)
            ax.set_ylim(0, df_id["images"].max() * 1.18)
            for sp in ax.spines.values():
                sp.set_color("#334155" if dark else "#CBD5E1")
            fig.tight_layout()
            st.pyplot(fig, width="stretch")
            plt.close(fig)

    # 2. Image format pie chart
    with r1c2:
        st.markdown("#### File Format Distribution")
        if stats.format_counts:
            fig, ax = plt.subplots(figsize=(6.8, 4.0))
            fig.patch.set_facecolor(bg)
            ax.set_facecolor(bg)
            labels = list(stats.format_counts.keys())
            sizes = list(stats.format_counts.values())
            pie_colors = ["#3B82F6", "#8B5CF6", "#06B6D4", "#22C55E", "#F59E0B"]
            wedges, texts = ax.pie(sizes, startangle=140, colors=pie_colors[: len(sizes)], wedgeprops={"edgecolor": bg, "linewidth": 1.5})
            ax.legend(wedges, [f"{l}: {s} ({s/sum(sizes)*100:.1f}%)" for l, s in zip(labels, sizes)], loc="center left", bbox_to_anchor=(0.95, 0.5), facecolor=bg, edgecolor="#334155" if dark else "#CBD5E1", labelcolor=fg)
            ax.set_title("Supported Media Formats", color=fg, fontweight="bold")
            fig.tight_layout()
            st.pyplot(fig, width="stretch")
            plt.close(fig)

    r2c1, r2c2 = st.columns(2)

    # 3. Face detection & cleaning outcome chart
    with r2c1:
        st.markdown("#### Face Detection & Cleaning Breakdown")
        if logs:
            sc = pd.DataFrame(logs)["status"].value_counts()
            fig, ax = plt.subplots(figsize=(6.8, 4.0))
            fig.patch.set_facecolor(bg)
            ax.set_facecolor(bg)
            yl = sc.index.tolist()[::-1]
            xv = sc.values.tolist()[::-1]
            cols = ["#22C55E" if s.startswith("ok_") else ("#F59E0B" if "dup" in s or "multi" in s else "#F97316") for s in yl]
            ax.barh(yl, xv, color=cols)
            for i, v in enumerate(xv):
                ax.text(v + max(xv) * 0.015, i, str(v), va="center", color=fg, fontweight="bold", fontsize=9)
            ax.set_xlim(0, max(xv) * 1.18)
            ax.tick_params(colors=fg, labelsize=9)
            ax.grid(axis="x", alpha=0.22)
            for sp in ax.spines.values():
                sp.set_color("#334155" if dark else "#CBD5E1")
            fig.tight_layout()
            st.pyplot(fig, width="stretch")
            plt.close(fig)
        else:
            st.info("Run training to generate face detection outcome stats.")

    # 4. Training vs Testing distribution
    with r2c2:
        st.markdown("#### Training vs Testing Split (Leakage-Free)")
        if meta and meta.per_class_train_counts:
            cnames = meta.class_names
            tr_vals = [meta.per_class_train_counts.get(c, 0) for c in cnames]
            te_vals = [meta.per_class_test_counts.get(c, 0) for c in cnames]
            x = range(len(cnames))
            fig, ax = plt.subplots(figsize=(6.8, 4.0))
            fig.patch.set_facecolor(bg)
            ax.set_facecolor(bg)
            ax.bar(x, tr_vals, label="Train Embeddings", color="#3B82F6")
            ax.bar(x, te_vals, bottom=tr_vals, label="Test Embeddings (Held-Out)", color="#06B6D4")
            ax.set_xticks(list(x))
            ax.set_xticklabels(cnames, rotation=20, ha="right")
            ax.set_ylabel("Clean Embeddings", color=fg)
            ax.tick_params(colors=fg)
            ax.grid(axis="y", alpha=0.22)
            for sp in ax.spines.values():
                sp.set_color("#334155" if dark else "#CBD5E1")
            leg = ax.legend(facecolor=bg, edgecolor="#334155" if dark else "#CBD5E1")
            for t in leg.get_texts():
                t.set_color(fg)
            fig.tight_layout()
            st.pyplot(fig, width="stretch")
            plt.close(fig)
        else:
            st.info("Run training to view the train/test split distribution.")

    render_bottom_status_bar()
