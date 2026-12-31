"""PAGE 1: Overview Dashboard (Presentation Layer — Clean Architecture)."""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

APP_DIR = Path(__file__).resolve().parent
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

import config
from application.container import create_dashboard_use_case, create_model_repository
from presentation.components import render_hero, render_kpi_card
from presentation.theme import format_bytes, render_app_shell

st.set_page_config(page_title="Overview | FaceID AI", page_icon="🪪", layout="wide", initial_sidebar_state="expanded")
theme = render_app_shell()
dark = theme == "dark"


@st.cache_data(ttl=60, show_spinner=False)
def _load_dashboard_snapshot() -> dict:
    return create_dashboard_use_case().execute(force_rescan=False)


snap = _load_dashboard_snapshot()
stats = snap["dataset_statistics"]
is_trained: bool = snap["model_available"]
meta = snap["model_metadata"]
metrics = snap["evaluation_metrics"] or {}
os_m = metrics.get("open_set_metrics", {})

st.session_state["dataset_loaded"] = stats.total_files > 0
st.session_state["dataset_statistics"] = stats

render_hero(
    badge="Clean Architecture · Open-Set Face Recognition",
    title="AI-Based Face Recognition System",
    subtitle=(
        f"Recognizing <b>{stats.num_identities} registered identities</b> dynamically discovered from local folders "
        "using <b>InsightFace ArcFace (512-D)</b> embeddings, calibrated <b>SVM</b> classification, and "
        "open-set <b>UNKNOWN PERSON</b> rejection."
    ),
)

# 4 Summary KPI Cards (100% dynamic!)
k1, k2, k3, k4 = st.columns(4)
with k1:
    render_kpi_card(
        "Registered People",
        str(stats.num_identities),
        ", ".join(stats.identity_names) if stats.identity_names else "No folders found",
    )
with k2:
    render_kpi_card(
        "Dataset Files",
        f"{stats.total_files:,}",
        f"{stats.total_images:,} images · {stats.total_videos} video(s) · {format_bytes(stats.total_size_bytes)}",
    )
with k3:
    status_txt = "Ready" if is_trained else "Untrained"
    status_col = "#22C55E" if is_trained else "#F97316"
    foot = f"{meta.classifier_type.upper()} · {meta.total_clean_embeddings} clean faces" if meta else "Run Model Training"
    render_kpi_card("Model Status", status_txt, foot, value_color=status_col)
with k4:
    trained_date = meta.trained_at.split(" ")[0] if (meta and meta.trained_at) else "—"
    ver_foot = f"Version {meta.model_version}" if meta else "Not trained yet"
    render_kpi_card("Last Training Date", trained_date, ver_foot)

# Identity chips
if stats.identity_names:
    chips_html = "".join(f'<span class="chip">👤 {name}</span>' for name in stats.identity_names)
    st.markdown(f"<div style='margin:0.8rem 0 1.2rem 0;'>{chips_html}</div>", unsafe_allow_html=True)

# Quick Action Buttons
st.markdown("### Quick Actions")
q1, q2, q3, q4 = st.columns(4)
with q1:
    st.page_link("pages/1_Face_Recognition.py", label="🖼️ Face Recognition", width="stretch")
with q2:
    st.page_link("pages/2_Live_Camera.py", label="📷 Live Camera", width="stretch")
with q3:
    st.page_link("pages/4_Model_Training.py", label="🧠 Model Training", width="stretch")
with q4:
    st.page_link("pages/6_Evaluation_Report.py", label="📊 Evaluation Report", width="stretch")

st.markdown("---")
left, right = st.columns([1.35, 1.0])

with left:
    st.markdown("#### Dataset Distribution by Registered Identity")
    if stats.per_identity_records:
        df_id = pd.DataFrame(stats.per_identity_records)
        fig, ax = plt.subplots(figsize=(7.2, 3.9))
        bg = "#0F172A" if dark else "#FFFFFF"
        fg = "#F1F5F9" if dark else "#0F172A"
        fig.patch.set_facecolor(bg)
        ax.set_facecolor(bg)
        palette = ["#3B82F6", "#8B5CF6", "#06B6D4", "#22C55E", "#F59E0B", "#EC4899", "#6366F1"]
        vals = df_id["images"].tolist()
        names = df_id["label"].tolist()
        bars = ax.bar(names, vals, color=[palette[i % len(palette)] for i in range(len(names))], width=0.58)
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, v + max(vals) * 0.025, str(v), ha="center", color=fg, fontweight="bold", fontsize=9.5)
        ax.set_ylabel("Supported Images", color=fg)
        ax.set_title(f"Images per Identity ({stats.num_identities} Folders, Read-Only)", color=fg, fontsize=11.5, fontweight="bold", pad=10)
        ax.tick_params(colors=fg)
        ax.grid(axis="y", alpha=0.22)
        for sp in ax.spines.values():
            sp.set_color("#334155" if dark else "#CBD5E1")
        ax.set_ylim(0, max(vals) * 1.2 if vals else 10)
        fig.tight_layout()
        st.pyplot(fig, width="stretch")
        plt.close(fig)
    else:
        st.info("No identity folders found.")

with right:
    st.markdown("#### Model Performance Summary")
    if is_trained and meta:
        m1, m2 = st.columns(2)
        m1.metric("Closed-Set Accuracy", f"{meta.test_accuracy * 100:.2f}%")
        m2.metric("Macro F1-Score", f"{meta.test_f1_macro * 100:.2f}%")
        m3, m4 = st.columns(2)
        m3.metric("Open-Set Unknown Rej.", f"{os_m.get('unknown_rejection_rate', meta.open_set_unknown_rejection_rate) * 100:.2f}%")
        m4.metric("Recommended Sim Thr", f"{meta.recommended_similarity_threshold:.2f}")
        st.caption(
            "Closed-set accuracy reflects classification among the "
            f"{meta.num_classes} registered people. Open-set rejection measures "
            "Leave-One-Identity-Out unknown rejection."
        )
    else:
        st.warning("Model not trained yet. Launch **Model Training** to run the full pipeline.")

    st.markdown("#### Recent Training Activity")
    history = create_model_repository().load_training_history()
    if history:
        hdf = pd.DataFrame(history[-5:])[::-1][
            ["model_version", "trained_at", "num_classes", "classifier_type", "test_accuracy", "unknown_rejection_rate"]
        ]
        hdf.columns = ["Version", "Date", "Classes", "Model", "Acc", "Unk Rej"]
        hdf["Acc"] = hdf["Acc"].map(lambda v: f"{v * 100:.1f}%")
        hdf["Unk Rej"] = hdf["Unk Rej"].map(lambda v: f"{v * 100:.1f}%")
        st.dataframe(hdf, hide_index=True, width="stretch")
    else:
        st.caption("No recorded training runs yet.")
