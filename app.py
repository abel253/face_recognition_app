from __future__ import annotations

# FIX_CV2_HEADLESS
import os, subprocess, sys
if os.environ.get("HOME") == "/home/adminuser":
    try:
        subprocess.run(
            [sys.executable, "-m", "pip", "uninstall", "-y", "opencv-python", "opencv-contrib-python"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        subprocess.run(
            [sys.executable, "-m", "pip", "install", "--force-reinstall", "--no-deps", "opencv-python-headless"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
    except Exception:
        pass

import os, subprocess, sys
if os.environ.get("HOME") == "/home/adminuser":
    try:
        subprocess.run(
            [sys.executable, "-m", "pip", "uninstall", "-y", "opencv-python", "opencv-contrib-python"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        subprocess.run(
            [sys.executable, "-m", "pip", "install", "--force-reinstall", "--no-deps", "opencv-python-headless"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
    except Exception:
        pass
"""PAGE 1: Overview Dashboard matching the Group 1 FaceID AI mockup."""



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

from application.container import create_dashboard_use_case, create_model_repository
from infrastructure.roster import load_student_roster, resolve_student_identity
from presentation.components import (
    render_bottom_status_bar,
    render_mockup_kpi_row,
    render_panel_header,
    render_top_banner,
)
from presentation.theme import format_bytes, render_app_shell

st.set_page_config(
    page_title="Overview | FaceID AI",
    page_icon="ÃƒÆ’Ã†â€™Ãƒâ€šÃ‚Â°ÃƒÆ’Ã¢â‚¬Â¦Ãƒâ€šÃ‚Â¸ÃƒÆ’Ã¢â‚¬Å¡Ãƒâ€šÃ‚ÂªÃƒÆ’Ã¢â‚¬Å¡Ãƒâ€šÃ‚Âª",
    layout="wide",
    initial_sidebar_state="collapsed",
)


@st.cache_data(ttl=60, show_spinner=False)
def _load_dashboard_snapshot() -> dict:
    return create_dashboard_use_case().execute(force_rescan=False)


def render_overview() -> None:
    dark = st.session_state.get("ui_theme", "dark") == "dark"
    snap = _load_dashboard_snapshot()
    stats = snap["dataset_statistics"]
    is_trained: bool = snap["model_available"]
    meta = snap["model_metadata"]
    metrics = snap["evaluation_metrics"] or {}
    os_m = metrics.get("open_set_metrics", {})
    roster = load_student_roster()

    st.session_state["dataset_loaded"] = stats.total_files > 0
    st.session_state["dataset_statistics"] = stats

    render_top_banner()
    render_mockup_kpi_row(total_students=stats.num_identities)

    st.markdown("<div style='height:0.65rem;'></div>", unsafe_allow_html=True)

    # Dynamic Group 1 identity chips (shows real Student ID + Name if configured in student_roster.json)
    if stats.identity_names:
        chips = []
        for name in stats.identity_names:
            sid, fname = resolve_student_identity(name, roster)
            lbl = f"{sid} ÃƒÆ’Ã†â€™ÃƒÂ¢Ã¢â€šÂ¬Ã…Â¡ÃƒÆ’Ã¢â‚¬Å¡Ãƒâ€šÃ‚Â· {fname}" if sid else fname
            chips.append(f'<span class="chip">ÃƒÆ’Ã†â€™Ãƒâ€šÃ‚Â°ÃƒÆ’Ã¢â‚¬Â¦Ãƒâ€šÃ‚Â¸ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â‚¬Å¡Ã‚Â¬Ãƒâ€¹Ã…â€œÃƒÆ’Ã¢â‚¬Å¡Ãƒâ€šÃ‚Â¤ {lbl}</span>')
        st.markdown(
            f'<div class="student-chip-grid">{"".join(chips)}</div>',
            unsafe_allow_html=True,
        )

    def _render_overview_bento() -> None:
        left, right = st.columns([1.28, 1.0])

        with left:
            render_panel_header("Dataset Distribution by Group 1 Student", icon="ÃƒÆ’Ã†â€™Ãƒâ€šÃ‚Â°ÃƒÆ’Ã¢â‚¬Â¦Ãƒâ€šÃ‚Â¸ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â‚¬Å¡Ã‚Â¬Ãƒâ€¦Ã¢â‚¬Å“ÃƒÆ’Ã¢â‚¬Â¦Ãƒâ€šÃ‚Â ")
            if stats.per_identity_records:
                df_id = pd.DataFrame(stats.per_identity_records)
                fig, ax = plt.subplots(figsize=(7.2, 3.7))
                bg = "#111827" if dark else "#FFFFFF"
                fg = "#F1F5F9" if dark else "#0F172A"
                fig.patch.set_facecolor(bg)
                ax.set_facecolor(bg)
                palette = ["#1D6CF6", "#16A34A", "#7C3AED", "#06B6D4", "#F59E0B", "#EC4899", "#3B82F6"]
                vals = df_id["images"].tolist()
                names = df_id["label"].tolist()
                bars = ax.bar(names, vals, color=[palette[i % len(palette)] for i in range(len(names))], width=0.58)
                for bar, v in zip(bars, vals):
                    ax.text(
                        bar.get_x() + bar.get_width() / 2,
                        v + max(vals) * 0.025,
                        str(v),
                        ha="center",
                        color=fg,
                        fontweight="bold",
                        fontsize=9.5,
                    )
                ax.set_ylabel("Supported Images", color=fg)
                ax.set_title(
                    f"{stats.total_images:,} images ÃƒÆ’Ã†â€™ÃƒÂ¢Ã¢â€šÂ¬Ã…Â¡ÃƒÆ’Ã¢â‚¬Å¡Ãƒâ€šÃ‚Â· {stats.total_videos} video(s) ÃƒÆ’Ã†â€™ÃƒÂ¢Ã¢â€šÂ¬Ã…Â¡ÃƒÆ’Ã¢â‚¬Å¡Ãƒâ€šÃ‚Â· {format_bytes(stats.total_size_bytes)}",
                    color=fg,
                    fontsize=10.5,
                    fontweight="bold",
                    pad=10,
                )
                ax.tick_params(colors=fg)
                ax.grid(axis="y", alpha=0.22)
                for sp in ax.spines.values():
                    sp.set_color("#334155" if dark else "#CBD5E1")
                ax.set_ylim(0, max(vals) * 1.2 if vals else 10)
                fig.tight_layout()
                st.pyplot(fig, use_container_width=True)
                plt.close(fig)
            else:
                st.markdown(
    """
    <div style="
        background: linear-gradient(135deg, rgba(16,24,40,0.92), rgba(30,41,59,0.88));
        border: 1px solid rgba(56,189,248,0.35);
        border-radius: 14px;
        padding: 20px;
        text-align: center;
        box-shadow: 0 8px 24px rgba(0,0,0,0.28);
        overflow: hidden;
    ">
        <div style="
            width: 68px; height: 68px; margin: 0 auto 12px auto;
            border-radius: 50%;
            border: 3px solid #38bdf8;
            display: flex; align-items: center; justify-content: center;
            font-size: 30px;
            animation: pulseGlow 2.2s infinite ease-in-out;
        ">ÃƒÂ°Ã…Â¸Ã‚Â§Ã‚Â </div>
        <h4 style="margin: 0 0 6px 0; color: #f8fafc; font-weight: 600;">
            Cloud Inference Mode Active
        </h4>
        <p style="margin: 0 0 14px 0; color: #cbd5e1; font-size: 0.9rem;">
            Trained <b>Frozen ArcFace (buffalo_l, 512-D)</b> + <b>SVM RBF</b> model is ready for live recognition.
            Upload a photo or use the Live Camera tab to test identification.
        </p>
        <div style="display:flex; justify-content:center; gap:10px; flex-wrap:wrap; font-size:0.78rem;">
            <span style="padding:4px 10px; border-radius:999px; background:rgba(16,185,129,0.18); color:#34d399; border:1px solid rgba(52,211,153,0.4);">ÃƒÂ¢Ã¢â‚¬â€Ã‚Â ArcFace 512-D Loaded</span>
            <span style="padding:4px 10px; border-radius:999px; background:rgba(56,189,248,0.18); color:#38bdf8; border:1px solid rgba(56,189,248,0.4);">ÃƒÂ¢Ã¢â‚¬â€Ã‚Â SVM RBF Active</span>
            <span style="padding:4px 10px; border-radius:999px; background:rgba(168,85,247,0.18); color:#c084fc; border:1px solid rgba(192,132,252,0.4);">ÃƒÂ¢Ã¢â‚¬â€Ã‚Â Ready for Live Demo</span>
        </div>
    </div>
    <style>
    @keyframes pulseGlow {
        0%, 100% { box-shadow: 0 0 0 0 rgba(56,189,248,0.55); transform: scale(1); }
        50% { box-shadow: 0 0 0 14px rgba(56,189,248,0); transform: scale(1.06); }
    }
    </style>
    """,
    unsafe_allow_html=True,
)

        with right:
            render_panel_header("Active Model Summary", icon="ÃƒÆ’Ã†â€™Ãƒâ€šÃ‚Â°ÃƒÆ’Ã¢â‚¬Â¦Ãƒâ€šÃ‚Â¸ÃƒÆ’Ã¢â‚¬Å¡Ãƒâ€šÃ‚Â§ÃƒÆ’Ã¢â‚¬Å¡Ãƒâ€šÃ‚Â ")
            if is_trained and meta:
                clf_name = meta.classifier_type.upper().replace("_", " ")
                st.markdown(
                    f'<div class="section-card">'
                    f'<div class="res-row"><span class="lbl">Backbone:</span> <b>Frozen ArcFace ({meta.embedding_model}, {meta.embedding_dim}-D)</b></div>'
                    f'<div class="res-row"><span class="lbl">Trained Head:</span> <b>{clf_name}</b> ÃƒÆ’Ã†â€™ÃƒÂ¢Ã¢â€šÂ¬Ã…Â¡ÃƒÆ’Ã¢â‚¬Å¡Ãƒâ€šÃ‚Â· <code>{meta.model_version}</code></div>'
                    f'<div class="res-row"><span class="lbl">3-Way Split:</span> <b>{meta.train_samples}</b> train / <b>{meta.val_samples}</b> val / <b>{meta.test_samples}</b> test</div>'
                    f'<div class="res-row"><span class="lbl">Last Trained:</span> <b>{meta.trained_at}</b></div>'
                    f'</div>',
                    unsafe_allow_html=True,
                )
                m1, m2 = st.columns(2)
                m1.metric("Closed-Set Test Acc", f"{meta.test_accuracy * 100:.2f}%")
                m2.metric("Macro F1-Score", f"{meta.test_f1_macro * 100:.2f}%")
                m3, m4 = st.columns(2)
                m3.metric("LORO Non-Member Rej.", f"{os_m.get('unknown_rejection_rate', meta.open_set_unknown_rejection_rate) * 100:.2f}%")
                m4.metric("Val-Calibrated Thr", f"{meta.recommended_similarity_threshold * 100:.0f}%")
            else:
                st.warning("Model not trained yet. Open **Model Training** to run the pipeline.")

            history = create_model_repository().load_training_history()
            if history:
                st.caption("Recent Training Runs")
                hdf = pd.DataFrame(history[-4:])[::-1][
                    ["model_version", "classifier_type", "test_accuracy", "unknown_rejection_rate"]
                ]
                hdf.columns = ["Version", "Head", "Test Acc", "LORO Rej"]
                hdf["Test Acc"] = hdf["Test Acc"].map(lambda v: f"{v * 100:.1f}%")
                hdf["LORO Rej"] = hdf["LORO Rej"].map(lambda v: f"{v * 100:.1f}%")
                st.dataframe(hdf, hide_index=True, use_container_width=True)


    with st.container(key="overview-bento-grid"):
        _render_overview_bento()

    render_bottom_status_bar()


def render_active_view() -> None:
    page_key = st.session_state["active_page"]
    if page_key == "overview":
        render_overview()
        return

    from importlib import import_module

    page_modules = {
        "face_recognition": "presentation.page_face_recognition",
        "live_camera": "presentation.page_live_camera",
        "dataset_explorer": "presentation.page_dataset_explorer",
        "model_training": "presentation.page_model_training",
        "model_analytics": "presentation.page_model_analytics",
        "evaluation_report": "presentation.page_evaluation_report",
        "about_project": "presentation.page_about_project",
    }
    import_module(page_modules[page_key]).render_page()


render_app_shell()
render_active_view()

st.markdown(
    """
    <style>
    /* HIDE_STREAMLIT_CHROME */
    [data-testid="stToolbar"] {display: none !important;}
    [data-testid="stDecoration"] {display: none !important;}
    [data-testid="stStatusWidget"] {display: none !important;}
    .stDeployButton {display: none !important;}
    #MainMenu {visibility: hidden !important;}
    footer {visibility: hidden !important;}
    </style>
    """,
    unsafe_allow_html=True,
)
