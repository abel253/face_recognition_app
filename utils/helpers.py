"""Shared UI theme, model caching, formatting, and metadata helper utilities."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import streamlit as st

import config


def format_bytes(num_bytes: float) -> str:
    """Format bytes into human-readable MB/GB string."""
    val = float(num_bytes)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if val < 1024.0 or unit == "TB":
            return f"{val:.2f} {unit}" if unit != "B" else f"{int(val)} B"
        val /= 1024.0
    return f"{val:.2f} TB"


def load_json(path: Path) -> Optional[dict[str, Any]]:
    """Load JSON file if it exists, otherwise return None."""
    if not path.exists():
        return None
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except (OSError, json.JSONDecodeError):
        return None


def save_json(path: Path, data: dict[str, Any]) -> None:
    """Save dict cleanly as indented JSON."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def model_artifacts_exist() -> bool:
    """Return True when all required trained model files exist."""
    return (
        config.CLASSIFIER_PATH.exists()
        and config.LABEL_ENCODER_PATH.exists()
        and config.EMBEDDINGS_DB_PATH.exists()
        and config.MODEL_METADATA_PATH.exists()
    )


def get_model_mtime() -> float:
    """Return latest modification time across model artifacts (used to bust cache)."""
    mtimes = [
        p.stat().st_mtime
        for p in (
            config.CLASSIFIER_PATH,
            config.LABEL_ENCODER_PATH,
            config.EMBEDDINGS_DB_PATH,
            config.MODEL_METADATA_PATH,
        )
        if p.exists()
    ]
    return max(mtimes) if mtimes else 0.0


def get_theme() -> str:
    """Return current UI theme ('dark' or 'light')."""
    if "ui_theme" not in st.session_state:
        st.session_state["ui_theme"] = config.DEFAULT_THEME
    return st.session_state["ui_theme"]


def apply_matplotlib_theme(theme: str) -> None:
    """Configure Matplotlib colors to match the active Streamlit theme."""
    if theme == "dark":
        plt.rcParams.update(
            {
                "figure.facecolor": "#161B26",
                "axes.facecolor": "#161B26",
                "axes.edgecolor": "#334155",
                "axes.labelcolor": "#E2E8F0",
                "text.color": "#F1F5F9",
                "xtick.color": "#CBD5E1",
                "ytick.color": "#CBD5E1",
                "grid.color": "#263244",
                "savefig.facecolor": "#161B26",
            }
        )
    else:
        plt.rcParams.update(
            {
                "figure.facecolor": "#FFFFFF",
                "axes.facecolor": "#FFFFFF",
                "axes.edgecolor": "#CBD5E1",
                "axes.labelcolor": "#1E293B",
                "text.color": "#0F172A",
                "xtick.color": "#334155",
                "ytick.color": "#334155",
                "grid.color": "#E2E8F0",
                "savefig.facecolor": "#FFFFFF",
            }
        )


def apply_theme_and_sidebar() -> str:
    """Render sidebar branding, theme toggle, model status badge, and inject custom CSS."""
    if "ui_theme" not in st.session_state:
        st.session_state["ui_theme"] = config.DEFAULT_THEME

    with st.sidebar:
        st.markdown(
            """
            <div style="padding:0.2rem 0 0.6rem 0;">
              <div style="font-size:1.35rem;font-weight:800;letter-spacing:-0.02em;">
                FaceID <span style="color:#4F8EF7;">AI</span>
              </div>
              <div style="font-size:0.78rem;opacity:0.72;">
                ArcFace Embeddings · Local Biometrics
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        is_dark = st.toggle(
            "Dark Theme",
            value=(st.session_state["ui_theme"] == "dark"),
            key="theme_toggle_widget",
        )
        theme = "dark" if is_dark else "light"
        st.session_state["ui_theme"] = theme

        st.divider()

        if model_artifacts_exist():
            meta = load_json(config.MODEL_METADATA_PATH) or {}
            acc = meta.get("test_accuracy")
            acc_str = f" · Acc {acc * 100:.1f}%" if isinstance(acc, (int, float)) else ""
            st.markdown(
                f"""
                <div class="status-pill status-ready">
                  ● Model Ready{acc_str}
                </div>
                """,
                unsafe_allow_html=True,
            )
            classes = meta.get("class_names", [])
            if classes:
                st.caption(f"Registered: {len(classes)} people")
        else:
            st.markdown(
                """
                <div class="status-pill status-warn">
                  ● Model Not Trained Yet
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.caption("Open **Model Training** to train.")

        st.divider()
        st.caption(
            "🔒 **Privacy:** All photos, embeddings, and models stay 100% local on this machine."
        )

    if theme == "dark":
        css_vars = """
        --bg-main: #0B1120;
        --bg-sidebar: #0F172A;
        --bg-card: #151F32;
        --bg-card-hover: #1B2840;
        --border-subtle: rgba(148, 163, 184, 0.16);
        --text-primary: #F1F5F9;
        --text-secondary: #94A3B8;
        --accent: #4F8EF7;
        --accent-2: #7C3AED;
        --success: #22C55E;
        --success-bg: rgba(34, 197, 94, 0.14);
        --danger: #EF4444;
        --danger-bg: rgba(239, 68, 68, 0.14);
        --warn: #F59E0B;
        --warn-bg: rgba(245, 158, 11, 0.14);
        --hero-grad: linear-gradient(135deg, #172554 0%, #1E1B4B 55%, #0F172A 100%);
        """
    else:
        css_vars = """
        --bg-main: #F4F7FB;
        --bg-sidebar: #FFFFFF;
        --bg-card: #FFFFFF;
        --bg-card-hover: #F8FAFC;
        --border-subtle: rgba(15, 23, 42, 0.10);
        --text-primary: #0F172A;
        --text-secondary: #475569;
        --accent: #2563EB;
        --accent-2: #6D28D9;
        --success: #16A34A;
        --success-bg: rgba(22, 163, 74, 0.10);
        --danger: #DC2626;
        --danger-bg: rgba(220, 38, 38, 0.10);
        --warn: #D97706;
        --warn-bg: rgba(217, 119, 6, 0.10);
        --hero-grad: linear-gradient(135deg, #EFF6FF 0%, #EEF2FF 55%, #FFFFFF 100%);
        """

    st.markdown(
        f"""
        <style>
        :root {{
            {css_vars}
        }}
        .stApp {{
            background-color: var(--bg-main);
            color: var(--text-primary);
        }}
        [data-testid="stSidebar"] {{
            background-color: var(--bg-sidebar);
            border-right: 1px solid var(--border-subtle);
        }}
        [data-testid="stSidebar"] * {{
            color: var(--text-primary);
        }}
        h1, h2, h3, h4, h5, p, span, label {{
            color: var(--text-primary);
        }}
        .hero-card {{
            background: var(--hero-grad);
            border: 1px solid var(--border-subtle);
            border-radius: 18px;
            padding: 1.75rem 2rem;
            margin-bottom: 1.4rem;
            box-shadow: 0 10px 30px rgba(0, 0, 0, 0.12);
        }}
        .hero-badge {{
            display: inline-block;
            padding: 0.25rem 0.7rem;
            border-radius: 999px;
            font-size: 0.75rem;
            font-weight: 600;
            letter-spacing: 0.04em;
            text-transform: uppercase;
            background: rgba(79, 142, 247, 0.18);
            color: var(--accent);
            border: 1px solid rgba(79, 142, 247, 0.35);
            margin-bottom: 0.65rem;
        }}
        .hero-title {{
            font-size: 2.05rem;
            font-weight: 800;
            letter-spacing: -0.025em;
            margin: 0 0 0.45rem 0;
            line-height: 1.2;
        }}
        .hero-sub {{
            font-size: 0.98rem;
            color: var(--text-secondary);
            margin: 0;
            max-width: 780px;
        }}
        .kpi-card {{
            background: var(--bg-card);
            border: 1px solid var(--border-subtle);
            border-radius: 14px;
            padding: 1.15rem 1.25rem;
            transition: transform 0.15s ease, border-color 0.15s ease;
            height: 100%;
        }}
        .kpi-card:hover {{
            border-color: var(--accent);
            transform: translateY(-2px);
        }}
        .kpi-label {{
            font-size: 0.78rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            color: var(--text-secondary);
            margin-bottom: 0.35rem;
        }}
        .kpi-value {{
            font-size: 1.75rem;
            font-weight: 800;
            letter-spacing: -0.02em;
            color: var(--text-primary);
            line-height: 1.15;
        }}
        .kpi-foot {{
            font-size: 0.78rem;
            color: var(--text-secondary);
            margin-top: 0.35rem;
        }}
        .section-card {{
            background: var(--bg-card);
            border: 1px solid var(--border-subtle);
            border-radius: 14px;
            padding: 1.25rem 1.4rem;
            margin-bottom: 1rem;
        }}
        .result-card-known {{
            background: var(--success-bg);
            border: 1px solid rgba(34, 197, 94, 0.45);
            border-left: 5px solid var(--success);
            border-radius: 12px;
            padding: 0.9rem 1.1rem;
            margin-bottom: 0.75rem;
        }}
        .result-card-unknown {{
            background: var(--danger-bg);
            border: 1px solid rgba(239, 68, 68, 0.45);
            border-left: 5px solid var(--danger);
            border-radius: 12px;
            padding: 0.9rem 1.1rem;
            margin-bottom: 0.75rem;
        }}
        .status-pill {{
            display: inline-block;
            padding: 0.32rem 0.75rem;
            border-radius: 999px;
            font-size: 0.8rem;
            font-weight: 700;
            margin-bottom: 0.25rem;
        }}
        .status-ready {{
            background: var(--success-bg);
            color: var(--success);
            border: 1px solid rgba(34, 197, 94, 0.35);
        }}
        .status-warn {{
            background: var(--warn-bg);
            color: var(--warn);
            border: 1px solid rgba(245, 158, 11, 0.35);
        }}
        .stButton > button, [data-testid="stPageLink-NavLink"] {{
            border-radius: 10px !important;
            font-weight: 600 !important;
        }}
        .block-container {{
            padding-top: 1.6rem;
            padding-bottom: 2.5rem;
            max-width: 1280px;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )
    apply_matplotlib_theme(theme)
    return theme
