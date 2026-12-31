"""Premium Dark Navy + Blue/Violet/Cyan design system & Streamlit sidebar shell."""

from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import streamlit as st

import config
from application.container import create_model_repository
from presentation.state import init_app_state


def format_bytes(num_bytes: float) -> str:
    val = float(num_bytes)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if val < 1024.0 or unit == "TB":
            return f"{val:.2f} {unit}" if unit != "B" else f"{int(val)} B"
        val /= 1024.0
    return f"{val:.2f} TB"


def _apply_matplotlib_palette(dark: bool) -> None:
    if dark:
        plt.rcParams.update(
            {
                "figure.facecolor": "#0F172A",
                "axes.facecolor": "#0F172A",
                "axes.edgecolor": "#334155",
                "axes.labelcolor": "#E2E8F0",
                "text.color": "#F1F5F9",
                "xtick.color": "#CBD5E1",
                "ytick.color": "#CBD5E1",
                "grid.color": "#1E293B",
                "savefig.facecolor": "#0F172A",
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


def render_app_shell() -> str:
    """Initialize centralized state, render premium sidebar, and inject theme CSS."""
    init_app_state()

    with st.sidebar:
        st.markdown(
            """
            <div style="padding:0.25rem 0 0.7rem 0;">
              <div style="font-size:1.45rem;font-weight:800;letter-spacing:-0.03em;background:linear-gradient(90deg,#60A5FA,#A78BFA,#22D3EE);-webkit-background-clip:text;-webkit-text-fill-color:transparent;">
                FaceID AI
              </div>
              <div style="font-size:0.75rem;opacity:0.72;letter-spacing:0.03em;text-transform:uppercase;">
                ArcFace · Open-Set Biometrics
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        is_dark = st.toggle(
            "Dark Navy Theme",
            value=(st.session_state.get("ui_theme", config.DEFAULT_THEME) == "dark"),
            key="global_theme_toggle",
        )
        theme = "dark" if is_dark else "light"
        st.session_state["ui_theme"] = theme

        st.divider()

        repo = create_model_repository()
        if repo.exists():
            meta = repo.load_metadata()
            n_cls = meta.num_classes if meta else 0
            acc = f"{meta.test_accuracy * 100:.1f}%" if meta else "—"
            ver = meta.model_version if meta else "—"
            st.markdown(
                f"""
                <div class="status-pill status-ready">
                  ● Model Ready · {n_cls} Identities
                </div>
                <div style="font-size:0.76rem;opacity:0.78;margin-top:0.25rem;">
                  Closed-set Acc: <b>{acc}</b><br/>
                  Version: <code>{ver}</code>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                """
                <div class="status-pill status-warn">
                  ● Model Not Trained
                </div>
                <div style="font-size:0.76rem;opacity:0.78;margin-top:0.25rem;">
                  Open <b>Model Training</b> to train.
                </div>
                """,
                unsafe_allow_html=True,
            )

        st.divider()
        st.markdown(
            f"<div style='font-size:0.74rem;opacity:0.7;'>Pipeline State: <b>{st.session_state.get('training_status', 'IDLE')}</b></div>",
            unsafe_allow_html=True,
        )
        st.caption("🔒 100% Local Processing · Read-Only Dataset")

    dark = theme == "dark"
    if dark:
        css_vars = """
        --bg-main: #060B18;
        --bg-sidebar: #0A1122;
        --bg-card: #0F172A;
        --bg-card-elev: #15203A;
        --border: rgba(148, 163, 184, 0.16);
        --border-glow: rgba(96, 165, 250, 0.45);
        --text-primary: #F1F5F9;
        --text-muted: #94A3B8;
        --blue: #3B82F6;
        --violet: #8B5CF6;
        --cyan: #06B6D4;
        --success: #22C55E;
        --success-bg: rgba(34, 197, 94, 0.13);
        --warn: #F97316;
        --warn-bg: rgba(249, 115, 22, 0.14);
        --info: #38BDF8;
        --info-bg: rgba(56, 189, 248, 0.12);
        --hero-bg: linear-gradient(135deg, #0F1D3D 0%, #1C1642 55%, #09182D 100%);
        """
    else:
        css_vars = """
        --bg-main: #F1F5F9;
        --bg-sidebar: #FFFFFF;
        --bg-card: #FFFFFF;
        --bg-card-elev: #F8FAFC;
        --border: rgba(15, 23, 42, 0.10);
        --border-glow: rgba(37, 99, 235, 0.40);
        --text-primary: #0F172A;
        --text-muted: #475569;
        --blue: #2563EB;
        --violet: #7C3AED;
        --cyan: #0891B2;
        --success: #16A34A;
        --success-bg: rgba(22, 163, 74, 0.10);
        --warn: #EA580C;
        --warn-bg: rgba(234, 88, 12, 0.10);
        --info: #0284C7;
        --info-bg: rgba(2, 132, 199, 0.10);
        --hero-bg: linear-gradient(135deg, #EFF6FF 0%, #F5F3FF 55%, #ECFEFF 100%);
        """

    st.markdown(
        f"""
        <style>
        :root {{ {css_vars} }}
        .stApp {{
            background: var(--bg-main);
            color: var(--text-primary);
        }}
        [data-testid="stSidebar"] {{
            background: var(--bg-sidebar);
            border-right: 1px solid var(--border);
        }}
        [data-testid="stSidebar"] * {{
            color: var(--text-primary);
        }}
        .block-container {{
            padding-top: 1.5rem;
            padding-bottom: 2.5rem;
            max-width: 1320px;
        }}
        .hero-card {{
            background: var(--hero-bg);
            border: 1px solid var(--border);
            border-radius: 20px;
            padding: 1.85rem 2.1rem;
            margin-bottom: 1.35rem;
            box-shadow: 0 18px 40px rgba(0, 0, 0, 0.22);
        }}
        .hero-badge {{
            display: inline-block;
            padding: 0.26rem 0.78rem;
            border-radius: 999px;
            font-size: 0.73rem;
            font-weight: 700;
            letter-spacing: 0.06em;
            text-transform: uppercase;
            background: rgba(59, 130, 246, 0.16);
            color: var(--cyan);
            border: 1px solid rgba(6, 182, 212, 0.35);
            margin-bottom: 0.7rem;
        }}
        .hero-title {{
            font-size: 2.15rem;
            font-weight: 800;
            letter-spacing: -0.03em;
            line-height: 1.15;
            margin: 0 0 0.45rem 0;
            color: var(--text-primary);
        }}
        .hero-sub {{
            font-size: 0.98rem;
            color: var(--text-muted);
            margin: 0;
            max-width: 820px;
            line-height: 1.55;
        }}
        .kpi-card {{
            background: var(--bg-card);
            border: 1px solid var(--border);
            border-radius: 16px;
            padding: 1.2rem 1.3rem;
            box-shadow: 0 8px 24px rgba(0, 0, 0, 0.12);
            transition: transform 0.18s ease, border-color 0.18s ease;
            height: 100%;
        }}
        .kpi-card:hover {{
            border-color: var(--border-glow);
            transform: translateY(-3px);
        }}
        .kpi-label {{
            font-size: 0.75rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.06em;
            color: var(--text-muted);
            margin-bottom: 0.35rem;
        }}
        .kpi-value {{
            font-size: 1.85rem;
            font-weight: 800;
            letter-spacing: -0.02em;
            color: var(--text-primary);
            line-height: 1.15;
        }}
        .kpi-foot {{
            font-size: 0.79rem;
            color: var(--text-muted);
            margin-top: 0.35rem;
        }}
        .section-card {{
            background: var(--bg-card);
            border: 1px solid var(--border);
            border-radius: 16px;
            padding: 1.3rem 1.45rem;
            margin-bottom: 1rem;
            box-shadow: 0 6px 20px rgba(0, 0, 0, 0.08);
        }}
        .rec-panel-ok {{
            background: var(--success-bg);
            border: 1px solid rgba(34, 197, 94, 0.45);
            border-left: 6px solid var(--success);
            border-radius: 14px;
            padding: 1.15rem 1.35rem;
            margin-bottom: 0.85rem;
        }}
        .rec-panel-unknown {{
            background: var(--warn-bg);
            border: 1px solid rgba(249, 115, 22, 0.48);
            border-left: 6px solid var(--warn);
            border-radius: 14px;
            padding: 1.15rem 1.35rem;
            margin-bottom: 0.85rem;
        }}
        .rec-panel-none {{
            background: var(--info-bg);
            border: 1px solid rgba(56, 189, 248, 0.45);
            border-left: 6px solid var(--info);
            border-radius: 14px;
            padding: 1.15rem 1.35rem;
            margin-bottom: 0.85rem;
        }}
        .status-pill {{
            display: inline-block;
            padding: 0.32rem 0.78rem;
            border-radius: 999px;
            font-size: 0.78rem;
            font-weight: 700;
        }}
        .status-ready {{
            background: var(--success-bg);
            color: var(--success);
            border: 1px solid rgba(34, 197, 94, 0.38);
        }}
        .status-warn {{
            background: var(--warn-bg);
            color: var(--warn);
            border: 1px solid rgba(249, 115, 22, 0.38);
        }}
        .chip {{
            display: inline-block;
            padding: 0.22rem 0.65rem;
            border-radius: 999px;
            font-size: 0.76rem;
            font-weight: 600;
            margin: 0.15rem 0.2rem 0.15rem 0;
            background: rgba(139, 92, 246, 0.16);
            color: var(--text-primary);
            border: 1px solid rgba(139, 92, 246, 0.35);
        }}
        .stButton > button, [data-testid="stPageLink-NavLink"] {{
            border-radius: 10px !important;
            font-weight: 600 !important;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )
    _apply_matplotlib_palette(dark)
    return theme
