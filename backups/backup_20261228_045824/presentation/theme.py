"""Dark Navy Group 1 Biometrics Design System matching the approved mockup."""

from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import streamlit as st

import config
from application.container import create_model_repository
from presentation.state import init_app_state

_FACE_LOGO_SVG = (
    '<svg width="48" height="48" viewBox="0 0 64 64" fill="none" xmlns="http://www.w3.org/2000/svg">'
    '<rect x="4" y="4" width="56" height="56" rx="14" fill="rgba(29,108,246,0.18)" stroke="#3B82F6" stroke-width="2"/>'
    '<path d="M18 22V18C18 16.9 18.9 16 20 16H24" stroke="#60A5FA" stroke-width="2.6" stroke-linecap="round"/>'
    '<path d="M46 22V18C46 16.9 45.1 16 44 16H40" stroke="#60A5FA" stroke-width="2.6" stroke-linecap="round"/>'
    '<path d="M18 42V46C18 47.1 18.9 48 20 48H24" stroke="#60A5FA" stroke-width="2.6" stroke-linecap="round"/>'
    '<path d="M46 42V46C46 47.1 45.1 48 44 48H40" stroke="#60A5FA" stroke-width="2.6" stroke-linecap="round"/>'
    '<ellipse cx="32" cy="31" rx="9" ry="11.5" stroke="#93C5FD" stroke-width="2.3"/>'
    '<circle cx="28.5" cy="29" r="1.4" fill="#93C5FD"/>'
    '<circle cx="35.5" cy="29" r="1.4" fill="#93C5FD"/>'
    '<path d="M28.5 35.5C29.5 36.8 30.7 37.3 32 37.3C33.3 37.3 34.5 36.8 35.5 35.5" stroke="#93C5FD" stroke-width="2" stroke-linecap="round"/>'
    '</svg>'
)

_SHIELD_SVG = (
    '<svg width="34" height="34" viewBox="0 0 48 48" fill="none" xmlns="http://www.w3.org/2000/svg">'
    '<path d="M24 5L9 11V22.5C9 32.3 15.4 40.9 24 43.5C32.6 40.9 39 32.3 39 22.5V11L24 5Z" fill="rgba(29,108,246,0.22)" stroke="#3B82F6" stroke-width="2.6" stroke-linejoin="round"/>'
    '<path d="M17.5 24L22 28.5L31 19.5" stroke="#60A5FA" stroke-width="3" stroke-linecap="round" stroke-linejoin="round"/>'
    '</svg>'
)

_NAV_ITEMS: list[tuple[str, str, str, str]] = [
    ("overview", "app.py", "Overview", "🏠"),
    ("face_recognition", "pages/1_Face_Recognition.py", "Face Recognition", "🖼️"),
    ("live_camera", "pages/2_Live_Camera.py", "Live Camera", "📷"),
    ("dataset_explorer", "pages/3_Dataset_Explorer.py", "Dataset Explorer", "📁"),
    ("model_training", "pages/4_Model_Training.py", "Model Training", "🧠"),
    ("model_analytics", "pages/5_Model_Analytics.py", "Model Analytics", "📊"),
    ("evaluation_report", "pages/6_Evaluation_Report.py", "Evaluation Report", "📄"),
    ("about_project", "pages/7_About_Project.py", "About Project", "👤"),
]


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
                "figure.facecolor": "#0B1938",
                "axes.facecolor": "#0B1938",
                "axes.edgecolor": "#264073",
                "axes.labelcolor": "#E2E8F0",
                "text.color": "#F1F5F9",
                "xtick.color": "#CBD5E1",
                "ytick.color": "#CBD5E1",
                "grid.color": "#162A54",
                "savefig.facecolor": "#0B1938",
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


def render_app_shell(active_page: str = "overview") -> str:
    """Render approved mockup sidebar, inject CSS, and return active theme ('dark' | 'light')."""
    init_app_state()

    theme = st.session_state.get("ui_theme", config.DEFAULT_THEME)
    dark = theme == "dark"

    with st.sidebar:
        st.markdown(
            f'<div style="display:flex;justify-content:center;padding:0.15rem 0 0.55rem 0;">{_FACE_LOGO_SVG}</div>',
            unsafe_allow_html=True,
        )

        # Custom sidebar navigation hiding raw lowercase 'app' filename
        for page_key, page_path, label, icon in _NAV_ITEMS:
            is_active = page_key == active_page
            if is_active:
                st.markdown('<span class="nav-active-marker"></span>', unsafe_allow_html=True)
            st.page_link(page_path, label=f"{icon}  {label}", use_container_width=True)

        st.markdown(
            f'<div class="sidebar-brand-footer">'
            f'<div style="display:flex;justify-content:center;margin-bottom:0.25rem;">{_SHIELD_SVG}</div>'
            f'<div style="font-size:1.2rem;font-weight:800;letter-spacing:-0.02em;color:#F8FAFC;line-height:1.1;">FaceID <span style="color:#60A5FA;">AI</span></div>'
            f'<div style="font-size:0.72rem;color:#93C5FD;margin-top:0.18rem;letter-spacing:0.02em;">Smart · Secure · Reliable</div>'
            f'</div>',
            unsafe_allow_html=True,
        )

        is_dark = st.toggle(
            "Dark Navy Theme",
            value=(theme == "dark"),
            key="global_theme_toggle",
        )
        new_theme = "dark" if is_dark else "light"
        if new_theme != theme:
            st.session_state["ui_theme"] = new_theme
            theme = new_theme
            dark = theme == "dark"

        repo = create_model_repository()
        if repo.exists():
            meta = repo.load_metadata()
            ver = meta.model_version if meta else "—"
            st.caption(f"● Ready · `{ver}`")
        else:
            st.caption("● Model Not Trained")

    if dark:
        css_vars = """
        --bg-main: #050E24;
        --bg-main-glow: radial-gradient(circle at 75% 0%, rgba(29, 108, 246, 0.24) 0%, rgba(5, 14, 36, 0) 48%);
        --bg-sidebar: #040B1C;
        --bg-card: #091836;
        --bg-card-header: #0E2554;
        --bg-card-elev: #0D2048;
        --border: rgba(96, 165, 250, 0.24);
        --border-strong: rgba(96, 165, 250, 0.45);
        --text-primary: #F8FAFC;
        --text-muted: #9FB4D6;
        --cyan: #38BDF8;
        --blue: #1D6CF6;
        --blue-hover: #2563EB;
        --success: #22C55E;
        --success-pill: #16A34A;
        --success-bg: rgba(22, 163, 74, 0.16);
        --amber: #F59E0B;
        --amber-pill: #D97706;
        --amber-bg: rgba(217, 119, 6, 0.18);
        --danger: #EF4444;
        --danger-pill: #DC2626;
        --danger-bg: rgba(220, 38, 38, 0.18);
        --info-box: rgba(29, 108, 246, 0.14);
        """
    else:
        css_vars = """
        --bg-main: #EDF2FA;
        --bg-main-glow: radial-gradient(circle at 75% 0%, rgba(37, 99, 235, 0.10) 0%, rgba(237, 242, 250, 0) 50%);
        --bg-sidebar: #071430;
        --bg-card: #FFFFFF;
        --bg-card-header: #1E3A8A;
        --bg-card-elev: #F1F5F9;
        --border: rgba(15, 23, 42, 0.12);
        --border-strong: rgba(37, 99, 235, 0.45);
        --text-primary: #0F172A;
        --text-muted: #475569;
        --cyan: #0284C7;
        --blue: #2563EB;
        --blue-hover: #1D4ED8;
        --success: #16A34A;
        --success-pill: #16A34A;
        --success-bg: rgba(22, 163, 74, 0.12);
        --amber: #D97706;
        --amber-pill: #D97706;
        --amber-bg: rgba(217, 119, 6, 0.12);
        --danger: #DC2626;
        --danger-pill: #DC2626;
        --danger-bg: rgba(220, 38, 38, 0.12);
        --info-box: rgba(37, 99, 235, 0.08);
        """

    st.markdown(
        f"""
        <style>
        :root {{ {css_vars} }}

        /* Hide Streamlit's default auto-nav so raw lowercase 'app' never appears */
        [data-testid="stSidebarNav"] {{ display: none !important; }}

        /* Keep Streamlit toolbar transparent and prevent clipping the top header banner */
        header[data-testid="stHeader"] {{
            background: transparent !important;
            height: 2.2rem !important;
        }}
        .stApp {{
            background: var(--bg-main-glow), var(--bg-main) !important;
            color: var(--text-primary);
        }}
        .block-container {{
            padding-top: 2.1rem !important;
            padding-bottom: 1.5rem !important;
            padding-left: 1.8rem !important;
            padding-right: 1.8rem !important;
            max-width: 1400px;
        }}

        /* Deep Navy Sidebar with blue wave glow */
        [data-testid="stSidebar"] {{
            background:
                radial-gradient(ellipse at 20% 102%, rgba(29, 108, 246, 0.45) 0%, rgba(4, 11, 28, 0) 42%),
                linear-gradient(180deg, #040B1C 0%, #05112B 100%) !important;
            border-right: 1px solid rgba(59, 130, 246, 0.25) !important;
            min-width: 248px !important;
            max-width: 248px !important;
        }}
        [data-testid="stSidebar"] * {{
            color: #E2E8F0;
        }}
        [data-testid="stSidebar"] [data-testid="stSidebarContent"] {{
            padding-top: 0.7rem !important;
            padding-bottom: 0.6rem !important;
        }}
        [data-testid="stSidebar"] [data-testid="stPageLink-NavLink"] {{
            border-radius: 10px !important;
            padding: 0.36rem 0.78rem !important;
            margin-bottom: 0.02rem !important;
            font-weight: 500 !important;
            font-size: 0.89rem !important;
            transition: background 0.16s ease, transform 0.12s ease !important;
        }}
        [data-testid="stSidebar"] [data-testid="stVerticalBlock"] {{
            gap: 0.25rem !important;
        }}
        [data-testid="stSidebar"] [data-testid="stPageLink-NavLink"]:hover {{
            background: rgba(29, 108, 246, 0.22) !important;
            transform: translateX(2px);
        }}
        .nav-active-marker {{
            display: none;
        }}
        [data-testid="stSidebar"] div:has(> div > div > .nav-active-marker) + div [data-testid="stPageLink-NavLink"],
        [data-testid="stSidebar"] [data-testid="stElementContainer"]:has(.nav-active-marker) + [data-testid="stElementContainer"] [data-testid="stPageLink-NavLink"] {{
            background: linear-gradient(90deg, #1D6CF6 0%, #2563EB 100%) !important;
            box-shadow: 0 6px 18px rgba(29, 108, 246, 0.45) !important;
            font-weight: 700 !important;
            color: #FFFFFF !important;
        }}
        [data-testid="stSidebar"] [data-testid="stElementContainer"]:has(.nav-active-marker) {{
            display: none !important;
        }}
        .sidebar-brand-footer {{
            margin-top: 0.95rem;
            margin-bottom: 0.35rem;
            padding: 0.65rem 0.5rem 0.35rem 0.5rem;
            text-align: center;
            border-top: 1px solid rgba(96, 165, 250, 0.18);
        }}

        /* Top Mockup Header Banner */
        .mockup-topbar {{
            display: flex;
            justify-content: space-between;
            align-items: center;
            gap: 1rem;
            background:
                radial-gradient(ellipse at 62% -30%, rgba(37, 99, 235, 0.55) 0%, rgba(9, 24, 54, 0) 58%),
                linear-gradient(90deg, #061430 0%, #0B245A 58%, #071636 100%);
            border: 1px solid rgba(96, 165, 250, 0.30);
            border-radius: 16px;
            padding: 1.05rem 1.55rem;
            margin-bottom: 1.15rem;
            box-shadow: 0 12px 30px rgba(0, 0, 0, 0.30);
        }}
        .topbar-title {{
            font-size: 1.48rem;
            font-weight: 800;
            letter-spacing: 0.01em;
            color: #FFFFFF;
            line-height: 1.2;
            margin: 0;
        }}
        .topbar-sub {{
            font-size: 0.96rem;
            font-weight: 500;
            color: #60A5FA;
            margin-top: 0.18rem;
        }}
        .topbar-right {{
            display: flex;
            align-items: center;
            gap: 0.9rem;
            white-space: nowrap;
        }}
        .topbar-divider {{
            width: 1px;
            height: 36px;
            background: rgba(148, 163, 184, 0.38);
        }}
        .topbar-avatar {{
            width: 44px;
            height: 44px;
            border-radius: 50%;
            background: linear-gradient(135deg, #2563EB, #38BDF8);
            display: flex;
            align-items: center;
            justify-content: center;
            box-shadow: 0 4px 14px rgba(56, 189, 248, 0.35);
        }}

        /* 4 Colored Gradient KPI Cards (Exact Mockup Style, Equal Height) */
        .mk-kpi {{
            display: flex;
            align-items: center;
            gap: 0.95rem;
            border-radius: 14px;
            padding: 1.0rem 1.2rem;
            min-height: 98px;
            height: 100%;
            border: 1px solid rgba(255, 255, 255, 0.14);
            box-shadow: 0 10px 26px rgba(0, 0, 0, 0.28);
            transition: transform 0.16s ease, box-shadow 0.16s ease;
        }}
        .mk-kpi:hover {{
            transform: translateY(-2px);
            box-shadow: 0 14px 32px rgba(0, 0, 0, 0.36);
        }}
        .mk-kpi-blue   {{ background: linear-gradient(135deg, #0D55C8 0%, #092B6E 100%); }}
        .mk-kpi-green  {{ background: linear-gradient(135deg, #0D7A4E 0%, #073928 100%); }}
        .mk-kpi-purple {{ background: linear-gradient(135deg, #5632CC 0%, #24125B 100%); }}
        .mk-kpi-gold   {{ background: linear-gradient(135deg, #B9770E 0%, #4E2D04 100%); }}
        .mk-kpi-icon {{
            width: 50px;
            height: 50px;
            border-radius: 12px;
            background: rgba(255, 255, 255, 0.14);
            display: flex;
            align-items: center;
            justify-content: center;
            flex-shrink: 0;
        }}
        .mk-kpi-label {{
            font-size: 0.80rem;
            font-weight: 600;
            color: rgba(255, 255, 255, 0.88);
            line-height: 1.25;
        }}
        .mk-kpi-value {{
            font-size: 1.85rem;
            font-weight: 800;
            color: #FFFFFF;
            line-height: 1.1;
            margin-top: 0.15rem;
        }}

        /* Mockup Main Panel Header (Live Camera / Recognition Result) */
        .panel-frame {{
            background: var(--bg-card);
            border: 1px solid var(--border);
            border-radius: 16px;
            overflow: hidden;
            box-shadow: 0 12px 30px rgba(0, 0, 0, 0.25);
            margin-bottom: 0.85rem;
        }}
        .panel-header {{
            display: flex;
            justify-content: space-between;
            align-items: center;
            background: linear-gradient(90deg, #0E2B66 0%, #0A204E 100%);
            padding: 0.68rem 1.05rem;
            border-bottom: 1px solid var(--border);
            color: #FFFFFF;
            font-weight: 700;
            font-size: 1.02rem;
            border-radius: 14px 14px 0 0;
            margin-bottom: 0.55rem;
        }}
        .live-badge {{
            display: inline-flex;
            align-items: center;
            gap: 0.36rem;
            background: rgba(22, 163, 74, 0.24);
            border: 1px solid rgba(34, 197, 94, 0.55);
            color: #86EFAC;
            border-radius: 999px;
            padding: 0.18rem 0.68rem;
            font-size: 0.78rem;
            font-weight: 700;
        }}
        .live-dot {{
            width: 8px;
            height: 8px;
            border-radius: 50%;
            background: #22C55E;
            box-shadow: 0 0 8px #22C55E;
            display: inline-block;
        }}

        /* Recognition Result Card (Matches Mockup Exactly) */
        .res-card {{
            background: var(--bg-card);
            border: 1px solid var(--border);
            border-radius: 14px;
            padding: 1.1rem 1.2rem;
            margin-bottom: 0.8rem;
            box-shadow: 0 10px 26px rgba(0, 0, 0, 0.22);
        }}
        .res-flex {{
            display: flex;
            gap: 1.1rem;
            align-items: center;
            flex-wrap: wrap;
        }}
        .res-portrait {{
            width: 118px;
            height: 144px;
            border-radius: 10px;
            object-fit: cover;
            border: 3px solid rgba(255, 255, 255, 0.85);
            box-shadow: 0 8px 20px rgba(0, 0, 0, 0.35);
            flex-shrink: 0;
        }}
        .res-details {{
            flex: 1;
            min-width: 210px;
        }}
        .tier-pill {{
            display: inline-flex;
            align-items: center;
            gap: 0.45rem;
            border-radius: 999px;
            padding: 0.45rem 1.05rem;
            font-size: 0.90rem;
            font-weight: 800;
            letter-spacing: 0.02em;
            color: #FFFFFF;
            margin-bottom: 0.72rem;
        }}
        .tier-member  {{ background: linear-gradient(90deg, #16A34A, #15803D); box-shadow: 0 6px 18px rgba(22,163,74,0.40); }}
        .tier-near    {{ background: linear-gradient(90deg, #D97706, #B45309); box-shadow: 0 6px 18px rgba(217,119,6,0.40); }}
        .tier-unknown {{ background: linear-gradient(90deg, #DC2626, #B91C1C); box-shadow: 0 6px 18px rgba(220,38,38,0.40); }}
        .res-row {{
            font-size: 0.95rem;
            color: var(--text-primary);
            margin: 0.28rem 0;
            line-height: 1.4;
        }}
        .res-row span.lbl {{
            color: var(--text-muted);
            font-weight: 600;
            margin-right: 0.35rem;
        }}
        .sim-bar-wrap {{
            display: flex;
            align-items: center;
            gap: 0.75rem;
            margin-top: 0.95rem;
        }}
        .sim-bar-track {{
            flex: 1;
            height: 12px;
            background: rgba(148, 163, 184, 0.20);
            border-radius: 999px;
            overflow: hidden;
        }}
        .sim-bar-fill-green {{ height: 100%; background: linear-gradient(90deg, #22C55E, #4ADE80); border-radius: 999px; box-shadow: 0 0 12px rgba(34,197,94,0.6); }}
        .sim-bar-fill-amber {{ height: 100%; background: linear-gradient(90deg, #F59E0B, #FBBF24); border-radius: 999px; box-shadow: 0 0 12px rgba(245,158,11,0.6); }}
        .sim-bar-fill-red   {{ height: 100%; background: linear-gradient(90deg, #EF4444, #F87171); border-radius: 999px; box-shadow: 0 0 12px rgba(239,68,68,0.6); }}
        .sim-bar-pct {{
            font-size: 0.98rem;
            font-weight: 800;
            color: var(--text-primary);
            min-width: 64px;
            text-align: right;
        }}
        .res-info-box {{
            display: flex;
            align-items: center;
            gap: 0.6rem;
            background: var(--info-box);
            border: 1px solid var(--border);
            border-radius: 10px;
            padding: 0.62rem 0.9rem;
            margin-top: 0.8rem;
            font-size: 0.86rem;
            color: var(--text-primary);
        }}

        /* Bottom Status Bar (Exact Mockup Footer) */
        .bottom-status-bar {{
            display: flex;
            align-items: center;
            flex-wrap: wrap;
            gap: 0.7rem;
            background: #071532;
            border: 1px solid rgba(96, 165, 250, 0.28);
            border-radius: 12px;
            padding: 0.65rem 1.15rem;
            margin-top: 1.25rem;
            color: #E2E8F0;
            font-size: 0.88rem;
        }}
        .status-sep {{
            color: rgba(148, 163, 184, 0.5);
        }}

        /* Legacy helper classes preserved for Analytics/About/Explorer pages */
        .hero-card {{
            background: linear-gradient(90deg, #061430 0%, #0B245A 60%, #071636 100%);
            border: 1px solid var(--border);
            border-radius: 16px;
            padding: 1.15rem 1.5rem;
            margin-bottom: 1.1rem;
        }}
        .hero-badge {{
            display: inline-block;
            padding: 0.2rem 0.68rem;
            border-radius: 999px;
            font-size: 0.72rem;
            font-weight: 700;
            letter-spacing: 0.05em;
            text-transform: uppercase;
            background: rgba(56, 189, 248, 0.16);
            color: #38BDF8;
            border: 1px solid rgba(56, 189, 248, 0.35);
            margin-bottom: 0.45rem;
        }}
        .hero-title {{
            font-size: 1.55rem;
            font-weight: 800;
            color: #FFFFFF;
            margin: 0 0 0.25rem 0;
        }}
        .hero-sub {{
            font-size: 0.90rem;
            color: #CBD5E1;
            margin: 0;
        }}
        .section-card {{
            background: var(--bg-card);
            border: 1px solid var(--border);
            border-radius: 14px;
            padding: 1.2rem 1.35rem;
            margin-bottom: 0.95rem;
        }}
        .kpi-card {{
            background: var(--bg-card);
            border: 1px solid var(--border);
            border-radius: 14px;
            padding: 1.05rem 1.2rem;
            height: 100%;
            min-height: 108px;
        }}
        .kpi-label {{
            font-size: 0.74rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            color: var(--text-muted);
        }}
        .kpi-value {{
            font-size: 1.7rem;
            font-weight: 800;
            color: var(--text-primary);
            margin-top: 0.22rem;
        }}
        .kpi-foot {{
            font-size: 0.78rem;
            color: var(--text-muted);
            margin-top: 0.25rem;
        }}
        .rec-panel-none {{
            background: rgba(56, 189, 248, 0.12);
            border: 1px solid rgba(56, 189, 248, 0.45);
            border-left: 5px solid #38BDF8;
            border-radius: 12px;
            padding: 1.05rem 1.25rem;
            color: var(--text-primary);
        }}
        .chip {{
            display: inline-block;
            padding: 0.26rem 0.72rem;
            border-radius: 999px;
            font-size: 0.78rem;
            font-weight: 600;
            margin: 0.15rem 0.22rem 0.15rem 0;
            background: rgba(29, 108, 246, 0.20);
            color: var(--text-primary);
            border: 1px solid rgba(96, 165, 250, 0.38);
        }}
        /* Vibrant blue pill buttons matching mockup Capture / Reset */
        .stButton > button {{
            border-radius: 999px !important;
            font-weight: 700 !important;
            border: 1px solid rgba(96, 165, 250, 0.40) !important;
            background: linear-gradient(90deg, #1D6CF6 0%, #2563EB 100%) !important;
            color: #FFFFFF !important;
            box-shadow: 0 6px 16px rgba(29, 108, 246, 0.35) !important;
            transition: transform 0.12s ease, box-shadow 0.15s ease !important;
        }}
        .stButton > button:hover {{
            transform: translateY(-1px) !important;
            box-shadow: 0 8px 22px rgba(56, 189, 248, 0.45) !important;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )
    _apply_matplotlib_palette(dark)
    return theme
