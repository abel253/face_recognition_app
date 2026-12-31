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

_NAV_ITEMS: list[tuple[str, str, str]] = [
    ("overview", "Overview", "⌂"),
    ("face_recognition", "Face Recognition", "◉"),
    ("live_camera", "Live Camera", "◎"),
    ("dataset_explorer", "Dataset Explorer", "▦"),
    ("model_training", "Model Training", "⚙"),
    ("model_analytics", "Model Analytics", "▥"),
    ("evaluation_report", "Evaluation Report", "▤"),
    ("about_project", "About Project", "ⓘ"),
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
                "figure.facecolor": "#0B1120",
                "axes.facecolor": "#111827",
                "axes.edgecolor": "#334155",
                "axes.labelcolor": "#E2E8F0",
                "text.color": "#F1F5F9",
                "xtick.color": "#CBD5E1",
                "ytick.color": "#CBD5E1",
                "grid.color": "#243247",
                "savefig.facecolor": "#111827",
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


def navigate_to_page(page_key: str) -> None:
    """Select a page in the in-place navbar without changing the browser URL."""
    valid_pages = {item[0] for item in _NAV_ITEMS}
    if page_key not in valid_pages:
        raise ValueError(f"Unknown FaceID AI page: {page_key}")
    st.session_state["active_page"] = page_key


def render_app_shell() -> str:
    """Render the shared fixed navbar and return the active theme."""
    init_app_state()

    page_keys = [item[0] for item in _NAV_ITEMS]
    if st.session_state.get("active_page") not in page_keys:
        st.session_state["active_page"] = "overview"

    theme = st.session_state.get("ui_theme", config.DEFAULT_THEME)
    dark = theme == "dark"
    repo = create_model_repository()
    status_text = "Ready" if repo.exists() else "Model not trained"
    page_labels = {item[0]: f"{item[2]} {item[1]}" for item in _NAV_ITEMS}
    navbar_html = (
        '<nav class="telemetry-navbar" aria-label="Main navigation">'
        '<span class="telemetry-brand" aria-label="FaceID AI">'
        f'<span class="telemetry-logo">{_FACE_LOGO_SVG}</span>'
        '<span class="telemetry-brand-name">FaceID <b>AI</b></span></span>'
        f'<span class="telemetry-status"><i></i>{status_text}</span>'
        '</nav>'
    )

    if dark:
        css_vars = """
        --bg-main: #0B1120;
        --bg-main-glow: radial-gradient(circle at 78% 0%, rgba(59, 130, 246, 0.12) 0%, rgba(11, 17, 32, 0) 42%);
        --bg-sidebar: #0B1120;
        --bg-card: #111827;
        --bg-card-header: #1E293B;
        --bg-card-elev: #1E293B;
        --border: rgba(51, 65, 85, 0.88);
        --border-strong: rgba(59, 130, 246, 0.56);
        --text-primary: #F8FAFC;
        --text-muted: #94A3B8;
        --cyan: #38BDF8;
        --blue: #3B82F6;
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

        #MainMenu, footer, header[data-testid="stHeader"] {{
            display: none !important;
        }}
        [data-testid="stSidebar"], [data-testid="stSidebarCollapsedControl"] {{
            display: none !important;
        }}
        .stApp {{
            background: var(--bg-main-glow), var(--bg-main) !important;
            color: var(--text-primary);
            min-height: 100vh;
        }}
        .block-container {{
            padding: 4.7rem 1.65rem 2rem !important;
            max-width: 1560px;
        }}
        .st-key-navbar-shell {{
            position: fixed;
            inset: 0 0 auto 0;
            z-index: 9999;
            height: 68px;
            overflow: visible;
            background: rgba(11, 17, 32, 0.88);
            border-bottom: 1px solid rgba(51, 65, 85, 0.82);
            box-shadow: 0 10px 30px rgba(2, 6, 23, 0.32);
            backdrop-filter: blur(12px);
            -webkit-backdrop-filter: blur(12px);
        }}
        .st-key-navbar-shell [data-testid="stVerticalBlock"] {{
            gap: 0 !important;
            overflow: visible !important;
        }}
        .telemetry-navbar {{
            position: absolute;
            inset: 0;
            z-index: 0;
            display: flex;
            align-items: center;
            gap: 0.85rem;
            height: 68px;
            padding: 0 1.2rem;
        }}
        .telemetry-brand {{
            display: inline-flex;
            align-items: center;
            gap: 0.55rem;
            color: #F8FAFC !important;
            text-decoration: none !important;
            white-space: nowrap;
            flex: 0 0 auto;
        }}
        .telemetry-logo, .telemetry-logo svg {{
            display: block;
            width: 34px;
            height: 34px;
        }}
        .telemetry-brand-name {{
            font-size: 1.05rem;
            font-weight: 800;
            letter-spacing: -0.035em;
        }}
        .telemetry-brand-name b {{
            color: #60A5FA;
        }}
        .telemetry-status {{
            display: inline-flex;
            align-items: center;
            gap: 0.4rem;
            flex: 0 0 auto;
            color: #BBF7D0;
            background: rgba(34, 197, 94, 0.10);
            border: 1px solid rgba(34, 197, 94, 0.23);
            border-radius: 999px;
            padding: 0.27rem 0.58rem;
            font-size: 0.69rem;
            font-weight: 700;
            white-space: nowrap;
        }}
        .telemetry-status i {{
            width: 7px;
            height: 7px;
            border-radius: 50%;
            background: #4ADE80;
            box-shadow: 0 0 9px rgba(74, 222, 128, 0.75);
        }}
        .st-key-navbar-links {{
            position: absolute;
            z-index: 2;
            top: 50%;
            left: 18.5rem;
            right: 7rem;
            width: auto !important;
            transform: translateY(-50%);
            min-width: 0;
        }}
        .st-key-navbar-links [data-testid="stRadio"] {{
            margin: 0;
        }}
        .st-key-navbar-links [role="radiogroup"] {{
            display: flex;
            flex-wrap: nowrap;
            align-items: center;
            gap: 0.12rem;
            overflow-x: auto;
            overflow-y: hidden;
            scrollbar-width: none;
        }}
        .st-key-navbar-links [role="radiogroup"]::-webkit-scrollbar {{
            display: none;
        }}
        .st-key-navbar-links [role="radiogroup"] label {{
            display: inline-flex !important;
            flex: 0 0 auto;
            align-items: center;
            min-height: 34px;
            margin: 0 !important;
            padding: 0.42rem 0.58rem;
            border-radius: 9px;
            color: #A8B5C9 !important;
            white-space: nowrap;
            cursor: pointer;
            transition: color 0.16s ease, background 0.16s ease, box-shadow 0.16s ease;
        }}
        .st-key-navbar-links [role="radiogroup"] label > div {{
            display: inline-flex !important;
            align-items: center;
            gap: 0 !important;
        }}
        .st-key-navbar-links [role="radiogroup"] label > div > div:first-child {{
            display: none !important;
        }}
        .st-key-navbar-links [role="radiogroup"] label:hover {{
            color: #F8FAFC !important;
            background: rgba(30, 41, 59, 0.88);
        }}
        .st-key-navbar-links [role="radiogroup"] label:has(input:checked) {{
            color: #FFFFFF !important;
            background: rgba(59, 130, 246, 0.19);
            box-shadow: inset 0 0 0 1px rgba(59, 130, 246, 0.42), 0 0 18px rgba(59, 130, 246, 0.16);
        }}
        .st-key-navbar-links [role="radiogroup"] label p {{
            margin: 0 !important;
            color: inherit !important;
            font-size: 0.72rem !important;
            font-weight: 650 !important;
            line-height: 1 !important;
        }}
        .st-key-navbar-links [role="radiogroup"] label input {{
            display: none !important;
        }}
        .telemetry-links {{
            display: flex;
            align-items: center;
            gap: 0.18rem;
            flex: 1 1 auto;
            min-width: 0;
            margin: 0 7.6rem 0 0.2rem;
            overflow-x: auto;
            overflow-y: hidden;
            scrollbar-width: none;
        }}
        .telemetry-links::-webkit-scrollbar {{
            display: none;
        }}
        .telemetry-link {{
            display: inline-flex;
            align-items: center;
            gap: 0.34rem;
            flex: 0 0 auto;
            padding: 0.53rem 0.63rem;
            border-radius: 9px;
            color: #A8B5C9 !important;
            font-size: 0.72rem;
            font-weight: 650;
            line-height: 1;
            text-decoration: none !important;
            white-space: nowrap;
            transition: color 0.16s ease, background 0.16s ease, box-shadow 0.16s ease;
        }}
        .telemetry-link:hover {{
            color: #F8FAFC !important;
            background: rgba(30, 41, 59, 0.88);
        }}
        .telemetry-link.is-active {{
            color: #FFFFFF !important;
            background: rgba(59, 130, 246, 0.19);
            box-shadow: inset 0 0 0 1px rgba(59, 130, 246, 0.42), 0 0 18px rgba(59, 130, 246, 0.16);
        }}
        .telemetry-link-icon {{
            color: #60A5FA;
            font-size: 0.88rem;
            line-height: 0.8;
        }}
        .st-key-theme-control {{
            position: absolute;
            z-index: 10001;
            top: 4.75rem;
            right: 0.85rem;
            width: 94px;
            margin: 0;
            padding: 0.08rem 0.45rem;
            border: 1px solid rgba(51, 65, 85, 0.9);
            border-radius: 10px;
            background: rgba(17, 24, 39, 0.92);
            backdrop-filter: blur(12px);
        }}
        .st-key-theme-control [data-testid="stToggle"] {{
            min-height: 28px;
        }}
        .st-key-theme-control [data-testid="stToggle"] label p {{
            color: #CBD5E1 !important;
            font-size: 0.70rem !important;
            font-weight: 650 !important;
            white-space: nowrap;
        }}
        @media (max-width: 1120px) {{
            .telemetry-navbar {{ gap: 0.5rem; padding: 0 0.7rem; }}
            .st-key-navbar-links {{ left: 15rem; right: 6.4rem; width: auto !important; }}
            .st-key-navbar-links [role="radiogroup"] label {{ padding: 0.4rem 0.4rem; }}
            .st-key-navbar-links [role="radiogroup"] label p {{ font-size: 0.67rem !important; }}
            .st-key-navbar-links [role="radiogroup"] {{ scrollbar-width: thin; scrollbar-color: #334155 transparent; }}
            .st-key-navbar-links [role="radiogroup"]::-webkit-scrollbar {{ display: block; height: 2px; }}
            .st-key-navbar-links [role="radiogroup"]::-webkit-scrollbar-thumb {{ background: #334155; border-radius: 2px; }}
            .st-key-navbar-links [role="radiogroup"]::-webkit-scrollbar-button {{ display: none; width: 0; }}
            .block-container {{ padding-left: 1rem !important; padding-right: 1rem !important; }}
        }}
        @media (max-width: 760px) {{
            .telemetry-brand-name {{ display: none; }}
            .telemetry-navbar {{ gap: 0.4rem; }}
            .telemetry-status {{ padding: 0.24rem 0.42rem; }}
            .st-key-navbar-links {{ left: 7rem; right: 0.3rem; width: auto !important; }}
            .st-key-navbar-links [role="radiogroup"] {{ scrollbar-width: thin; scrollbar-color: #334155 transparent; }}
            .st-key-navbar-links [role="radiogroup"]::-webkit-scrollbar {{ display: block; height: 2px; }}
            .st-key-navbar-links [role="radiogroup"]::-webkit-scrollbar-thumb {{ background: #334155; border-radius: 2px; }}
            .st-key-navbar-links [role="radiogroup"]::-webkit-scrollbar-button {{ display: none; width: 0; }}
            .st-key-theme-control {{ top: 4.75rem; right: 0.4rem; }}
            .block-container {{ padding-top: 4.7rem !important; }}
            .mockup-topbar {{ min-height: 74px; }}
            .mockup-topbar .topbar-right {{ display: none; }}
            .topbar-title {{
                font-size: clamp(0.72rem, 3.8vw, 1.05rem);
                white-space: nowrap;
            }}
            .topbar-sub {{ font-size: 0.68rem; }}
        }}

        /* Compact dashboard hero */
        .mockup-topbar {{
            display: flex;
            justify-content: space-between;
            align-items: center;
            gap: 0.8rem;
            background: linear-gradient(110deg, #111827, #142137);
            border: 1px solid #334155;
            border-left: 3px solid #3B82F6;
            border-radius: 14px;
            padding: 0.78rem 1.1rem;
            margin-bottom: 0.9rem;
            box-shadow: 0 12px 28px rgba(2, 6, 23, 0.22);
        }}
        .topbar-title {{
            font-size: clamp(1.05rem, 1.6vw, 1.38rem);
            font-weight: 800;
            letter-spacing: 0.01em;
            color: #FFFFFF;
            line-height: 1.18;
            margin: 0;
        }}
        .topbar-sub {{
            font-size: 0.78rem;
            font-weight: 500;
            color: #94A3B8;
            margin-top: 0.22rem;
        }}
        .topbar-right {{
            display: flex;
            align-items: center;
            gap: 0.65rem;
            white-space: nowrap;
        }}
        .topbar-divider {{
            width: 1px;
            height: 28px;
            background: #334155;
        }}
        .topbar-avatar {{
            width: 36px;
            height: 36px;
            border-radius: 50%;
            background: linear-gradient(135deg, #3B82F6, #38BDF8);
            display: flex;
            align-items: center;
            justify-content: center;
            box-shadow: 0 4px 14px rgba(56, 189, 248, 0.35);
        }}

        /* Responsive telemetry KPI grid */
        .telemetry-kpis {{
            display: grid;
            grid-template-columns: repeat(4, minmax(0, 1fr));
            gap: 0.8rem;
            margin: 0.4rem 0 0.85rem;
        }}
        .mk-kpi {{
            display: flex;
            align-items: center;
            gap: 0.72rem;
            min-width: 0;
            min-height: 84px;
            padding: 0.85rem 0.95rem;
            border: 1px solid #334155;
            border-left: 3px solid var(--kpi-accent);
            border-radius: 12px;
            background: linear-gradient(145deg, #111827, #141F31);
            box-shadow: 0 8px 20px rgba(2, 6, 23, 0.18);
            transition: border-color 0.16s ease, transform 0.16s ease, box-shadow 0.16s ease;
        }}
        .mk-kpi:hover {{
            transform: translateY(-2px);
            border-color: var(--kpi-accent);
            box-shadow: 0 12px 25px rgba(2, 6, 23, 0.30), 0 0 18px color-mix(in srgb, var(--kpi-accent) 15%, transparent);
        }}
        .mk-kpi-blue   {{ --kpi-accent: #3B82F6; }}
        .mk-kpi-green  {{ --kpi-accent: #22C55E; }}
        .mk-kpi-purple {{ --kpi-accent: #A78BFA; }}
        .mk-kpi-gold   {{ --kpi-accent: #F59E0B; }}
        .mk-kpi-icon {{
            width: 42px;
            height: 42px;
            border-radius: 10px;
            background: rgba(148, 163, 184, 0.10);
            color: var(--kpi-accent);
            display: flex;
            align-items: center;
            justify-content: center;
            flex-shrink: 0;
        }}
        .mk-kpi-label {{
            font-size: clamp(0.65rem, 0.75vw, 0.76rem);
            font-weight: 600;
            color: #94A3B8;
            line-height: 1.2;
            white-space: nowrap;
        }}
        .mk-kpi-value {{
            font-size: clamp(1.35rem, 2vw, 1.8rem);
            font-weight: 800;
            color: #FFFFFF;
            line-height: 1.1;
            margin-top: 0.15rem;
            white-space: nowrap;
        }}
        @media (max-width: 900px) {{
            .telemetry-kpis {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }}
        }}
        @media (max-width: 520px) {{
            .telemetry-kpis {{ gap: 0.55rem; }}
            .mk-kpi {{ padding: 0.62rem 0.42rem; gap: 0.36rem; }}
            .mk-kpi-icon {{ width: 28px; height: 28px; font-size: 0.68rem; }}
            .mk-kpi-label {{ font-size: 0.52rem; }}
            .mk-kpi-value {{ font-size: 1.12rem; }}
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
            background: #1E293B;
            padding: 0.68rem 0.85rem;
            border: 1px solid #334155;
            color: #F8FAFC;
            font-weight: 700;
            font-size: 0.93rem;
            border-radius: 10px;
            margin-bottom: 0.65rem;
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
            gap: 0.65rem;
            background: #111827;
            border: 1px solid #334155;
            border-radius: 12px;
            padding: 0.72rem 0.9rem;
            margin-top: 1rem;
            color: #E2E8F0;
            font-size: 0.78rem;
        }}
        .status-sep {{
            width: 1px;
            height: 20px;
            background: #334155;
        }}
        .threshold-strip {{
            display: flex;
            align-items: center;
            flex-wrap: wrap;
            gap: 0.4rem;
            margin-left: auto;
        }}
        .threshold-pill {{
            display: inline-flex;
            align-items: center;
            padding: 0.32rem 0.62rem;
            border-radius: 999px;
            font-size: 0.70rem;
            font-weight: 700;
            white-space: nowrap;
        }}
        .threshold-member {{
            color: #86EFAC;
            background: rgba(34, 197, 94, 0.10);
            border: 1px solid rgba(34, 197, 94, 0.25);
        }}
        .threshold-near {{
            color: #FCD34D;
            background: rgba(245, 158, 11, 0.10);
            border: 1px solid rgba(245, 158, 11, 0.24);
        }}
        .threshold-pending {{
            color: #CBD5E1;
            background: rgba(148, 163, 184, 0.08);
            border: 1px solid #334155;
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
        .st-key-overview-bento-grid [data-testid="stColumn"],
        .st-key-overview-bento-grid [data-testid="column"] {{
            min-width: 0;
            padding: 0.85rem 0.95rem;
            background: #111827;
            border: 1px solid #334155;
            border-radius: 14px;
            box-shadow: 0 10px 24px rgba(2, 6, 23, 0.16);
        }}
        .st-key-overview-bento-grid [data-testid="stColumn"] > div,
        .st-key-overview-bento-grid [data-testid="column"] > div {{
            gap: 0.55rem;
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
            display: inline-flex;
            align-items: center;
            padding: 0.38rem 0.72rem;
            border-radius: 999px;
            font-size: 0.78rem;
            font-weight: 600;
            background: #111827;
            color: #CBD5E1;
            border: 1px solid #334155;
            transition: border-color 0.16s ease, color 0.16s ease, transform 0.16s ease;
        }}
        .chip:hover {{
            color: #FFFFFF;
            border-color: #3B82F6;
            transform: translateY(-1px);
        }}
        .student-chip-grid {{
            display: flex;
            flex-wrap: wrap;
            gap: 0.42rem;
            margin: 0.25rem 0 0.9rem;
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
    with st.container(key="navbar-shell"):
        st.markdown(navbar_html, unsafe_allow_html=True)
        with st.container(key="navbar-links"):
            st.radio(
                "Main navigation",
                options=page_keys,
                format_func=lambda key: page_labels[key],
                key="active_page",
                horizontal=True,
                label_visibility="collapsed",
            )
        with st.container(key="theme-control"):
            is_dark = st.toggle("Dark", value=dark, key="global_theme_toggle")
    new_theme = "dark" if is_dark else "light"
    if new_theme != theme:
        st.session_state["ui_theme"] = new_theme
        st.rerun()

    _apply_matplotlib_palette(dark)
    return theme


st.markdown('''<style>
/* Fix Streamlit file_uploader button & dropzone contrast in Dark mode */
[data-testid="stFileUploader"] section {
    background-color: #111827 !important;
    border: 1px dashed #38bdf8 !important;
    color: #e2e8f0 !important;
}
[data-testid="stFileUploader"] section small,
[data-testid="stFileUploader"] section span,
[data-testid="stFileUploader"] section div {
    color: #cbd5e1 !important;
}
[data-testid="stFileUploader"] button {
    background-color: #1d6cf6 !important;
    color: #ffffff !important;
    border: 1px solid #3b82f6 !important;
    opacity: 1 !important;
}
</style>''', unsafe_allow_html=True)
