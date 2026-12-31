"""Reusable mockup UI components: Topbar, 4 Gradient KPIs, Result Cards, and Footer Bar."""

from __future__ import annotations

import base64
from io import BytesIO
from typing import Optional

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

import config
from application.container import create_model_repository
from domain.entities import RecognitionResult, RecognitionStatus
from infrastructure.roster import load_student_roster, resolve_student_identity, resolve_student_record

_GRAD_CAP_SVG = (
    '<svg width="32" height="32" viewBox="0 0 24 24" fill="none" stroke="#CBD5E1" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round">'
    '<path d="M22 10L12 5 2 10l10 5 10-5z" fill="rgba(203,213,225,0.22)"/>'
    '<path d="M6 12.5v5c0 1.4 2.7 2.5 6 2.5s6-1.1 6-2.5v-5"/>'
    '<path d="M22 10v6"/>'
    '</svg>'
)

_USER_AVATAR_SVG = (
    '<svg width="24" height="24" viewBox="0 0 24 24" fill="white">'
    '<circle cx="12" cy="8" r="4"/>'
    '<path d="M4 20c0-4 3.6-6.5 8-6.5s8 2.5 8 6.5"/>'
    '</svg>'
)


def _rgb_to_data_uri(rgb: Optional[np.ndarray]) -> str:
    if rgb is None or rgb.size == 0:
        return ""
    buf = BytesIO()
    Image.fromarray(rgb.astype(np.uint8)).save(buf, format="JPEG", quality=90)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"


def render_top_banner(title: str = config.APP_TITLE, subtitle: str = config.APP_SUBTITLE) -> None:
    """Render the exact mockup top header bar (single-line HTML prevents Markdown code blocks)."""
    html = (
        f'<div class="mockup-topbar">'
        f'<div>'
        f'<div class="topbar-title">{title}</div>'
        f'<div class="topbar-sub">{subtitle}</div>'
        f'</div>'
        f'<div class="topbar-right">'
        f'{_GRAD_CAP_SVG}'
        f'<div class="topbar-divider"></div>'
        f'<div style="text-align:left;line-height:1.25;">'
        f'<div style="font-size:0.95rem;font-weight:700;color:#FFFFFF;">Group 1</div>'
        f'<div style="font-size:0.78rem;color:#9FB4D6;">University Project</div>'
        f'</div>'
        f'<div class="topbar-avatar">{_USER_AVATAR_SVG}</div>'
        f'</div>'
        f'</div>'
    )
    st.markdown(html, unsafe_allow_html=True)


def render_hero(badge: str, title: str, subtitle: str) -> None:
    """Consistent mockup top banner for secondary pages (keeps existing call signature)."""
    render_top_banner(title=title.upper(), subtitle=subtitle)


def render_mockup_kpi_row(total_students: int) -> None:
    """Render the four responsive telemetry KPI cards with live session data."""
    attempts = int(st.session_state.get("session_attempts", 0))
    recognized_unique = len(st.session_state.get("session_recognized_ids", []))
    member_hits = int(st.session_state.get("session_member_hits", 0))
    success_rate = f"{(member_hits / attempts) * 100:.1f}%" if attempts > 0 else "—"

    cards = [
        ("mk-kpi-blue", "01", "Total Group 1 Students", str(total_students)),
        ("mk-kpi-green", "02", "Recognized Students", str(recognized_unique)),
        ("mk-kpi-purple", "03", "Recognition Attempts", str(attempts)),
        ("mk-kpi-gold", "04", "Success Rate", success_rate),
    ]
    card_html = "".join(
        f'<div class="mk-kpi {cls}">'
        f'<div class="mk-kpi-icon">{icon}</div>'
        f'<div class="mk-kpi-copy"><div class="mk-kpi-label">{label}</div>'
        f'<div class="mk-kpi-value">{value}</div></div>'
        f'</div>'
        for cls, icon, label, value in cards
    )
    st.markdown(f'<div class="telemetry-kpis">{card_html}</div>', unsafe_allow_html=True)


def render_kpi_card(label: str, value: str, foot: str = "", value_color: str = "") -> None:
    style_col = f"color:{value_color};" if value_color else ""
    st.markdown(
        f'<div class="kpi-card">'
        f'<div class="kpi-label">{label}</div>'
        f'<div class="kpi-value" style="{style_col}">{value}</div>'
        f'<div class="kpi-foot">{foot}</div>'
        f'</div>',
        unsafe_allow_html=True,
    )


def render_panel_header(title: str, icon: str = "📷", live_pill: bool = False) -> None:
    live_html = '<span class="live-badge"><span class="live-dot"></span>Live</span>' if live_pill else ""
    st.markdown(
        f'<div class="panel-header"><span>{icon}&nbsp;&nbsp;{title}</span>{live_html}</div>',
        unsafe_allow_html=True,
    )


def render_bottom_status_bar() -> None:
    """Render model status plus color-coded operating threshold ranges."""
    repo = create_model_repository()
    if repo.exists():
        meta = repo.load_metadata()
        status_html = '<span style="color:#38BDF8;font-weight:700;">✔ System Status:</span> <span style="color:#4ADE80;font-weight:700;">Ready</span>'
        clf_label = meta.classifier_type.upper().replace("_", " ") if meta else "—"
        mem_pct = int(round(float(getattr(meta, "default_member_threshold", config.DEFAULT_MEMBER_THRESHOLD) if meta else config.DEFAULT_MEMBER_THRESHOLD) * 100))
        near_pct = int(round(float(getattr(meta, "default_near_match_threshold", config.DEFAULT_NEAR_MATCH_THRESHOLD) if meta else config.DEFAULT_NEAR_MATCH_THRESHOLD) * 100))
        model_html = f"Model: <b>ArcFace ({config.INSIGHTFACE_MODEL_NAME})</b> + {clf_label}"
        threshold_html = (
            f'<span class="threshold-pill threshold-member">{mem_pct}–100% Member</span>'
            f'<span class="threshold-pill threshold-near">{near_pct}–{mem_pct - 0.01:.2f}% Near Match</span>'
        )
    else:
        status_html = '<span style="color:#F59E0B;font-weight:700;">● System Status: Untrained</span>'
        model_html = f"Model: ArcFace ({config.INSIGHTFACE_MODEL_NAME})"
        threshold_html = '<span class="threshold-pill threshold-pending">Run Model Training to activate thresholds</span>'

    st.markdown(
        f'<div class="bottom-status-bar">'
        f'<span>{status_html}</span>'
        f'<span class="status-sep"></span>'
        f'<span>{model_html}</span>'
        f'<div class="threshold-strip">{threshold_html}</div>'
        f'</div>',
        unsafe_allow_html=True,
    )


def render_no_face_panel(hint: str = "Please upload or capture a clearer, front-facing photo with good lighting.") -> None:
    st.markdown(
        f'<div class="rec-panel-none">'
        f'<div style="font-size:0.75rem;font-weight:700;letter-spacing:0.06em;opacity:0.85;">STATUS</div>'
        f'<div style="font-size:1.35rem;font-weight:800;margin:0.15rem 0;">FACE NOT DETECTED</div>'
        f'<div style="font-size:0.90rem;opacity:0.9;">{hint}</div>'
        f'</div>',
        unsafe_allow_html=True,
    )


def build_recognition_roster_rows(
    results: list[RecognitionResult],
    roster: Optional[dict[str, dict[str, str]]] = None,
) -> list[dict[str, str]]:
    """Build one table row per matched identity and one aggregate unmatched row."""
    data = roster if roster is not None else load_student_roster()
    matched: dict[str, RecognitionResult] = {}
    unmatched_count = 0

    for result in results:
        if result.status not in (RecognitionStatus.RECOGNIZED, RecognitionStatus.NEAR_MATCH):
            unmatched_count += 1
            continue
        key = result.predicted_identity.casefold()
        current = matched.get(key)
        rank = (
            1 if result.status == RecognitionStatus.RECOGNIZED else 0,
            result.similarity_score,
            result.calibrated_probability if result.calibrated_probability is not None else -1.0,
        )
        current_rank = (
            1 if current and current.status == RecognitionStatus.RECOGNIZED else 0,
            current.similarity_score if current else -1.0,
            current.calibrated_probability if current and current.calibrated_probability is not None else -1.0,
        )
        if current is None or rank > current_rank:
            matched[key] = result

    rows: list[dict[str, str]] = []
    for result in matched.values():
        record = resolve_student_record(result.predicted_identity, data)
        if record:
            rows.append(
                {
                    "NO": record["NO"] or "-",
                    "Name": record["Name"] or result.predicted_identity,
                    "Id": record["Id"] or "-",
                    "Group": record["Group"] or "Group 1 Student",
                    "Status": "Recognized" if result.status == RecognitionStatus.RECOGNIZED else "Near Match",
                    "Confidence": f"{result.similarity_score * 100:.1f}%",
                }
            )
        else:
            rows.append(
                {
                    "NO": "-",
                    "Name": result.full_name.strip() or result.predicted_identity,
                    "Id": "N/A",
                    "Group": "Other",
                    "Status": "Recognized" if result.status == RecognitionStatus.RECOGNIZED else "Near Match",
                    "Confidence": f"{result.similarity_score * 100:.1f}%",
                }
            )

    def _row_order(row: dict[str, str]) -> tuple[int, int, str]:
        try:
            return (0, int(row["NO"]), row["Name"].casefold())
        except ValueError:
            return (1, 0, row["Name"].casefold())

    rows.sort(key=_row_order)
    if unmatched_count:
        rows.append(
            {
                "NO": "-",
                "Name": "Not A Group 1 student",
                "Id": "-",
                "Group": "Unmatched",
                "Status": f"Unmatched ({unmatched_count} face(s))",
                "Confidence": "-",
            }
        )
    return rows


def render_recognition_roster_table(results: list[RecognitionResult]) -> None:
    """Render the canonical Group 1 roster table for a set of face results."""
    rows = build_recognition_roster_rows(results)
    st.dataframe(
        pd.DataFrame(rows, columns=["NO", "Name", "Id", "Group", "Status", "Confidence"]),
        hide_index=True,
        use_container_width=True,
    )


def render_recognition_cards(
    results: list[RecognitionResult],
    show_details_expander: bool = True,
    show_debug_match: bool = False,
) -> None:
    """Render mockup-matched 3-tier Group 1 recognition result cards.

    - Tier 1 (>= member thr): GROUP 1 MEMBER – RECOGNIZED (green pill + ID + Full Name + Sim bar)
    - Tier 2 (near .. < mem): NEAR MATCH (amber pill, manual review recommended)
    - Tier 3 (< near thr):    NOT A GROUP 1 MEMBER (red pill, NO student ID or name leaked unless debug on)
    """
    if not results:
        render_no_face_panel()
        return

    roster = load_student_roster()

    for idx, res in enumerate(results, start=1):
        sim_pct = max(0.0, min(100.0, res.similarity_score * 100.0))
        prob_str = f"{res.calibrated_probability * 100:.1f}%" if res.calibrated_probability is not None else "—"
        sim_conf_str = f"{res.similarity_confidence * 100:.1f}%" if res.similarity_confidence is not None else "—"
        det_str = f"{res.face.det_score:.3f}" if res.face else "—"
        portrait_uri = _rgb_to_data_uri(res.face.crop_rgb if res.face else None)
        portrait_html = (
            f'<img src="{portrait_uri}" class="res-portrait" alt="Face #{idx}"/>'
            if portrait_uri
            else '<div class="res-portrait" style="display:flex;align-items:center;justify-content:center;background:#0F234E;color:#94A3B8;">No Crop</div>'
        )
        roster_record = resolve_student_record(res.predicted_identity, roster)
        sid, fname = resolve_student_identity(res.predicted_identity, roster)
        name_display = roster_record.get("Name") or res.full_name or fname
        sid_display = roster_record.get("Id") or res.student_id or sid or "N/A"

        if res.status == RecognitionStatus.RECOGNIZED:
            is_group_member = bool(roster_record)
            pill_cls, pill_icon = "tier-member", "✔"
            pill_text = "GROUP 1 MEMBER" if is_group_member else "OTHER IDENTITY"
            bar_cls = "sim-bar-fill-green"
            membership_text = "GROUP 1 MEMBER" if is_group_member else "OTHER"
            membership_color = "#4ADE80" if is_group_member else "#FBBF24"
            rows_html = (
                f'<div class="res-row">👤 <span class="lbl">Student ID:</span> <b>{sid_display}</b></div>'
                f'<div class="res-row">🪪 <span class="lbl">Full Student Name:</span> <b>{name_display}</b></div>'
                f'<div class="res-row">🟢 <span class="lbl">Group Membership Status:</span> <b style="color:{membership_color};">{membership_text}</b></div>'
                f'<div class="res-row">🏅 <span class="lbl">Match Tier:</span> <b>Strong Match</b> (≥ {res.member_threshold_used * 100:.0f}%)</div>'
                f'<div class="res-row">📊 <span class="lbl">ArcFace Similarity:</span> <b>{sim_pct:.2f}%</b> ({res.similarity_score:.4f})</div>'
                f'<div class="res-row" style="font-size:0.84rem;opacity:0.88;">'
                f'🎯 Calibrated Conf: <b>{sim_conf_str}</b> · Classifier Prob: <b>{prob_str}</b> · Det: <b>{det_str}</b></div>'
            )
            info_msg = (
                "High-confidence match to a registered Group 1 student."
                if is_group_member
                else "Recognized identity is not listed in the Group 1 roster."
            )
            info_icon = "ℹ️"
        elif res.status == RecognitionStatus.NEAR_MATCH:
            is_group_member = bool(roster_record)
            pill_cls, pill_icon = "tier-near", "⚠"
            pill_text = "GROUP 1 MEMBER (NEAR MATCH)" if is_group_member else "OTHER IDENTITY (NEAR MATCH)"
            bar_cls = "sim-bar-fill-amber"
            membership_text = "GROUP 1 MEMBER" if is_group_member else "OTHER"
            membership_color = "#FBBF24"
            rows_html = (
                f'<div class="res-row">👤 <span class="lbl">Student ID:</span> <b>{sid_display}</b></div>'
                f'<div class="res-row">🪪 <span class="lbl">Full Student Name:</span> <b>{name_display}</b></div>'
                f'<div class="res-row">🟡 <span class="lbl">Group Membership Status:</span> <b style="color:{membership_color};">{membership_text}</b></div>'
                f'<div class="res-row">📏 <span class="lbl">Match Tier:</span> <b>Near Match</b> ({res.near_match_threshold_used * 100:.0f}%–{(res.member_threshold_used - 0.0001) * 100:.2f}%)</div>'
                f'<div class="res-row">📊 <span class="lbl">ArcFace Similarity:</span> <b>{sim_pct:.2f}%</b> ({res.similarity_score:.4f})</div>'
                f'<div class="res-row" style="font-size:0.84rem;opacity:0.88;">'
                f'🎯 Calibrated Conf: <b>{sim_conf_str}</b> · Classifier Prob: <b>{prob_str}</b> · Det: <b>{det_str}</b></div>'
            )
            info_msg = (
                "The detected face matches a registered Group 1 member, but at a borderline similarity score. "
                "Manual verification or better lighting/front-facing pose is recommended."
                if is_group_member
                else "This model identity is not listed in the Group 1 roster."
            )
            info_icon = "⚠️"
        else:
            pill_cls, pill_icon, pill_text = "tier-unknown", "✕", "NOT A GROUP 1 MEMBER"
            bar_cls = "sim-bar-fill-red"
            debug_line = ""
            if show_debug_match:
                debug_line = (
                    f'<div class="res-row" style="font-size:0.83rem;color:#FCD34D;">'
                    f'🛠 Closest matching Group 1 student (debug only): <b>{res.nearest_registered_identity}</b></div>'
                )
            rows_html = (
                f'<div class="res-row">🔴 <span class="lbl">Group Membership Status:</span> <b style="color:#F87171;">NOT A GROUP 1 MEMBER</b></div>'
                f'<div class="res-row">📊 <span class="lbl">ArcFace Similarity:</span> <b>{sim_pct:.2f}%</b> ({res.similarity_score:.4f})</div>'
                f'<div class="res-row" style="font-size:0.84rem;opacity:0.88;">'
                f'🎯 Threshold: <b>{res.near_match_threshold_used * 100:.0f}%</b> · Calibrated Conf: <b>{sim_conf_str}</b> · Det: <b>{det_str}</b></div>'
                f'{debug_line}'
            )
            info_msg = "This person does not match any registered Group 1 student."
            info_icon = "ℹ️"

        quality_html = (
            f'<div style="font-size:0.78rem;color:#FCD34D;margin-top:0.35rem;">💡 Image quality note: {res.quality_note}</div>'
            if res.quality_note
            else ""
        )

        st.markdown(
            f'<div class="res-card">'
            f'<div class="res-flex">{portrait_html}<div class="res-details">'
            f'<div class="tier-pill {pill_cls}">{pill_icon}&nbsp;&nbsp;{pill_text}</div>'
            f'{rows_html}</div></div>'
            f'<div class="sim-bar-wrap">'
            f'<div class="sim-bar-track"><div class="{bar_cls}" style="width:{sim_pct:.2f}%;"></div></div>'
            f'<div class="sim-bar-pct">{sim_pct:.2f}%</div></div>'
            f'<div class="res-info-box">{info_icon}&nbsp;&nbsp;<span>{info_msg}</span></div>'
            f'{quality_html}</div>',
            unsafe_allow_html=True,
        )

        if show_details_expander and res.all_identity_scores:
            allow_table = (res.status != RecognitionStatus.UNKNOWN_PERSON) or show_debug_match
            if allow_table:
                with st.expander(f"Compare Face #{idx} against all {len(res.all_identity_scores)} registered identities"):
                    rows = [
                        {
                            "Identity": name,
                            "Top-K Cosine Sim (%)": round(s["topk_similarity"] * 100, 2),
                            "Max Cosine Sim (%)": round(s["max_similarity"] * 100, 2),
                            "Centroid Sim (%)": round(s["centroid_similarity"] * 100, 2),
                            "Classifier Prob (%)": round(s["calibrated_probability"] * 100, 2),
                        }
                        for name, s in res.all_identity_scores.items()
                    ]
                    df = pd.DataFrame(rows).sort_values("Top-K Cosine Sim (%)", ascending=False)
                    st.dataframe(df, hide_index=True, use_container_width=True)
