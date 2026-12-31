"""Reusable UI components for KPI cards, hero banners, and 3-state RecognitionResult panels."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from domain.entities import RecognitionResult, RecognitionStatus


def render_hero(badge: str, title: str, subtitle: str) -> None:
    st.markdown(
        f"""
        <div class="hero-card">
          <div class="hero-badge">{badge}</div>
          <div class="hero-title">{title}</div>
          <p class="hero-sub">{subtitle}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_kpi_card(label: str, value: str, foot: str = "", value_color: str = "") -> None:
    style_col = f"color:{value_color};" if value_color else ""
    st.markdown(
        f"""
        <div class="kpi-card">
          <div class="kpi-label">{label}</div>
          <div class="kpi-value" style="{style_col}">{value}</div>
          <div class="kpi-foot">{foot}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_no_face_panel(hint: str = "Please upload or capture a clearer, front-facing photo with good lighting.") -> None:
    st.markdown(
        f"""
        <div class="rec-panel-none">
          <div style="font-size:0.76rem;font-weight:700;letter-spacing:0.06em;opacity:0.85;">STATUS</div>
          <div style="font-size:1.5rem;font-weight:800;margin:0.15rem 0;">FACE NOT DETECTED</div>
          <div style="font-size:0.92rem;opacity:0.9;">{hint}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_recognition_cards(results: list[RecognitionResult], show_details_expander: bool = True) -> None:
    """Render polished result cards for every detected face (RECOGNIZED or UNKNOWN PERSON)."""
    if not results:
        render_no_face_panel()
        return

    for idx, res in enumerate(results, start=1):
        is_known = res.status == RecognitionStatus.RECOGNIZED
        panel_cls = "rec-panel-ok" if is_known else "rec-panel-unknown"
        status_label = "RECOGNIZED" if is_known else "UNKNOWN PERSON"
        headline = res.predicted_identity.upper() if is_known else "UNKNOWN PERSON"
        prob_str = f"{res.calibrated_probability * 100:.1f}%" if res.calibrated_probability is not None else "—"
        det_str = f"{res.face.det_score:.3f}" if res.face else "—"

        c_crop, c_body = st.columns([0.22, 0.78])
        with c_crop:
            if res.face is not None and res.face.crop_rgb is not None:
                st.image(res.face.crop_rgb, caption=f"Face #{idx}", width="stretch")
        with c_body:
            st.markdown(
                f"""
                <div class="{panel_cls}">
                  <div style="display:flex;justify-content:space-between;align-items:flex-start;flex-wrap:wrap;gap:0.75rem;">
                    <div>
                      <div style="font-size:0.74rem;font-weight:700;letter-spacing:0.06em;opacity:0.85;">
                        FACE #{idx} · {status_label}
                      </div>
                      <div style="font-size:1.65rem;font-weight:800;margin:0.15rem 0;">
                        {headline}
                      </div>
                      <div style="font-size:0.84rem;opacity:0.9;">
                        Nearest registered identity: <b>{res.nearest_registered_identity}</b>
                      </div>
                    </div>
                    <div style="text-align:right;font-size:0.86rem;line-height:1.55;">
                      <div><b>ArcFace Similarity (Top-K):</b> {res.similarity_score:.3f}</div>
                      <div><b>Acceptance Threshold:</b> {res.similarity_threshold_used:.2f}</div>
                      <div><b>Calibrated Prob:</b> {prob_str} · <b>Det:</b> {det_str}</div>
                    </div>
                  </div>
                  <div style="font-size:0.82rem;margin-top:0.55rem;opacity:0.88;">
                    {res.decision_reason}
                  </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            if show_details_expander and res.all_identity_scores:
                with st.expander(f"Compare Face #{idx} against all {len(res.all_identity_scores)} registered identities"):
                    rows = [
                        {
                            "Identity": name,
                            "Top-K Cosine Sim": s["topk_similarity"],
                            "Max Cosine Sim": s["max_similarity"],
                            "Centroid Sim": s["centroid_similarity"],
                            "Calibrated Prob (%)": round(s["calibrated_probability"] * 100, 2),
                        }
                        for name, s in res.all_identity_scores.items()
                    ]
                    df = pd.DataFrame(rows).sort_values("Top-K Cosine Sim", ascending=False)
                    st.dataframe(df, hide_index=True, width="stretch")
