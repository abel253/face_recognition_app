"""PAGE 2: Face Recognition (Image Upload) matching the Group 1 FaceID AI mockup."""

from __future__ import annotations

import sys
from io import BytesIO
from pathlib import Path

try:
    import cv2  # type: ignore
except ImportError as exc:
    cv2 = None
    _CV2_IMPORT_ERROR = exc
else:
    _CV2_IMPORT_ERROR = None
import streamlit as st
from PIL import Image

APP_DIR = Path(__file__).resolve().parent.parent
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

import config
from application.container import (
    create_dataset_repository,
    create_feature_extractor,
    create_model_repository,
    create_recognition_use_case,
)
from domain.entities import RecognitionStatus
from infrastructure.image_codec import draw_recognition_results, load_image_rgb
from presentation.components import (
    render_bottom_status_bar,
    render_mockup_kpi_row,
    render_no_face_panel,
    render_panel_header,
    render_recognition_cards,
    render_recognition_roster_table,
    render_top_banner,
)
from presentation.state import (
    add_error,
    clear_upload_results,
    record_recognition_attempt,
    register_uploaded_image,
)
from presentation.theme import navigate_to_page


def render_page() -> None:


    @st.cache_resource(show_spinner="Loading ArcFace feature extractor...")
    def _get_extractor():
        return create_feature_extractor()


    @st.cache_resource(show_spinner="Loading trained recognition model...")
    def _get_model_bundle(_mtime: float, _schema_ver: int = 2):
        return create_model_repository().load_bundle()


    render_top_banner(
        title=config.APP_TITLE,
        subtitle="Image Upload Verification · 3-Tier Group 1 Membership Classification",
    )

    model_repo = create_model_repository()
    if not model_repo.exists():
        st.warning("No trained model available. Please complete training on **Model Training** first.")
        st.button("Go to Model Training", on_click=navigate_to_page, args=("model_training",))
        render_bottom_status_bar()
        st.stop()

    meta = model_repo.load_metadata()
    total_students = meta.num_classes if meta else len(create_dataset_repository().discover_identities())
    render_mockup_kpi_row(total_students=total_students)

    st.markdown("<div style='height:0.55rem;'></div>", unsafe_allow_html=True)

    default_mem = float(getattr(meta, "default_member_threshold", config.DEFAULT_MEMBER_THRESHOLD) if meta else config.DEFAULT_MEMBER_THRESHOLD)
    default_near = float(getattr(meta, "default_near_match_threshold", config.DEFAULT_NEAR_MATCH_THRESHOLD) if meta else config.DEFAULT_NEAR_MATCH_THRESHOLD)
    default_prob = float(getattr(meta, "default_probability_threshold", config.DEFAULT_PROBABILITY_THRESHOLD) if meta else config.DEFAULT_PROBABILITY_THRESHOLD)

    with st.expander("⚙️ Open-Set Threshold & Quality Controls", expanded=False):
        tc1, tc2, tc3, tc4 = st.columns(4)
        mem_thr = tc1.slider(
            "Group 1 Member Threshold",
            0.50,
            0.95,
            min(0.95, max(0.50, default_mem)),
            0.01,
            help="Faces at or above this raw ArcFace top-k similarity are confirmed GROUP 1 MEMBER.",
        )
        near_thr = tc2.slider(
            "Near Match Floor",
            0.25,
            0.80,
            min(0.80, max(0.25, default_near)),
            0.01,
            help="Faces between Near Match Floor and Member Threshold are labeled NEAR MATCH; below is NOT A GROUP 1 MEMBER.",
        )
        prob_thr = tc3.slider("Min Classifier Prob", 0.20, 0.95, min(0.95, max(0.20, default_prob)), 0.01)
        det_thr = tc4.slider("Min Face Detection Score", 0.30, 0.90, float(config.MIN_DET_SCORE), 0.05)
        o1, o2 = st.columns(2)
        show_landmarks = o1.checkbox("Show 5 Facial Landmarks", value=False)
        debug_mode = o2.checkbox("Show closest match on non-members (debug only)", value=False)

    uploaded = st.file_uploader(
        "Drag and drop or browse a photo (JPG, JPEG, PNG, HEIC)",
        type=["jpg", "jpeg", "png", "heic", "heif"],
        accept_multiple_files=False,
        key="face_upload_widget",
    )

    if uploaded is None:
        if st.session_state.get("uploaded_image") is not None:
            clear_upload_results()
        render_bottom_status_bar()
        st.stop()

    raw_bytes = uploaded.getvalue()
    register_uploaded_image(raw_bytes, uploaded.name)

    try:
        rgb_img = load_image_rgb(raw_bytes)
        bgr_img = cv2.cvtColor(rgb_img, cv2.COLOR_RGB2BGR)
    except Exception as exc:
        add_error(f"Image decode error: {exc}")
        st.error(f"Could not decode the uploaded file: {exc}")
        st.stop()

    col_left, col_right = st.columns([1.02, 1.08])

    with col_left:
        render_panel_header("Uploaded Image", icon="🖼️")
        img_slot = st.empty()
        b1, b2 = st.columns(2)
        with b1:
            recognize_clicked = st.button("📷  Recognize Face", type="primary", use_container_width=True)
        with b2:
            if st.button("🔄  Reset", use_container_width=True):
                clear_upload_results()
                st.rerun()

    if recognize_clicked:
        try:
            ext = _get_extractor()
            bundle = _get_model_bundle(model_repo.latest_mtime(), 2)
            uc = create_recognition_use_case(feature_extractor=ext, bundle=bundle, camera=False)
            with st.spinner("Running SCRFD detection, 5-point alignment, ArcFace embedding & 3-tier verification..."):
                results = uc.execute(
                    image_bgr=bgr_img,
                    image_rgb=rgb_img,
                    similarity_threshold=near_thr,
                    probability_threshold=prob_thr,
                    min_det_score=det_thr,
                    member_threshold=mem_thr,
                    near_match_threshold=near_thr,
                )
            st.session_state["detected_faces"] = [r.face for r in results if r.face is not None]
            st.session_state["recognition_results"] = results
            st.session_state["recognition_performed"] = True
            record_recognition_attempt(results)
        except Exception as exc:
            add_error(str(exc))
            st.error(f"Recognition error: {exc}")

    with col_left:
        if st.session_state.get("recognition_performed") and st.session_state.get("recognition_results"):
            annotated = draw_recognition_results(rgb_img, st.session_state["recognition_results"], draw_landmarks=show_landmarks)
            img_slot.image(annotated, use_container_width=True, caption=f"{uploaded.name} · {len(st.session_state['recognition_results'])} face(s)")
            buf = BytesIO()
            Image.fromarray(annotated).save(buf, format="PNG")
            st.download_button(
                "⬇️  Download Annotated Result (PNG)",
                data=buf.getvalue(),
                file_name=f"recognized_{Path(uploaded.name).stem}.png",
                mime="image/png",
                use_container_width=True,
            )
        else:
            img_slot.image(rgb_img, use_container_width=True, caption=f"{uploaded.name} · {rgb_img.shape[1]}×{rgb_img.shape[0]} px")

    with col_right:
        render_panel_header("Recognition Result", icon="📊")
        if not st.session_state.get("recognition_performed"):
            st.info("Click **Recognize Face** to run detection and 3-tier Group 1 verification.")
        else:
            results = st.session_state.get("recognition_results", [])
            if not results:
                render_no_face_panel("No valid face detected in this image. Try another photo or lower Min Face Detection Score.")
            else:
                n_ok = sum(1 for r in results if r.status == RecognitionStatus.RECOGNIZED)
                n_near = sum(1 for r in results if r.status == RecognitionStatus.NEAR_MATCH)
                n_unk = sum(1 for r in results if r.status == RecognitionStatus.UNKNOWN_PERSON)
                st.caption(
                    f"Detected: **{len(results)}** · Recognized: **{n_ok}** · Near Match: **{n_near}** · Unmatched: **{n_unk}**"
                )
                render_recognition_roster_table(results)
                with st.expander("Face-by-face diagnostics", expanded=False):
                    render_recognition_cards(results, show_details_expander=True, show_debug_match=debug_mode)

    render_bottom_status_bar()
