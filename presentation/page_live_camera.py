"""PAGE 3: Live Camera matching the exact Group 1 FaceID AI mockup."""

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
    clear_camera_results,
    record_recognition_attempt,
    register_camera_image,
)
from presentation.theme import navigate_to_page


def render_page() -> None:


    @st.cache_resource(show_spinner="Loading ArcFace feature extractor...")
    def _get_extractor():
        return create_feature_extractor()


    @st.cache_resource(show_spinner="Loading trained recognition model...")
    def _get_model_bundle(_mtime: float, _schema_ver: int = 2):
        return create_model_repository().load_bundle()


    render_top_banner()

    model_repo = create_model_repository()
    if not model_repo.exists():
        st.warning("No trained model available. Please complete training on **Model Training** first.")
        st.button("Go to Model Training", on_click=navigate_to_page, args=("model_training",))
        render_bottom_status_bar()
        st.stop()

    meta = model_repo.load_metadata()
    total_students = meta.num_classes if meta else len(create_dataset_repository().discover_identities())
    render_mockup_kpi_row(total_students=total_students)

    st.markdown("<div style='height:0.65rem;'></div>", unsafe_allow_html=True)

    default_mem = float(getattr(meta, "default_member_threshold", config.DEFAULT_MEMBER_THRESHOLD) if meta else config.DEFAULT_MEMBER_THRESHOLD)
    default_near = float(getattr(meta, "default_near_match_threshold", config.DEFAULT_NEAR_MATCH_THRESHOLD) if meta else config.DEFAULT_NEAR_MATCH_THRESHOLD)
    default_prob = float(getattr(meta, "default_probability_threshold", config.DEFAULT_PROBABILITY_THRESHOLD) if meta else config.DEFAULT_PROBABILITY_THRESHOLD)

    if "cam_widget_counter" not in st.session_state:
        st.session_state["cam_widget_counter"] = 0

    col_cam, col_res = st.columns([1.02, 1.08])

    with col_cam:
        render_panel_header("Live Camera", icon="📷", live_pill=True)
        cam_file = st.camera_input(
            "Capture a clear, front-facing photo",
            key=f"live_camera_widget_{st.session_state['cam_widget_counter']}",
            label_visibility="collapsed",
        )

        if cam_file is not None:
            raw_bytes = cam_file.getvalue()
            is_new = register_camera_image(raw_bytes)
            rgb_img = load_image_rgb(raw_bytes)
            bgr_img = cv2.cvtColor(rgb_img, cv2.COLOR_RGB2BGR)
            preview_slot = st.empty()
        else:
            raw_bytes = None
            is_new = False
            rgb_img = None
            bgr_img = None
            preview_slot = None
            st.info("Allow browser camera access above and click **Take Photo** to verify against Group 1.")

        b1, b2 = st.columns(2)
        with b1:
            rec_clicked = st.button("📷  Capture / Recognize", type="primary", use_container_width=True, disabled=(cam_file is None))
        with b2:
            reset_clicked = st.button("🔄  Reset", use_container_width=True)

    if reset_clicked:
        clear_camera_results()
        st.session_state["cam_widget_counter"] += 1
        st.rerun()

    with st.expander("⚙️ Threshold & Display Controls", expanded=False):
        tc1, tc2, tc3 = st.columns(3)
        mem_thr = tc1.slider("Group 1 Member Threshold", 0.50, 0.95, min(0.95, max(0.50, default_mem)), 0.01, key="cam_mem")
        near_thr = tc2.slider("Near Match Floor", 0.25, 0.80, min(0.80, max(0.25, default_near)), 0.01, key="cam_near")
        prob_thr = tc3.slider("Min Classifier Prob", 0.20, 0.95, min(0.95, max(0.20, default_prob)), 0.01, key="cam_prob")
        d1, d2 = st.columns(2)
        show_landmarks = d1.checkbox("Show 5 Facial Landmarks", value=False, key="cam_lmk")
        debug_mode = d2.checkbox("Show closest match on non-members (debug only)", value=False, key="cam_debug")

    # Run recognition automatically on newly captured photo OR when user clicks Recognize
    active_thr_sig = f"{mem_thr:.2f}:{near_thr:.2f}:{prob_thr:.2f}"
    if cam_file is not None and (rec_clicked or is_new):
        try:
            ext = _get_extractor()
            bundle = _get_model_bundle(model_repo.latest_mtime(), 2)
            uc = create_recognition_use_case(feature_extractor=ext, bundle=bundle, camera=True)
            with st.spinner("Analyzing webcam frame..."):
                results = uc.execute(
                    image_bgr=bgr_img,
                    image_rgb=rgb_img,
                    similarity_threshold=near_thr,
                    probability_threshold=prob_thr,
                    member_threshold=mem_thr,
                    near_match_threshold=near_thr,
                )
            st.session_state["camera_recognition_results"] = results
            st.session_state["camera_recognition_performed"] = True
            st.session_state["camera_thr_sig"] = active_thr_sig
            record_recognition_attempt(results)
        except Exception as exc:
            add_error(str(exc))
            st.error(f"Camera recognition failed: {exc}")

    # Display annotated frame inside left card
    if cam_file is not None and preview_slot is not None and rgb_img is not None:
        if st.session_state.get("camera_recognition_performed") and st.session_state.get("camera_recognition_results"):
            annotated = draw_recognition_results(rgb_img, st.session_state["camera_recognition_results"], draw_landmarks=show_landmarks)
            preview_slot.image(annotated, use_container_width=True, caption="Detected Face Bounding Box")
            buf = BytesIO()
            Image.fromarray(annotated).save(buf, format="PNG")
            with col_cam:
                st.download_button(
                    "⬇️  Download Annotated Capture (PNG)",
                    data=buf.getvalue(),
                    file_name="live_camera_result.png",
                    mime="image/png",
                    use_container_width=True,
                )
        else:
            preview_slot.image(rgb_img, use_container_width=True, caption="Captured preview")

    with col_res:
        render_panel_header("Recognition Result", icon="📊")
        if cam_file is not None and st.session_state.get("camera_recognition_performed") and st.session_state.get("camera_thr_sig") != active_thr_sig:
            st.warning("Thresholds changed — click **Capture / Recognize** to re-evaluate with the new sliders.")
        if not st.session_state.get("camera_recognition_performed"):
            st.info("Take a webcam photo to verify Group 1 student membership.")
        else:
            results = st.session_state.get("camera_recognition_results", [])
            if not results:
                render_no_face_panel("No face detected in the webcam frame. Improve lighting, face the camera, and try again.")
            else:
                render_recognition_roster_table(results)
                with st.expander("Face-by-face diagnostics", expanded=False):
                    render_recognition_cards(results, show_details_expander=True, show_debug_match=debug_mode)

    render_bottom_status_bar()
