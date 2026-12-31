"""PAGE 3: Live Camera Recognition — capture, preview, Recognize button, Capture Again / Reset."""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

APP_DIR = Path(__file__).resolve().parent.parent
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

import config
from application.container import (
    create_feature_extractor,
    create_model_repository,
    create_recognition_use_case,
)
from infrastructure.image_codec import draw_recognition_results, load_image_rgb
from presentation.components import render_hero, render_no_face_panel, render_recognition_cards
from presentation.state import (
    add_error,
    clear_camera_results,
    register_camera_image,
)
from presentation.theme import render_app_shell

st.set_page_config(page_title="Live Camera | FaceID AI", page_icon="📷", layout="wide")
render_app_shell()


@st.cache_resource(show_spinner="Loading ArcFace feature extractor...")
def _get_extractor():
    return create_feature_extractor()


@st.cache_resource(show_spinner="Loading trained recognition model...")
def _get_model_bundle(_mtime: float):
    return create_model_repository().load_bundle()


render_hero(
    badge="Browser-Compatible Webcam Verification",
    title="Live Camera Recognition",
    subtitle=(
        "Grant camera permission in your browser, capture a photograph, review the preview, and click "
        "<b>Recognize</b>. Supports open-set <b>UNKNOWN PERSON</b> rejection across all registered identities."
    ),
)

model_repo = create_model_repository()
if not model_repo.exists():
    st.warning("No trained model available. Please complete training on **Model Training** first.")
    st.page_link("pages/4_Model_Training.py", label="Go to Model Training →")
    st.stop()

meta = model_repo.load_metadata()
default_sim = float(meta.recommended_similarity_threshold if meta else config.DEFAULT_SIMILARITY_THRESHOLD)
default_prob = float(meta.default_probability_threshold if meta else config.DEFAULT_PROBABILITY_THRESHOLD)

with st.expander("⚙️ Recognition Thresholds", expanded=True):
    tc1, tc2, tc3 = st.columns(3)
    sim_thr = tc1.slider("ArcFace Similarity Threshold", 0.15, 0.80, min(0.80, max(0.15, default_sim)), 0.01, key="cam_sim")
    prob_thr = tc2.slider("Calibrated Prob Threshold", 0.20, 0.95, min(0.95, max(0.20, default_prob)), 0.01, key="cam_prob")
    show_landmarks = tc3.checkbox("Show 5 Facial Landmarks", value=False, key="cam_lmk")

if "cam_widget_counter" not in st.session_state:
    st.session_state["cam_widget_counter"] = 0

cam_file = st.camera_input(
    "Step 1: Capture photograph with your webcam",
    key=f"live_camera_widget_{st.session_state['cam_widget_counter']}",
)

if cam_file is None:
    st.info("Click **Allow** when your browser asks for webcam access, then click **Take Photo**. All frames remain 100% local.")
    st.stop()

raw_bytes = cam_file.getvalue()
register_camera_image(raw_bytes)
rgb_img = load_image_rgb(raw_bytes)
bgr_img = rgb_img[:, :, ::-1].copy()

b1, b2, b3 = st.columns([0.32, 0.26, 0.42])
with b1:
    rec_clicked = st.button("🔍 Recognize", type="primary", width="stretch")
with b2:
    if st.button("🔄 Capture Again / Reset", width="stretch"):
        clear_camera_results()
        st.session_state["cam_widget_counter"] += 1
        st.rerun()

if rec_clicked:
    try:
        ext = _get_extractor()
        bundle = _get_model_bundle(model_repo.latest_mtime())
        uc = create_recognition_use_case(feature_extractor=ext, bundle=bundle, camera=True)
        with st.spinner("Analyzing webcam frame..."):
            results = uc.execute(
                image_bgr=bgr_img,
                image_rgb=rgb_img,
                similarity_threshold=sim_thr,
                probability_threshold=prob_thr,
            )
        st.session_state["camera_recognition_results"] = results
        st.session_state["camera_recognition_performed"] = True
    except Exception as exc:
        add_error(str(exc))
        st.error(f"Camera recognition failed: {exc}")

c_left, c_right = st.columns([1.05, 1.15])
with c_left:
    st.subheader("Captured Photo")
    if st.session_state.get("camera_recognition_performed") and st.session_state.get("camera_recognition_results"):
        annotated = draw_recognition_results(rgb_img, st.session_state["camera_recognition_results"], draw_landmarks=show_landmarks)
        st.image(annotated, width="stretch", caption="Annotated webcam capture")
    else:
        st.image(rgb_img, width="stretch", caption="Preview — click Recognize to analyze")

with c_right:
    st.subheader("Recognition Result")
    if not st.session_state.get("camera_recognition_performed"):
        st.info("Click **Recognize** above to verify the captured face.")
    else:
        results = st.session_state.get("camera_recognition_results", [])
        if not results:
            render_no_face_panel("No face detected in the webcam frame. Move closer, face the camera, and click Capture Again.")
        else:
            render_recognition_cards(results, show_details_expander=True)
