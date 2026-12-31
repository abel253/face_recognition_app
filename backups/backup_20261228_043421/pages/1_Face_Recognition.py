"""PAGE 2: Face Recognition — drag/drop upload, preview, explicit Recognize button, multi-face, Reset."""

from __future__ import annotations

import sys
from io import BytesIO
from pathlib import Path

import streamlit as st
from PIL import Image

APP_DIR = Path(__file__).resolve().parent.parent
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

import config
from application.container import (
    create_feature_extractor,
    create_model_repository,
    create_recognition_use_case,
)
from domain.entities import RecognitionStatus
from infrastructure.image_codec import draw_recognition_results, load_image_rgb
from presentation.components import render_hero, render_no_face_panel, render_recognition_cards
from presentation.state import (
    add_error,
    clear_upload_results,
    register_uploaded_image,
)
from presentation.theme import render_app_shell

st.set_page_config(page_title="Face Recognition | FaceID AI", page_icon="🖼️", layout="wide")
render_app_shell()


@st.cache_resource(show_spinner="Loading ArcFace feature extractor...")
def _get_extractor():
    return create_feature_extractor()


@st.cache_resource(show_spinner="Loading trained recognition model...")
def _get_model_bundle(_mtime: float):
    return create_model_repository().load_bundle()


render_hero(
    badge="Open-Set Identity Verification",
    title="Face Recognition (Image Upload)",
    subtitle=(
        "Upload a JPG, JPEG, PNG, or HEIC photograph, preview it, and click <b>Recognize Face</b>. "
        "Detects multiple faces and rejects unregistered individuals as <b>UNKNOWN PERSON</b>."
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

with st.expander("⚙️ Open-Set Threshold Controls", expanded=False):
    tc1, tc2, tc3, tc4 = st.columns(4)
    sim_thr = tc1.slider(
        "ArcFace Cosine Similarity Threshold",
        0.15,
        0.80,
        min(0.80, max(0.15, default_sim)),
        0.01,
        help="Faces below this top-k cosine similarity are rejected as UNKNOWN PERSON.",
    )
    prob_thr = tc2.slider(
        "Calibrated Prob Threshold",
        0.20,
        0.95,
        min(0.95, max(0.20, default_prob)),
        0.01,
        help="Minimum calibrated classifier probability required alongside similarity.",
    )
    det_thr = tc3.slider("Min Face Detection Score", 0.30, 0.90, float(config.MIN_DET_SCORE), 0.05)
    show_landmarks = tc4.checkbox("Show 5 Facial Landmarks", value=False)

uploaded = st.file_uploader(
    "Drag and drop or browse an image (JPG, JPEG, PNG, HEIC)",
    type=["jpg", "jpeg", "png", "heic", "heif"],
    accept_multiple_files=False,
    key="face_upload_widget",
)

if uploaded is None:
    if st.session_state.get("uploaded_image") is not None:
        clear_upload_results()
    st.info(
        f"Ready to compare against **{meta.num_classes if meta else 0} registered identities**: "
        + (", ".join(meta.class_names) if meta else "")
    )
    st.stop()

raw_bytes = uploaded.getvalue()
register_uploaded_image(raw_bytes, uploaded.name)

try:
    rgb_img = load_image_rgb(raw_bytes)
    bgr_img = rgb_img[:, :, ::-1].copy()
except Exception as exc:
    add_error(f"Image decode error: {exc}")
    st.error(f"Could not decode the uploaded file: {exc}")
    st.stop()

# Action bar: Recognize Face + Reset
b1, b2, b3 = st.columns([0.34, 0.20, 0.46])
with b1:
    recognize_clicked = st.button("🔍 Recognize Face", type="primary", width="stretch")
with b2:
    if st.button("↺ Reset", width="stretch"):
        clear_upload_results()
        st.rerun()

if recognize_clicked:
    try:
        ext = _get_extractor()
        bundle = _get_model_bundle(model_repo.latest_mtime())
        uc = create_recognition_use_case(feature_extractor=ext, bundle=bundle, camera=False)
        with st.spinner("Running SCRFD detection, ArcFace embedding extraction & open-set verification..."):
            results = uc.execute(
                image_bgr=bgr_img,
                image_rgb=rgb_img,
                similarity_threshold=sim_thr,
                probability_threshold=prob_thr,
                min_det_score=det_thr,
            )
        st.session_state["detected_faces"] = [r.face for r in results if r.face is not None]
        st.session_state["recognition_results"] = results
        st.session_state["recognition_performed"] = True
    except Exception as exc:
        add_error(str(exc))
        st.error(f"Recognition error: {exc}")

col_orig, col_out = st.columns(2)
with col_orig:
    st.subheader("Original Image")
    st.image(rgb_img, width="stretch", caption=f"{uploaded.name} · {rgb_img.shape[1]}×{rgb_img.shape[0]} px")

with col_out:
    st.subheader("Recognition Output")
    if not st.session_state.get("recognition_performed"):
        st.info("Click **Recognize Face** above to run detection and open-set identity verification.")
    else:
        results = st.session_state.get("recognition_results", [])
        if not results:
            st.image(rgb_img, width="stretch")
            render_no_face_panel("No valid face detected in this image. Try another photo or lower Min Face Detection Score.")
        else:
            annotated = draw_recognition_results(rgb_img, results, draw_landmarks=show_landmarks)
            st.image(annotated, width="stretch", caption=f"Detected {len(results)} face(s)")
            buf = BytesIO()
            Image.fromarray(annotated).save(buf, format="PNG")
            st.download_button(
                "⬇️ Download Annotated Result (PNG)",
                data=buf.getvalue(),
                file_name=f"recognized_{Path(uploaded.name).stem}.png",
                mime="image/png",
            )

if st.session_state.get("recognition_performed"):
    results = st.session_state.get("recognition_results", [])
    if results:
        st.markdown("---")
        n_ok = sum(1 for r in results if r.status == RecognitionStatus.RECOGNIZED)
        n_unk = sum(1 for r in results if r.status == RecognitionStatus.UNKNOWN_PERSON)
        st.subheader(f"Detected Faces: {len(results)}  ·  Recognized: {n_ok}  ·  Unknown Person: {n_unk}")
        render_recognition_cards(results, show_details_expander=True)
