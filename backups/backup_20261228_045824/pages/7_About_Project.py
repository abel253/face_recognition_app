"""PAGE 8: About Project — Clean Architecture diagram, methodology, stack & biometric ethics."""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

APP_DIR = Path(__file__).resolve().parent.parent
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

from application.container import create_dataset_repository
from presentation.components import render_bottom_status_bar, render_hero
from presentation.theme import render_app_shell

st.set_page_config(page_title="About Project | FaceID AI", page_icon="ℹ️", layout="wide")
render_app_shell(active_page="about_project")

identities = create_dataset_repository().discover_identities()
id_chips = ", ".join(f"<code>{p.identity_id}</code>" for p in identities)

render_hero(
    badge="University Course Project · Computer Vision & Image Processing",
    title="About FaceID AI",
    subtitle=(
        "A Clean Architecture, state-managed biometric recognition system supporting dynamic multi-person "
        "discovery, open-set unknown rejection, leakage-free evaluation, and local privacy."
    ),
)

c1, c2 = st.columns(2)
with c1:
    st.markdown(
        '<div class="section-card">'
        '<h3 style="margin-top:0;">🏛️ Four-Layer Clean Architecture</h3>'
        '<ul>'
        '<li><b>Domain Layer (<code>domain/</code>):</b> Pure business entities (<code>Person</code>, <code>Face</code>, <code>FaceEmbedding</code>, <code>RecognitionResult</code>, <code>DatasetStatistics</code>, <code>TrainingResult</code>, <code>ModelMetadata</code>) and abstract ports (<code>FaceDetector</code>, <code>FeatureExtractor</code>, <code>RecognitionClassifier</code>, <code>ModelRepository</code>, <code>DatasetRepository</code>).</li>'
        '<li><b>Application Layer (<code>application/</code>):</b> Framework-agnostic use cases (Scan, Preprocess, Extract, Train, RecognizeUploaded, RecognizeCamera, Evaluate, DetectUnknownPerson, GetDashboardStatistics) + DI container.</li>'
        '<li><b>Infrastructure Layer (<code>infrastructure/</code>):</b> Frozen InsightFace SCRFD+ArcFace, ONNX Runtime, OpenCV, calibrated Scikit-Learn heads, read-only filesystem repo, Group 1 roster loader, versioned model storage, logging, and PDF/CSV reporting.</li>'
        '<li><b>Presentation Layer (<code>presentation/</code> &amp; <code>pages/</code>):</b> Centralized Streamlit Session State, Dark Navy mockup theme, and 8 responsive views.</li>'
        '</ul></div>',
        unsafe_allow_html=True,
    )

with c2:
    st.markdown(
        f'<div class="section-card">'
        f'<h3 style="margin-top:0;">🎯 Registered Identities &amp; Stack</h3>'
        f'<p><b>Auto-Discovered ({len(identities)}):</b> {id_chips}</p>'
        f'<ul>'
        f'<li><b>Vision &amp; Deep Embeddings:</b> Frozen InsightFace (<code>buffalo_l</code>), SCRFD-10GF, ArcFace (<code>w600k_r50</code>, 512-D), ONNX Runtime, OpenCV</li>'
        f'<li><b>Image Decoding:</b> Pillow + Pillow-HEIF (EXIF orientation + JPG/PNG/HEIC)</li>'
        f'<li><b>Machine Learning:</b> Scikit-Learn (<code>LogisticRegression</code>, <code>CalibratedClassifierCV(SVC)</code>, KNN), NumPy, SciPy, Joblib</li>'
        f'<li><b>Analytics &amp; UI:</b> Streamlit, Pandas, Matplotlib (headless <code>Agg</code>), Seaborn, PdfPages</li>'
        f'</ul></div>',
        unsafe_allow_html=True,
    )

st.markdown(
    '<div class="section-card">'
    '<h3 style="margin-top:0;">🔐 3-Tier Open-Set Verification &amp; Biometric Ethics</h3>'
    '<p>Rather than forcing every detected face into a closed set, FaceID AI applies a <b>3-tier dual-gate open-set decision rule</b>:</p>'
    '<ol>'
    '<li><b>GROUP 1 MEMBER – RECOGNIZED</b> (<code>≥ 75%</code> default): raw top-<i>k</i> ArcFace cosine similarity meets the member threshold, classifier probability passes, and both agree.</li>'
    '<li><b>NEAR MATCH</b> (<code>50% – 74.99%</code> default): borderline similarity — manual verification or better lighting/front pose recommended.</li>'
    '<li><b>NOT A GROUP 1 MEMBER</b> (<code>&lt; 50%</code> default): explicitly rejected without exposing any student ID or name.</li>'
    '</ol>'
    '<p style="margin-bottom:0;"><b>Privacy Commitment:</b> All dataset photos remain strictly read-only, embeddings/models stay 100% local, no biometric data is uploaded to external services, and explicit consent should always be obtained before use.</p>'
    '</div>',
    unsafe_allow_html=True,
)
render_bottom_status_bar()
