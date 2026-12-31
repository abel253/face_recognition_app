"""PAGE 8: About Project — Clean Architecture diagram, methodology, stack & biometric ethics."""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

APP_DIR = Path(__file__).resolve().parent.parent
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

from application.container import create_dataset_repository
from presentation.components import render_hero
from presentation.theme import render_app_shell

st.set_page_config(page_title="About Project | FaceID AI", page_icon="ℹ️", layout="wide")
render_app_shell()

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
        f"""
        <div class="section-card">
          <h3 style="margin-top:0;">🏛️ Four-Layer Clean Architecture</h3>
          <ul>
            <li><b>Domain Layer (<code>domain/</code>):</b> Pure business entities (<code>Person</code>, <code>Face</code>, <code>FaceEmbedding</code>, <code>RecognitionResult</code>, <code>DatasetStatistics</code>, <code>TrainingResult</code>, <code>ModelMetadata</code>) and abstract ports (<code>FaceDetector</code>, <code>FeatureExtractor</code>, <code>RecognitionClassifier</code>, <code>ModelRepository</code>, <code>DatasetRepository</code>).</li>
            <li><b>Application Layer (<code>application/</code>):</b> 9 framework-agnostic use cases (<code>ScanDatasetUseCase</code>, <code>PreprocessDatasetUseCase</code>, <code>ExtractFaceEmbeddingsUseCase</code>, <code>TrainRecognitionModelUseCase</code>, <code>RecognizeUploadedImageUseCase</code>, <code>RecognizeCameraImageUseCase</code>, <code>EvaluateModelUseCase</code>, <code>DetectUnknownPersonUseCase</code>, <code>GetDashboardStatisticsUseCase</code>) + DI container.</li>
            <li><b>Infrastructure Layer (<code>infrastructure/</code>):</b> InsightFace SCRFD+ArcFace, ONNX Runtime, OpenCV, calibrated Scikit-Learn SVM, read-only filesystem repo, versioned model storage, logging, and PDF/CSV reporting.</li>
            <li><b>Presentation Layer (<code>presentation/</code> &amp; <code>pages/</code>):</b> Centralized Streamlit Session State machine, Dark Navy/Blue/Violet/Cyan theme, and 8 responsive views.</li>
          </ul>
        </div>
        """,
        unsafe_allow_html=True,
    )

with c2:
    st.markdown(
        f"""
        <div class="section-card">
          <h3 style="margin-top:0;">🎯 Registered Identities &amp; Stack</h3>
          <p><b>Auto-Discovered ({len(identities)}):</b> {id_chips}</p>
          <ul>
            <li><b>Vision &amp; Deep Embeddings:</b> InsightFace (<code>buffalo_l</code>), SCRFD-10GF, ArcFace (<code>w600k_r50</code>, 512-D), ONNX Runtime, OpenCV</li>
            <li><b>Image Decoding:</b> Pillow + Pillow-HEIF (EXIF orientation + JPG/PNG/HEIC)</li>
            <li><b>Machine Learning:</b> Scikit-Learn (<code>CalibratedClassifierCV(SVC)</code>, Logistic Regression, KNN), NumPy, SciPy, Joblib</li>
            <li><b>Analytics &amp; UI:</b> Streamlit, Pandas, Matplotlib (headless <code>Agg</code>), Seaborn, PdfPages</li>
          </ul>
        </div>
        """,
        unsafe_allow_html=True,
    )

st.markdown(
    """
    <div class="section-card">
      <h3 style="margin-top:0;">🔐 Open-Set Unknown Detection &amp; Biometric Ethics</h3>
      <p>
        Rather than forcing every detected face into a closed set using SVM probabilities alone, FaceID AI applies a
        <b>dual-gate open-set decision rule</b>:
      </p>
      <ol>
        <li>Top-<i>k</i> ArcFace cosine similarity to the predicted identity's enrolled gallery must meet the calibrated threshold.</li>
        <li>Calibrated classifier probability must meet the confidence threshold <i>and</i> agree with the nearest ArcFace identity match.</li>
        <li>Otherwise, the face is explicitly labeled <b>UNKNOWN PERSON</b> (with a transparent explanation and score comparison).</li>
      </ol>
      <p style="margin-bottom:0;">
        <b>Privacy Commitment:</b> All dataset photos remain strictly read-only, embeddings/models stay 100% local,
        no biometric data is uploaded to external services, and explicit consent should always be obtained before use.
      </p>
    </div>
    """,
    unsafe_allow_html=True,
)
