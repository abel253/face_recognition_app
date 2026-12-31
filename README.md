# AI-Based Face Recognition System (FaceID AI)

A production-structured, **Clean Architecture**, state-managed **Computer Vision & Image Processing** university demonstration project that dynamically discovers and recognizes all registered individuals in the dataset folder — currently **7 identities**:

1. `abel/`
2. `beyene/`
3. `eyerus/`
4. `fetenech/`
5. `henok/`
6. `Tigist/`
7. `yesuf/`

Powered by pretrained **InsightFace (`buffalo_l`: SCRFD-10GF + ArcFace `w600k_r50`, 512-D embeddings)**, calibrated **Scikit-Learn SVM (`CalibratedClassifierCV`)**, and **dual-gate open-set UNKNOWN PERSON rejection**.

> **Privacy & Safety Guarantee:** All original dataset folders are accessed strictly **read-only**. Nothing is ever deleted, renamed, moved, or modified. All biometric embeddings and trained models stay **100% local**.

---

## Clean Architecture (4 Layers)

```text
face_recognition_app/
├── domain/                       # Pure business entities & ABC ports (no Streamlit/OpenCV)
│   ├── entities.py               # Person, Face, FaceEmbedding, RecognitionResult,
│   │                             # DatasetStatistics, TrainingResult, ModelMetadata,
│   │                             # PipelineState, RecognitionStatus
│   └── interfaces.py             # FaceDetector, FeatureExtractor, RecognitionClassifier,
│                                 # ModelRepository, DatasetRepository
├── application/                  # Framework-agnostic use cases + DI container
│   ├── use_cases.py              # 9 use cases (Scan, Preprocess, Extract, Train,
│   │                             # RecognizeUploaded, RecognizeCamera, Evaluate,
│   │                             # DetectUnknownPerson, GetDashboardStatistics)
│   └── container.py              # Dependency Injection wiring
├── infrastructure/               # Concrete CV/ML/IO/Reporting adapters
│   ├── logging_config.py         # Local structured logging (reports/app.log)
│   ├── image_codec.py            # EXIF/HEIC/PNG/JPG decoding, hashing, bbox rendering
│   ├── insightface_adapter.py    # SCRFD + ArcFace ONNX Runtime adapter
│   ├── sklearn_classifier.py     # Calibrated SVC / Linear SVC / LR / KNN + StratifiedGroupKFold
│   ├── file_dataset_repository.py# Read-only dynamic folder discovery + optional video frames
│   ├── local_model_repository.py # Versioned joblib/npz/JSON persistence + history log
│   └── reporting.py              # Closed-set + open-set FAR/FRR/EER/LORO, charts, PDF/CSV export
├── presentation/                 # Streamlit State Management & Premium UI system
│   ├── state.py                  # Centralized Session State + PipelineState transitions
│   ├── theme.py                  # Dark Navy + Blue/Violet/Cyan theme (Light/Dark toggle)
│   ├── components.py             # KPI cards, hero banners, 3-state RecognitionResult panels
│   └── page_*.py                 # Callable views rendered by the in-place top navbar
├── app.py                        # 1. Overview Dashboard
├── tests/
│   ├── test_domain_and_use_cases.py  # Unit tests
│   └── test_integration_pipeline.py  # Real 7-class integration tests
├── train_cli.py                  # CLI training runner (--fast-retrain or full end-to-end)
├── config.py
└── requirements.txt
```

---

## State Management Lifecycle

`presentation/state.py` manages Streamlit Session State cleanly (never storing mutable ML models inside `st.session_state`):

The fixed top navbar stores its selected view in `st.session_state["active_page"]`.
Changing views reruns `app.py` in place and keeps the browser URL unchanged.

```text
IDLE → SCANNING → PREPROCESSING → EXTRACTING FEATURES → TRAINING → EVALUATING → COMPLETED
```

Includes safe `FAILED` and `CANCELLED` transitions, automatic result clearing when a new image/capture is provided, and `@st.cache_resource` caching keyed by model artifact modification time.

---

## Open-Set Unknown Person Detection

Instead of trusting closed-set SVM probability alone, `DetectUnknownPersonUseCase` enforces **three explicit recognition outcomes**:

1. **`RECOGNIZED`** — top-*k* ArcFace cosine similarity meets the acceptance threshold, calibrated probability meets the confidence threshold, **and** the classifier agrees with the nearest ArcFace identity.
2. **`UNKNOWN PERSON`** — face detected, but match fails any gate (displays similarity score, threshold used, nearest registered identity, and rejection reason).
3. **`FACE NOT DETECTED`** — no valid face found in the uploaded or captured image.

---

## Installation & Quick Start (Windows)

```powershell
cd "c:\Users\Hp\Music\group 1\face_recognition_app"

# (First time only, if .venv does not exist)
uv venv --python 3.11 .venv
uv pip install --python .\.venv\Scripts\python.exe -r requirements.txt

# Launch the Streamlit web application
.\.venv\Scripts\streamlit.exe run app.py
```

Open `http://localhost:8501` in your browser.

---

## Training & Retraining Commands

```powershell
# Fast classifier retrain from cached 7-class ArcFace embeddings (~3-5s)
.\.venv\Scripts\python.exe train_cli.py --fast-retrain --classifier svm_rbf

# Full end-to-end pipeline (always use after adding/removing photos or identity folders;
# rescans the dataset instead of reusing cached embeddings)
.\.venv\Scripts\python.exe train_cli.py --classifier svm_rbf
```

The full pipeline scans the sibling dataset directory (`group 1`), excluding
`face_recognition_app` and non-image files. Unreadable/corrupted images are
skipped with a warning and recorded in `reports/processing_log.csv`. Before
replacing a trained model, its classifier, label encoder, embeddings database,
and metadata are copied to a timestamped directory under `models/backups/`.
The generated label encoder and model metadata follow the current dataset;
the manually maintained `students.json` / `student_roster.json` records are
left intact, and new folders continue to use the app's existing name fallback
until you add roster details.

From an activated `(.venv)` PowerShell prompt in the app directory, run:

```powershell
python .\train_cli.py --classifier logistic_regression
```

Do not pass `--fast-retrain` after changing dataset images or folders: that
option intentionally reuses old cached embeddings.

## Running Tests

```powershell
.\.venv\Scripts\python.exe -m unittest tests/test_domain_and_use_cases.py -v
.\.venv\Scripts\python.exe -m unittest tests/test_integration_pipeline.py -v
```
