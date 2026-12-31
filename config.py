"""Central configuration for the AI-Based Face Recognition System."""

from pathlib import Path

# Paths (Windows-safe, handles spaces)
APP_DIR: Path = Path(__file__).resolve().parent
PROJECT_ROOT: Path = APP_DIR.parent
DATASET_ROOT: Path = PROJECT_ROOT

MODELS_DIR: Path = APP_DIR / "models"
MODEL_BACKUPS_DIR: Path = MODELS_DIR / "backups"
REPORTS_DIR: Path = APP_DIR / "reports"
CACHE_DIR: Path = MODELS_DIR / "cache"

# Saved model artifacts
CLASSIFIER_PATH: Path = MODELS_DIR / "face_classifier.joblib"
LABEL_ENCODER_PATH: Path = MODELS_DIR / "label_encoder.joblib"
EMBEDDINGS_DB_PATH: Path = MODELS_DIR / "embeddings_db.npz"
MODEL_METADATA_PATH: Path = MODELS_DIR / "model_metadata.json"
MODEL_HISTORY_PATH: Path = MODELS_DIR / "training_history.json"
STUDENTS_JSON_PATH: Path = APP_DIR / "students.json"
STUDENT_ROSTER_PATH: Path = APP_DIR / "student_roster.json"

# Saved reports
DATASET_SCAN_CSV: Path = REPORTS_DIR / "dataset_scan.csv"
PROCESSING_LOG_CSV: Path = REPORTS_DIR / "processing_log.csv"
EVALUATION_METRICS_PATH: Path = REPORTS_DIR / "evaluation_metrics.json"
CLASSIFICATION_REPORT_CSV: Path = REPORTS_DIR / "classification_report.csv"
CONFUSION_MATRIX_PATH: Path = REPORTS_DIR / "confusion_matrix.png"
ROC_SIMILARITY_PATH: Path = REPORTS_DIR / "similarity_distribution.png"
EVALUATION_PDF_PATH: Path = REPORTS_DIR / "evaluation_report.pdf"
DATASET_SUMMARY_CSV: Path = REPORTS_DIR / "dataset_summary.csv"
LOG_FILE_PATH: Path = REPORTS_DIR / "app.log"

# Ignore non-identity folders inside DATASET_ROOT
EXCLUDED_DIRS = {
    APP_DIR.name.lower(),
    ".venv",
    "venv",
    "__pycache__",
    ".git",
    ".vscode",
    ".idea",
    "node_modules",
}

SUPPORTED_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".heic", ".heif"}
SUPPORTED_VIDEO_EXTENSIONS = {".mp4", ".mov", ".avi", ".mkv", ".webm"}

# Preprocessing & quality settings
MAX_IMAGE_SIDE: int = 1600
MIN_FACE_SIZE_PX: int = 40
MIN_DET_SCORE: float = 0.55
MIN_BLUR_LAPLACIAN: float = 20.0
MULTI_FACE_STRATEGY: str = "largest_dominant"
DOMINANT_FACE_AREA_RATIO: float = 2.5

# Video frame extraction (optional, read-only)
DEFAULT_VIDEO_FRAME_INTERVAL_SEC: float = 1.0
MAX_FRAMES_PER_VIDEO: int = 15

# Duplicate & leakage prevention
DHASH_SIZE: int = 8
NEAR_DUP_HAMMING_THRESHOLD: int = 6
EMBED_DUP_COSINE_THRESHOLD: float = 0.96
# 0.94 prevents single-linkage union-find chaining (e.g. beyene collapsing into 5 groups at 0.88)
GROUP_COSINE_THRESHOLD: float = 0.94

# Outlier filtering (conservative: keep normal lighting/pose variations, drop genuine wrong faces)
OUTLIER_ZSCORE_THRESHOLD: float = 3.5
MIN_CENTROID_COSINE: float = 0.30

# InsightFace / ArcFace settings (frozen pretrained feature extractor)
INSIGHTFACE_MODEL_NAME: str = "buffalo_l"
DET_SIZE: tuple[int, int] = (640, 640)
EMBEDDING_DIM: int = 512

# Classifier & 3-tier open-set operating defaults
VAL_SIZE: float = 0.20
TEST_SIZE: float = 0.20
RANDOM_STATE: int = 42
DEFAULT_CLASSIFIER_TYPE: str = "logistic_regression"
# Requested initial 3-tier similarity bands (validated honestly on validation split):
#   >= 0.75        -> GROUP 1 MEMBER – RECOGNIZED
#   0.50 - 0.7499  -> NEAR MATCH
#   < 0.50         -> NOT A GROUP 1 MEMBER
DEFAULT_MEMBER_THRESHOLD: float = 0.75
DEFAULT_NEAR_MATCH_THRESHOLD: float = 0.50
DEFAULT_SIMILARITY_THRESHOLD: float = 0.50
DEFAULT_PROBABILITY_THRESHOLD: float = 0.50
TOP_K_SIMILARITY: int = 5

# Low-light webcam quality checks
LOW_BRIGHTNESS_THRESHOLD: float = 65.0
LOW_BLUR_WARNING_THRESHOLD: float = 35.0

# UI branding
APP_TITLE: str = "GROUP 1 FACE RECOGNITION SYSTEM"
APP_SUBTITLE: str = "AI-Powered Student Identification"
DEFAULT_THEME: str = "dark"
