
from pathlib import Path

# =====================================================
# PROJECT PATHS
# =====================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = PROJECT_ROOT / "data"
RESULTS_DIR = PROJECT_ROOT / "results"
NOTEBOOKS_DIR = PROJECT_ROOT / "notebooks"

APP_DIR = PROJECT_ROOT / "app"
STREAMLIT_DIR = PROJECT_ROOT / ".streamlit"

# =====================================================
# MODEL PATHS
# =====================================================

MODELS_DIR = DATA_DIR / "models"

SOURCE_MODEL_PATH = MODELS_DIR / "cwru_source_model.pth"

DEFAULT_BUNDLE_PATH = (
    MODELS_DIR / "paderborn_deployment_bundle.pth"
)

HEALTHY_REFERENCE_PATH = (
    MODELS_DIR / "paderborn_healthy_reference.npz"
)

# =====================================================
# APPLICATION DATA PATHS
# =====================================================

APP_DATA_DIR = DATA_DIR / "app"

MOTORS_FILE = APP_DATA_DIR / "motors.json"
HISTORY_FILE = APP_DATA_DIR / "history.csv"

UPLOADS_DIR = APP_DATA_DIR / "uploads"
BUNDLES_DIR = APP_DATA_DIR / "bundles"

# =====================================================
# MODEL PROCESSING SETTINGS
# =====================================================

TARGET_SAMPLING_RATE = 12000

WINDOW_SIZE = 2048
WINDOW_OVERLAP = 0.50
WINDOW_STEP = int(WINDOW_SIZE * (1 - WINDOW_OVERLAP))

FEATURE_DIMENSIONS = 64

DEFAULT_THRESHOLD_PERCENTILE = 99

RECORDING_FAULT_FRACTION = 0.50

# =====================================================
# DATASET RESULTS
# =====================================================

CONSOLIDATED_RESULTS_PATH = (
    RESULTS_DIR / "consolidated_results.csv"
)

DEPLOYMENT_BENCHMARK_PATH = (
    RESULTS_DIR / "deployment_model_benchmark.txt"
)
