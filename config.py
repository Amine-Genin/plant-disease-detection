"""
Configuration Module for Plant Disease Detection.
Centralizes all hyperparameters, paths, and constants.
"""

import os
from pathlib import Path

from dotenv import load_dotenv

# ============================================================================
# PATHS
# ============================================================================
BASE_DIR: Path = Path(__file__).parent
load_dotenv(BASE_DIR / ".env")
DATA_DIR: Path = BASE_DIR / "data" / "PlantVillage"
OUTPUTS_DIR: Path = BASE_DIR / "outputs"

# Ensure outputs directory exists
OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

# Output file paths
MODEL_PATH: Path = OUTPUTS_DIR / "best_model.keras"
CLASS_NAMES_PATH: Path = OUTPUTS_DIR / "class_names.json"
HISTORY_PATH: Path = OUTPUTS_DIR / "training_history.json"
LOG_PATH: Path = OUTPUTS_DIR / "project.log"
TRAINING_PLOT_PATH: Path = OUTPUTS_DIR / "training_curves.png"
CONFUSION_MATRIX_PATH: Path = OUTPUTS_DIR / "confusion_matrix.png"
CLASSIFICATION_REPORT_PATH: Path = OUTPUTS_DIR / "classification_report.txt"
MISCLASSIFIED_PLOT_PATH: Path = OUTPUTS_DIR / "top10_misclassified.png"
PREDICTIONS_CSV_PATH: Path = OUTPUTS_DIR / "predictions.csv"

# ============================================================================
# IMAGE & DATA PARAMETERS
# ============================================================================
IMAGE_SIZE: tuple[int, int] = (224, 224)
BATCH_SIZE: int = 32
VALIDATION_SPLIT: float = 0.1  # 10% of data for validation
TEST_SPLIT: float = 0.1        # 10% of data for testing
SEED: int = 42

# ============================================================================
# DATA AUGMENTATION PARAMETERS
# ============================================================================
ROTATION_FACTOR: float = 30.0 / 360.0  # ~30 degrees
WIDTH_SHIFT_FACTOR: float = 0.2
HEIGHT_SHIFT_FACTOR: float = 0.2
ZOOM_FACTOR: float = 0.2
HORIZONTAL_FLIP: bool = True

# ============================================================================
# MODEL ARCHITECTURE
# ============================================================================
NUM_CLASSES: int = 38
INPUT_SHAPE: tuple[int, int, int] = (224, 224, 3)
DROPOUT_RATE: float = 0.3

# ============================================================================
# TRAINING HYPERPARAMETERS
# ============================================================================
PHASE1_EPOCHS: int = 20
PHASE1_LR: float = 1e-3
PHASE2_EPOCHS: int = 10
PHASE2_LR: float = 1e-5
UNFREEZE_LAYERS: int = 30

# ============================================================================
# CALLBACK PARAMETERS
# ============================================================================
EARLY_STOPPING_PATIENCE: int = 5
REDUCE_LR_PATIENCE: int = 3
REDUCE_LR_FACTOR: float = 0.2
MIN_LR: float = 1e-6
REDUCE_LR_MONITOR: str = "val_loss"
EARLY_STOPPING_MONITOR: str = "val_loss"

# ============================================================================
# LOGGING
# ============================================================================
LOG_FORMAT: str = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
LOG_LEVEL: str = "INFO"

# ============================================================================
# GROQ AI ASSISTANT
# ============================================================================
GROQ_API_KEY: str = os.getenv("GROQ_API_KEY", "").strip()
GROQ_MODEL: str = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b").strip()

# ============================================================================
# EMAIL NOTIFICATIONS (GMAIL SMTP)
# ============================================================================
GMAIL_SENDER_EMAIL: str = os.getenv("GMAIL_SENDER_EMAIL", "mstaphagenin@gmail.com").strip()
GMAIL_APP_PASSWORD: str = os.getenv("GMAIL_APP_PASSWORD", "").strip()
SMTP_HOST: str = "smtp.gmail.com"
SMTP_PORT: int = 465

# ============================================================================
# MOBILE SCANNER SERVER
# ============================================================================
MOBILE_SERVER_PORT: int = int(os.getenv("MOBILE_SERVER_PORT", "8502"))
MOBILE_SCANS_DIR: Path = OUTPUTS_DIR / "mobile_scans"
MOBILE_SCANS_DIR.mkdir(parents=True, exist_ok=True)
MOBILE_LATEST_SCAN_PATH: Path = MOBILE_SCANS_DIR / "latest_scan.json"
