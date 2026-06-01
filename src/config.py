from pathlib import Path


BASE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = BASE_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
INTERIM_DIR = DATA_DIR / "interim"
PROCESSED_DIR = DATA_DIR / "processed"

OUTPUT_DIR = BASE_DIR / "outputs"
FIGURE_DIR = OUTPUT_DIR / "figures"
TABLE_DIR = OUTPUT_DIR / "tables"
MODEL_DIR = OUTPUT_DIR / "models"
REPORT_DIR = OUTPUT_DIR / "reports"
LOG_DIR = OUTPUT_DIR / "logs"

REQUIRED_RAW_FILES = [
    "studentInfo.csv",
    "studentAssessment.csv",
    "assessments.csv",
    "studentVle.csv",
    "vle.csv",
    "courses.csv",
]

RANDOM_STATE = 42
FAST_MODE = False
TEMPORAL_WINDOWS = {
    "T1": 0.25,
    "T2": 0.50,
    "T3": 0.75,
    "T4": 1.00,
}

WINDOW_ORDER = ["T1", "T2", "T3", "T4"]

MULTICLASS_LABELS = ["Distinction", "Pass", "Fail", "Withdrawn"]
