from pathlib import Path

import pandas as pd

from .config import RAW_DIR, REQUIRED_RAW_FILES


def validate_raw_files(raw_dir: Path = RAW_DIR) -> None:
    missing = [f for f in REQUIRED_RAW_FILES if not (raw_dir / f).exists()]
    if missing:
        raise FileNotFoundError(
            "Missing required OULAD files in data/raw/: " + ", ".join(missing)
        )


def load_raw_data(raw_dir: Path = RAW_DIR) -> dict[str, pd.DataFrame]:
    validate_raw_files(raw_dir)
    data = {}
    for file_name in REQUIRED_RAW_FILES:
        data[file_name.replace(".csv", "")] = pd.read_csv(raw_dir / file_name)
    return data
