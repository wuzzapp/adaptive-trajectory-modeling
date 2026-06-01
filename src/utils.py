import logging
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

from .config import FIGURE_DIR, INTERIM_DIR, LOG_DIR, MODEL_DIR, OUTPUT_DIR, PROCESSED_DIR, REPORT_DIR, TABLE_DIR


def ensure_directories() -> None:
    for p in [OUTPUT_DIR, FIGURE_DIR, TABLE_DIR, MODEL_DIR, REPORT_DIR, LOG_DIR, INTERIM_DIR, PROCESSED_DIR]:
        p.mkdir(parents=True, exist_ok=True)


def get_logger(name: str = "adaptive_trajectory") -> logging.Logger:
    ensure_directories()
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger
    logger.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")
    fh = logging.FileHandler(LOG_DIR / "pipeline.log", encoding="utf-8")
    ch = logging.StreamHandler()
    fh.setFormatter(fmt)
    ch.setFormatter(fmt)
    logger.addHandler(fh)
    logger.addHandler(ch)
    return logger


def save_csv(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)


def safe_divide(a: pd.Series, b: pd.Series) -> pd.Series:
    return np.where(b == 0, 0.0, a / b)


def flatten_columns(df: pd.DataFrame, sep: str = "_") -> pd.DataFrame:
    if not isinstance(df.columns, pd.MultiIndex):
        return df
    df = df.copy()
    df.columns = [sep.join([c for c in col if c]).strip(sep) for col in df.columns.values]
    return df


def prefixed(cols: Iterable[str], prefix: str) -> list[str]:
    return [f"{prefix}{c}" for c in cols]
