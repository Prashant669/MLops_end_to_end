"""Where the app keeps its files. Override with the TRADING_DATA_DIR environment variable."""

from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def data_dir() -> Path:
    d = Path(os.environ.get("TRADING_DATA_DIR", ROOT / "data")).expanduser().resolve()
    d.mkdir(parents=True, exist_ok=True)
    return d


def raw_dir() -> Path:
    p = data_dir() / "raw"
    p.mkdir(parents=True, exist_ok=True)
    return p


def models_dir() -> Path:
    p = data_dir() / "models"
    p.mkdir(parents=True, exist_ok=True)
    return p


def reports_dir() -> Path:
    p = data_dir() / "reports"
    p.mkdir(parents=True, exist_ok=True)
    return p


def db_path() -> Path:
    return data_dir() / "trading.duckdb"


def is_demo() -> bool:
    return (data_dir() / "DEMO").exists()
