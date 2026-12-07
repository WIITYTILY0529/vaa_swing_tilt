"""Project data and output locations."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DATA_FILE = PROJECT_ROOT / "data" / "raw" / "statcast_2021_2025.csv"
PROCESSED_DATA_FILE = PROJECT_ROOT / "data" / "processed" / "statcast_2021_2025_xrv.parquet"
LOOKUP_DIR = PROJECT_ROOT / "data" / "lookups"
FIGURES_DIR = PROJECT_ROOT / "outputs" / "figures"
