from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_FILE = PROJECT_ROOT / "data" / "processed" / "statcast_2021_2025_xrv.parquet"
FIGURES_DIR = PROJECT_ROOT / "outputs" / "figures" / "bat_speed"
