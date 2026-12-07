"""Run every figure script against the local processed dataset."""

from pathlib import Path
import subprocess
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
GROUPS = ("spt_vaa", "location", "bat_speed", "outcomes")


def main() -> None:
    data_file = PROJECT_ROOT / "data" / "processed" / "statcast_2021_2025_xrv.parquet"
    if not data_file.exists():
        raise FileNotFoundError(
            f"Processed data not found: {data_file}\n"
            "Run scripts/prepare/compute_xrv_and_vaa.py first."
        )
    for group in GROUPS:
        for script in sorted((PROJECT_ROOT / "scripts" / group).glob("plot_*.py")):
            print(f"Running {script.relative_to(PROJECT_ROOT)}", flush=True)
            subprocess.run([sys.executable, str(script)], cwd=PROJECT_ROOT, check=True)


if __name__ == "__main__":
    main()
