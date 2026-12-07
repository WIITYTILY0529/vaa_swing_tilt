# Local data

This directory holds large or regenerable local data. Data files are not tracked by Git.

- `raw/statcast_2021_2025.csv`: raw Statcast download
- `processed/statcast_2021_2025_xrv.parquet`: analysis data with xRV and VAA added
- `lookups/`: lookup tables derived for the model

`scripts/prepare/compute_xrv_and_vaa.py` creates the raw and processed data, and `scripts/prepare/build_lookup_tables.py` creates the lookup tables.
