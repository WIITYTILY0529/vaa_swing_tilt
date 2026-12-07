# VAA × Swing Tilt × xRV

This project studies how a pitch's vertical approach angle (VAA) and location interact with a batter's swing path tilt (SPT) and bat speed to determine the expected run value (xRV) of a swing. It ends in a step-by-step model that estimates xRV for any batter–pitch combination.

**Key result:** batters' swings get steeper on low, inside pitches (+7.5° from their own average) and flatter on high, outside pitches (−7.2°). Bat speed peaks near each batter's own average tilt and stays above average up to about 8° steeper. Flat swings against steep pitches trade more whiffs for better contact, and the reverse also holds. These figures are from the model review notes in [`docs/model_example_report.md`](docs/model_example_report.md); the full write-up is in [`writing/`](writing/).

## Research question

Statcast's swing path tilt and bat speed describe how a batter swings, and VAA and location describe how a pitch arrives. Which combinations of the two lead to whiffs, fouls, or high-value contact, and can pitch characteristics be matched against a batter's swing to predict run value?

## Data

| Input | Description | Location |
| --- | --- | --- |
| Statcast 2021–2025 | Pitch-by-pitch data downloaded with `pybaseball` | `data/raw/statcast_2021_2025.csv` (not tracked) |
| Processed pitches | Statcast with an xRV target and calculated VAA | `data/processed/statcast_2021_2025_xrv.parquet` (not tracked) |
| Lookup tables | SPT × VAA outcome rates, SPT × bat speed xRV, and other model inputs | `data/lookups/` (not tracked) |

xRV uses all of 2021–2025. Swing path tilt is available only for 2023–2025, so the SPT analysis covers 736,484 swings from those seasons. The download script requests the 2025 season only through 2025-05-07.

Statcast data comes from Baseball Savant; follow MLB's terms of use.

## Method

**xRV target** (`scripts/prepare/compute_xrv_and_vaa.py`):

- Non-batted-ball pitches receive a fixed, count-neutral league-average value per pitch result (for example, about −0.102 for a called or swinging strike and +0.066 for a ball). The values are neutralized with a weighted average over 12 ball–strike counts.
- Balls in play receive `estimated_woba_using_speedangle / 1.25`. When that value is missing or zero, a base-out-neutral wOBA value for the recorded event is used.
- VAA is calculated from the release kinematics in `src/vaa_swing_tilt/vaa.py`.

**Model** (`xRVCalculator` in `src/vaa_swing_tilt/model.py`):

1. Set the pitch's VAA from its type and height, or use the actual VAA when the input provides it.
2. Adjust the batter's SPT by the average deviation at that pitch location.
3. Look up whiff, foul, and in-play rates from an SPT × VAA table.
4. Adjust the batter's effective bat speed for the SPT deviation.
5. Look up in-play xRV from an SPT × bat speed table, and combine it with the rates into a final xRV.

For bat-speed normalization, the bottom 10% of bat speeds in each SPT bin are excluded. An earlier stand-alone model is kept in `archive/models/optimal_spt_v2.py`.

## Results

Figures are grouped by theme in `outputs/figures/`: `spt_vaa/`, `location/`, `bat_speed/`, `outcomes/`, and `model/`. Summary tables are in `outputs/tables/tables.xlsx`.

Recorded findings (from `docs/model_example_report.md`):

- SPT deviation by zone: low inside +7.5°, middle +1.3°, high outside −7.2°.
- Bat speed is highest at a deviation of 0° to +3° and stays above the batter's season average until about +8°.
- Raising exit velocity by 2.4 mph on every ball in play raises average in-play xRV from 0.2691 to 0.3057 (+0.0355), using the EV × LA xRV table.
- Horizontal approach angle (HAA) showed less clear patterns than VAA and is not used in the model.

## Reproduce

Requires Python 3.12 and network access to Baseball Savant for the download.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-windows.lock.txt
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
.\.venv\Scripts\python.exe scripts\prepare\compute_xrv_and_vaa.py
.\.venv\Scripts\python.exe scripts\prepare\build_lookup_tables.py
.\.venv\Scripts\python.exe scripts\run_all_figures.py
.\.venv\Scripts\python.exe -m pytest
```

| Step | Writes |
| --- | --- |
| `compute_xrv_and_vaa.py` | `data/raw/statcast_2021_2025.csv`, `data/processed/statcast_2021_2025_xrv.parquet` |
| `build_lookup_tables.py` | `data/lookups/` |
| `run_all_figures.py` | `outputs/figures/` |

Downloading five seasons of Statcast takes a long time; the exact run time was not recorded.

## Repository layout

| Path | Contents |
| --- | --- |
| `src/vaa_swing_tilt/` | Reference model (`xRVCalculator`) and VAA calculation |
| `scripts/prepare/` | Download, preprocessing, and lookup tables |
| `scripts/spt_vaa/`, `scripts/location/`, `scripts/bat_speed/`, `scripts/outcomes/` | Analyses by theme |
| `data/` | Local data (not tracked) |
| `outputs/figures/`, `outputs/tables/` | Figures and tables |
| `writing/` | Full write-up (`.docx`) |
| `docs/` | Model review notes |
| `archive/` | Earlier stand-alone model |
| `tests/` | Tests for the model interface and VAA |

## Code map

What each code file does. Update this table when you add, rename, or remove a script.

| File | Role |
| --- | --- |
| `src/vaa_swing_tilt/model.py` | `xRVCalculator` (xRV calculator v4), the reference model |
| `src/vaa_swing_tilt/vaa.py` | `calculate_vaa()`: vertical approach angle |
| `src/vaa_swing_tilt/paths.py` | Data and output locations |
| `scripts/prepare/compute_xrv_and_vaa.py` | Downloads 2021–2025 Statcast with pybaseball and computes xRV and VAA |
| `scripts/prepare/build_lookup_tables.py` | Builds the three lookup tables for the optimal-SPT model |
| `scripts/run_all_figures.py` | Runs every figure script against the processed dataset |
| `scripts/spt_vaa/` | Swing path tilt × VAA heatmaps: xRV, whiff rate, bat-speed-normalized, all swings vs. in play |
| `scripts/location/` | Pitch height, `plate_z`, and zone against tilt and VAA |
| `scripts/outcomes/` | Tilt, VAA, and HAA against xRV and whiff rate; xRV split into whiff/foul/in play; EV × LA heatmap |
| `scripts/bat_speed/` | Tilt × bat speed against xRV |
| `scripts/*/_paths.py` | Path setup for each figure folder |

## Limitations

- Fixed values for non-batted-ball pitches use 12 count states instead of the full 288 base-out-count states; the review notes measured the difference as under 0.001 xRV for major events, except blocked balls (+0.014) and hit by pitch (+0.007).
- Some fixed values (foul, hit by pitch) are approximate weighted averages.
- In-play xRV relies on Statcast's expected wOBA, so it inherits that model's assumptions (exit velocity and launch angle only).
- SPT data exist only from 2023, which limits the sample for rare SPT × VAA combinations.

## References

- Baseball Savant, Statcast bat tracking (swing path tilt and bat speed).

## License

The code in this repository is released under the [MIT License](LICENSE). Statcast data remains subject to the terms of its original source.
