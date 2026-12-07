"""
Download 2021-2025 Statcast data with pybaseball
and assign an xRV (expected run value) target to each pitch.

xRV assignment rules:
1. Non-batted-ball events: count-neutral league-average fixed values
2. Batted-ball events (hit_into_play): estimated_woba_using_speedangle / 1.25
   - When wOBA is null/0: use a base-out neutral lookup by event
"""

import pandas as pd
import numpy as np
from pybaseball import statcast
import os
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DATA_FILE = PROJECT_ROOT / "data" / "raw" / "statcast_2021_2025.csv"
PROCESSED_DATA_FILE = PROJECT_ROOT / "data" / "processed" / "statcast_2021_2025_xrv.parquet"

# --- Fixed values for non-batted-ball events (count-neutral league averages) ---
NON_BATTED_XRV = {
    'swinging_strike': -0.1021,
    'swinging_strike_blocked': -0.1021,
    'called_strike': -0.1023,
    'foul_tip': -0.1021,
    'foul': -0.0500,          # approximate weighted average over counts
    'foul_bunt': -0.0500,
    'missed_bunt': -0.1021,
    'ball': 0.0656,
    'blocked_ball': 0.0656,
    'hit_by_pitch': 0.0400,   # approximate weighted average over counts
    'pitchout': 0.0656,
    'intent_ball': 0.0656,
}

# --- Batted-ball events: base-out neutral wOBA lookup by event ---
# (used when wOBA is null/0)
EVENTS_WOBA_LOOKUP = {
    'single': 0.4455,
    'double': 0.7285,
    'triple': 0.9967,
    'home_run': 1.5340,
    'field_out': 0.0000,
    'grounded_into_double_play': 0.0000,
    'double_play': 0.0000,
    'force_out': 0.0000,
    'fielders_choice': 0.0000,
    'fielders_choice_out': 0.0000,
    'field_error': 0.0000,
    'sac_fly': 0.0000,
    'sac_bunt': 0.0000,
    'triple_play': 0.0000,
    'sac_fly_double_play': 0.0000,
    'sac_bunt_double_play': 0.0000,
}


def main():
    RAW_DATA_FILE.parent.mkdir(parents=True, exist_ok=True)
    PROCESSED_DATA_FILE.parent.mkdir(parents=True, exist_ok=True)

    # ============================================================
    # 1. Download data (2021-2025, in monthly chunks)
    # ============================================================

    output_file = RAW_DATA_FILE

    if os.path.exists(output_file):
        print(f"✅ Found existing file: {output_file}")
        print("   Skipping the download. Delete the file to download again.")
        df = pd.read_csv(output_file, low_memory=False)
    else:
        print("📥 Starting Statcast download (2021-2025)...")
        print("   Downloading in monthly chunks. This may take a while.\n")

        all_data = []

        # Date range per season (regular season + postseason)
        seasons = [
            (2021, '2021-04-01', '2021-11-05'),
            (2022, '2022-04-07', '2022-11-06'),
            (2023, '2023-03-30', '2023-11-02'),
            (2024, '2024-03-20', '2024-11-03'),
            (2025, '2025-03-27', '2025-05-07'),  # up to the download date
        ]

        for year, start, end in seasons:
            print(f"\n{'='*50}")
            print(f"  Season {year}: {start} ~ {end}")
            print(f"{'='*50}")

            # Split into monthly chunks
            date_ranges = pd.date_range(start=start, end=end, freq='MS')
            date_ranges = date_ranges.append(pd.DatetimeIndex([pd.Timestamp(end)]))

            for i in range(len(date_ranges) - 1):
                chunk_start = date_ranges[i].strftime('%Y-%m-%d')
                chunk_end = min(date_ranges[i+1] - pd.Timedelta(days=1), pd.Timestamp(end))
                chunk_end = chunk_end.strftime('%Y-%m-%d')

                print(f"  Downloading: {chunk_start} ~ {chunk_end}...", end=' ')
                try:
                    chunk = statcast(start_dt=chunk_start, end_dt=chunk_end)
                    if chunk is not None and len(chunk) > 0:
                        all_data.append(chunk)
                        print(f"✓ {len(chunk):,} rows")
                    else:
                        print("(no data)")
                except Exception as e:
                    print(f"✗ Error: {e}")
                    time.sleep(5)
                    # Retry
                    try:
                        chunk = statcast(start_dt=chunk_start, end_dt=chunk_end)
                        if chunk is not None and len(chunk) > 0:
                            all_data.append(chunk)
                            print(f"  Retry succeeded: {len(chunk):,} rows")
                    except Exception as e2:
                        print(f"  Retry failed: {e2}")

                time.sleep(1)  # avoid overloading the API

        df = pd.concat(all_data, ignore_index=True)
        print(f"\n📊 Total downloaded: {len(df):,} rows")

        # Save
        df.to_csv(output_file, index=False)
        print(f"💾 Saved: {output_file}")

    print(f"\nData shape: {df.shape}")
    print(f"Rows per season:\n{df['game_year'].value_counts().sort_index()}")

    # ============================================================
    # 2. Assign the xRV target
    # ============================================================

    print("\n" + "="*60)
    print("  Assigning the xRV target")
    print("="*60)

    # Convert to numeric
    df['estimated_woba_using_speedangle'] = pd.to_numeric(
        df['estimated_woba_using_speedangle'], errors='coerce'
    )

    # Compute xRV
    df['xrv_target'] = np.nan

    # 1) Non-batted-ball events
    for desc, val in NON_BATTED_XRV.items():
        mask = df['description'] == desc
        df.loc[mask, 'xrv_target'] = val
        count = mask.sum()
        if count > 0:
            print(f"  {desc}: {count:>10,} rows → xRV = {val:+.4f}")

    # 2) Batted-ball events (hit_into_play)
    hit_mask = df['description'] == 'hit_into_play'
    print(f"\n  All hit_into_play: {hit_mask.sum():,} rows")

    # 2a) Valid xwOBA: xwOBA / 1.25
    valid_xwoba_mask = hit_mask & df['estimated_woba_using_speedangle'].notna() & (df['estimated_woba_using_speedangle'] > 0)
    df.loc[valid_xwoba_mask, 'xrv_target'] = df.loc[valid_xwoba_mask, 'estimated_woba_using_speedangle'] / 1.25
    print(f"    Valid xwOBA: {valid_xwoba_mask.sum():,} rows → xwOBA/1.25")

    # 2b) xwOBA null/0: events lookup / 1.25
    invalid_xwoba_mask = hit_mask & (~valid_xwoba_mask)
    for event, woba_val in EVENTS_WOBA_LOOKUP.items():
        event_mask = invalid_xwoba_mask & (df['events'] == event)
        if event_mask.sum() > 0:
            df.loc[event_mask, 'xrv_target'] = woba_val / 1.25
            print(f"    {event} (lookup): {event_mask.sum():,} rows → {woba_val/1.25:+.4f}")

    # Remaining hit_into_play (events with no match) -> set to 0
    remaining_hit = hit_mask & df['xrv_target'].isna()
    if remaining_hit.sum() > 0:
        df.loc[remaining_hit, 'xrv_target'] = 0.0
        print(f"    Other hit_into_play: {remaining_hit.sum():,} rows → 0.0000")

    # ============================================================
    # 3. Summary
    # ============================================================

    print("\n" + "="*60)
    print("  xRV assignment summary")
    print("="*60)

    assigned = df['xrv_target'].notna().sum()
    total = len(df)
    print(f"  Assigned: {assigned:,} / {total:,} ({assigned/total*100:.1f}%)")
    print(f"  Unassigned: {total - assigned:,} rows")

    # Check unassigned descriptions
    unassigned = df[df['xrv_target'].isna()]
    if len(unassigned) > 0:
        print(f"\n  Unassigned description counts:")
        print(unassigned['description'].value_counts().head(20).to_string())

    print(f"\n  xRV statistics:")
    print(f"    Mean: {df['xrv_target'].mean():+.4f}")
    print(f"    Median: {df['xrv_target'].median():+.4f}")
    print(f"    Std dev: {df['xrv_target'].std():.4f}")
    print(f"    Min: {df['xrv_target'].min():+.4f}")
    print(f"    Max: {df['xrv_target'].max():+.4f}")

    # ============================================================
    # 4. Compute VAA
    # ============================================================

    print("\n" + "="*60)
    print("  Computing VAA")
    print("="*60)

    for col in ['vy0', 'ay', 'vz0', 'az']:
        df[col] = pd.to_numeric(df[col], errors='coerce').astype('float64')

    y0 = 50.0
    yf = 17.0 / 12.0

    inside_sqrt = df['vy0'].values**2 - (2 * df['ay'].values * (y0 - yf))
    vy_f = np.where(inside_sqrt >= 0, -np.sqrt(np.where(inside_sqrt >= 0, inside_sqrt, 0)), np.nan)
    t_plate = (vy_f - df['vy0'].values) / df['ay'].values
    vz_f = df['vz0'].values + (df['az'].values * t_plate)
    df['vy_f'] = vy_f
    df['t_plate'] = t_plate
    df['vz_f'] = vz_f
    df['vaa'] = -np.arctan(vz_f / vy_f) * (180 / np.pi)

    vaa_valid = df['vaa'].notna().sum()
    print(f"  VAA computed: {vaa_valid:,} / {total:,} rows")

    # Convert swing_path_tilt to numeric
    if 'swing_path_tilt' in df.columns:
        df['swing_path_tilt'] = pd.to_numeric(df['swing_path_tilt'], errors='coerce').astype('float64')
        spt_valid = df['swing_path_tilt'].notna().sum()
        print(f"  Valid swing path tilt: {spt_valid:,} rows")

    # ============================================================
    # 5. Final save (Parquet)
    # ============================================================

    output_pq = PROCESSED_DATA_FILE
    df.to_parquet(output_pq, index=False, engine='pyarrow', compression='snappy')
    print(f"\n💾 Final save: {output_pq} ({len(df):,} rows)")
    print("✅ Done!")


if __name__ == "__main__":
    main()
