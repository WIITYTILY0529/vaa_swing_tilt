"""
Build 3 lookup tables for optimal SPT model:
1. EV × LA → xRV (in-play)
2. SPT → xRV (all swings BNIP+BIP, and BIP only)
3. plate_x × plate_z → SPT deviation (from batter-season avg)

Saves as parquet for downstream model use.
"""

import pandas as pd
import numpy as np
from scipy.stats import binned_statistic_2d, binned_statistic
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_FILE = PROJECT_ROOT / "data" / "processed" / "statcast_2021_2025_xrv.parquet"
LOOKUP_DIR = PROJECT_ROOT / "data" / "lookups"


def main():
    LOOKUP_DIR.mkdir(parents=True, exist_ok=True)

    print("="*60)
    print("  Building Lookup Tables")
    print("="*60)

    # ============================================================
    # Table 1: EV × LA → xRV
    # ============================================================
    print("\n[1] EV × LA → xRV")

    df = pd.read_parquet(
        DATA_FILE,
        columns=['description', 'launch_speed', 'launch_angle', 'xrv_target'],
        engine='pyarrow'
    )
    for col in ['launch_speed', 'launch_angle', 'xrv_target']:
        df[col] = pd.to_numeric(df[col], errors='coerce').astype('float64')

    bip = df[df['description'] == 'hit_into_play'].dropna(subset=['launch_speed', 'launch_angle', 'xrv_target'])
    print(f"    In-play: {len(bip):,}")

    ev_bins = np.arange(20, 120, 1)   # 1 mph
    la_bins = np.arange(-80, 80, 1)   # 1 degree

    stat_ev_la, ev_edges, la_edges, _ = binned_statistic_2d(
        bip['launch_speed'].values, bip['launch_angle'].values, bip['xrv_target'].values,
        statistic='mean', bins=[ev_bins, la_bins]
    )
    count_ev_la, _, _, _ = binned_statistic_2d(
        bip['launch_speed'].values, bip['launch_angle'].values, bip['xrv_target'].values,
        statistic='count', bins=[ev_bins, la_bins]
    )

    # Build dataframe
    rows = []
    for i in range(len(ev_bins)-1):
        for j in range(len(la_bins)-1):
            if count_ev_la[i, j] >= 10:
                rows.append({
                    'ev_mid': (ev_bins[i] + ev_bins[i+1]) / 2,
                    'la_mid': (la_bins[j] + la_bins[j+1]) / 2,
                    'xrv': stat_ev_la[i, j],
                    'count': int(count_ev_la[i, j])
                })

    table1 = pd.DataFrame(rows)
    table1.to_parquet(LOOKUP_DIR / 'lookup_ev_la_xrv.parquet', index=False)
    print(f"    Saved: lookup_ev_la_xrv.parquet ({len(table1):,} cells)")

    del df, bip

    # ============================================================
    # Table 2: SPT → xRV (all swings & BIP only)
    # ============================================================
    print("\n[2] SPT → xRV (all swings & BIP)")

    df = pd.read_parquet(
        DATA_FILE,
        columns=['swing_path_tilt', 'description', 'xrv_target'],
        engine='pyarrow'
    )
    df['swing_path_tilt'] = pd.to_numeric(df['swing_path_tilt'], errors='coerce').astype('float64')
    df['xrv_target'] = pd.to_numeric(df['xrv_target'], errors='coerce').astype('float64')

    all_swings = df.dropna(subset=['swing_path_tilt', 'xrv_target'])
    bip_only = all_swings[all_swings['description'] == 'hit_into_play']

    spt_bins = np.arange(10, 55, 0.5)  # 0.5 degree

    # All swings
    stat_all, edges_all, _ = binned_statistic(
        all_swings['swing_path_tilt'].values, all_swings['xrv_target'].values,
        statistic='mean', bins=spt_bins
    )
    count_all, _, _ = binned_statistic(
        all_swings['swing_path_tilt'].values, all_swings['xrv_target'].values,
        statistic='count', bins=spt_bins
    )

    # BIP only
    stat_bip, _, _ = binned_statistic(
        bip_only['swing_path_tilt'].values, bip_only['xrv_target'].values,
        statistic='mean', bins=spt_bins
    )
    count_bip, _, _ = binned_statistic(
        bip_only['swing_path_tilt'].values, bip_only['xrv_target'].values,
        statistic='count', bins=spt_bins
    )

    # Whiff rate per bin
    whiff_descs = ['swinging_strike', 'swinging_strike_blocked', 'foul_tip', 'missed_bunt']
    all_swings_copy = all_swings.copy()
    all_swings_copy['is_whiff'] = all_swings_copy['description'].isin(whiff_descs).astype(float)
    stat_whiff, _, _ = binned_statistic(
        all_swings_copy['swing_path_tilt'].values, all_swings_copy['is_whiff'].values,
        statistic='mean', bins=spt_bins
    )

    rows2 = []
    for i in range(len(spt_bins)-1):
        if count_all[i] >= 20:
            rows2.append({
                'spt_mid': (spt_bins[i] + spt_bins[i+1]) / 2,
                'xrv_all': stat_all[i] if count_all[i] >= 20 else np.nan,
                'xrv_bip': stat_bip[i] if count_bip[i] >= 20 else np.nan,
                'whiff_rate': stat_whiff[i] if count_all[i] >= 20 else np.nan,
                'count_all': int(count_all[i]),
                'count_bip': int(count_bip[i]) if not np.isnan(count_bip[i]) else 0,
            })

    table2 = pd.DataFrame(rows2)
    table2.to_parquet(LOOKUP_DIR / 'lookup_spt_xrv.parquet', index=False)
    print(f"    Saved: lookup_spt_xrv.parquet ({len(table2):,} bins)")

    del df, all_swings, bip_only

    # ============================================================
    # Table 3: plate_x × plate_z → SPT deviation
    # ============================================================
    print("\n[3] Zone → SPT deviation (batter-season avg)")

    df = pd.read_parquet(
        DATA_FILE,
        columns=['batter', 'game_year', 'stand', 'plate_x', 'plate_z', 'swing_path_tilt'],
        engine='pyarrow'
    )
    df['plate_x'] = pd.to_numeric(df['plate_x'], errors='coerce').astype('float64')
    df['plate_z'] = pd.to_numeric(df['plate_z'], errors='coerce').astype('float64')
    df['swing_path_tilt'] = pd.to_numeric(df['swing_path_tilt'], errors='coerce').astype('float64')
    df['batter'] = pd.to_numeric(df['batter'], errors='coerce')
    df['game_year'] = pd.to_numeric(df['game_year'], errors='coerce')

    df = df.dropna(subset=['batter', 'game_year', 'stand', 'plate_x', 'plate_z', 'swing_path_tilt'])

    # 400+ swings filter
    counts = df.groupby(['batter', 'game_year']).size().reset_index(name='n')
    qualified = counts[counts['n'] >= 400][['batter', 'game_year']]
    df = df.merge(qualified, on=['batter', 'game_year'], how='inner')

    # Batter-season avg SPT
    bm = df.groupby(['batter', 'game_year'])['swing_path_tilt'].mean().reset_index(name='spt_mean')
    df = df.merge(bm, on=['batter', 'game_year'], how='left')
    df['spt_dev'] = df['swing_path_tilt'] - df['spt_mean']

    # Adjust plate_x: LHB flip so negative=inside, positive=outside
    df['plate_x_adj'] = np.where(df['stand'] == 'L', -df['plate_x'], df['plate_x'])

    print(f"    Valid: {len(df):,}")

    # Bin: 0.1ft × 0.1ft
    px_bins = np.arange(-1.5, 1.55, 0.1)
    pz_bins = np.arange(0.5, 4.05, 0.1)

    stat_zone, px_edges, pz_edges, _ = binned_statistic_2d(
        df['plate_x_adj'].values, df['plate_z'].values, df['spt_dev'].values,
        statistic='mean', bins=[px_bins, pz_bins]
    )
    count_zone, _, _, _ = binned_statistic_2d(
        df['plate_x_adj'].values, df['plate_z'].values, df['spt_dev'].values,
        statistic='count', bins=[px_bins, pz_bins]
    )

    rows3 = []
    for i in range(len(px_bins)-1):
        for j in range(len(pz_bins)-1):
            if count_zone[i, j] >= 20:
                rows3.append({
                    'px_mid': (px_bins[i] + px_bins[i+1]) / 2,
                    'pz_mid': (pz_bins[j] + pz_bins[j+1]) / 2,
                    'spt_deviation': stat_zone[i, j],
                    'count': int(count_zone[i, j])
                })

    table3 = pd.DataFrame(rows3)
    table3.to_parquet(LOOKUP_DIR / 'lookup_zone_spt_deviation.parquet', index=False)
    print(f"    Saved: lookup_zone_spt_deviation.parquet ({len(table3):,} cells)")

    # ============================================================
    # Summary
    # ============================================================
    print("\n" + "="*60)
    print("  All tables saved:")
    print(f"    1. lookup_ev_la_xrv.parquet         ({len(table1):,} cells)")
    print(f"    2. lookup_spt_xrv.parquet           ({len(table2):,} bins)")
    print(f"    3. lookup_zone_spt_deviation.parquet ({len(table3):,} cells)")
    print("="*60)


if __name__ == "__main__":
    main()
