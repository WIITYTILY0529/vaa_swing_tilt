"""
1. Exit Velo × Launch Angle: Mean xRV heatmap (in-play only)
2. SPT 20-22° swings EV +2.4 mph   xRV  
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import binned_statistic_2d
from _paths import DATA_FILE, FIGURES_DIR


def main():
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    plt.rcParams['font.family'] = 'DejaVu Sans'
    plt.rcParams['axes.unicode_minus'] = False

    # Load data
    print("📂 Loading...")
    df = pd.read_parquet(
        DATA_FILE,
        columns=['description', 'launch_speed', 'launch_angle', 'swing_path_tilt',
                 'estimated_woba_using_speedangle', 'xrv_target'],
        engine='pyarrow'
    )
    for col in ['launch_speed', 'launch_angle', 'swing_path_tilt', 'estimated_woba_using_speedangle', 'xrv_target']:
        df[col] = pd.to_numeric(df[col], errors='coerce').astype('float64')

    # in-play
    df = df[df['description'] == 'hit_into_play'].dropna(subset=['launch_speed', 'launch_angle', 'xrv_target'])
    print(f"   In-play: {len(df):,}")

    # ============================================================
    # 1. EV × LA heatmap
    # ============================================================

    ev_min, ev_max = np.percentile(df['launch_speed'], [1, 99])
    la_min, la_max = np.percentile(df['launch_angle'], [1, 99])

    df_hm = df[(df['launch_speed'] >= ev_min) & (df['launch_speed'] <= ev_max) &
                (df['launch_angle'] >= la_min) & (df['launch_angle'] <= la_max)]

    x_bins = np.arange(ev_min, ev_max + 2, 2)    # EV: 2 mph
    y_bins = np.arange(la_min, la_max + 3, 3)    # LA: 3 degrees

    stat, x_edges, y_edges, _ = binned_statistic_2d(
        df_hm['launch_speed'].values, df_hm['launch_angle'].values, df_hm['xrv_target'].values,
        statistic='mean', bins=[x_bins, y_bins]
    )
    count, _, _, _ = binned_statistic_2d(
        df_hm['launch_speed'].values, df_hm['launch_angle'].values, df_hm['xrv_target'].values,
        statistic='count', bins=[x_bins, y_bins]
    )

    stat[count < 20] = np.nan

    fig, ax = plt.subplots(figsize=(14, 10))
    cmap = plt.cm.RdBu_r
    cmap.set_bad(color='#f0f0f0')

    X, Y = np.meshgrid(x_edges, y_edges)
    vmax = np.nanpercentile(np.abs(stat), 95)
    im = ax.pcolormesh(X, Y, stat.T, cmap=cmap, shading='flat', vmin=-vmax, vmax=vmax)

    cbar = plt.colorbar(im, ax=ax, pad=0.02)
    cbar.set_label('Mean xRV (+: batter / -: pitcher)', fontsize=12)

    ax.set_xlabel('Exit Velocity (mph)', fontsize=13)
    ax.set_ylabel('Launch Angle (°)', fontsize=13)
    ax.set_title('Exit Velocity × Launch Angle: Mean xRV (In-Play, 2021-2025)', fontsize=14, fontweight='bold')

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / 'ev_la_xrv_heatmap.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("✅ Saved: ev_la_xrv_heatmap.png")

    # ============================================================
    # 2. SPT 20-22° + EV +2.4 mph → xRV 
    # ============================================================

    print("\n" + "="*60)
    print("  SPT 20-22° in-play: EV +2.4 mph ")
    print("="*60)

    # SPT 20-22 in-play 
    spt_subset = df[(df['swing_path_tilt'] >= 20) & (df['swing_path_tilt'] < 22)].copy()
    spt_subset = spt_subset.dropna(subset=['launch_speed', 'launch_angle'])
    print(f"  SPT 20-22° in-play: {len(spt_subset):,}rows")
    print(f"    EV: {spt_subset['launch_speed'].mean():.1f} mph")
    print(f"    LA: {spt_subset['launch_angle'].mean():.1f}°")
    print(f"    xRV: {spt_subset['xrv_target'].mean():+.4f}")

    # EV +2.4   xRV lookup (heatmap  )
    #   (EV+2.4, LA)     xRV 
    ev_shifted = spt_subset['launch_speed'].values + 2.4
    la_vals = spt_subset['launch_angle'].values

    #   
    ev_bin_idx = np.digitize(ev_shifted, x_bins) - 1
    la_bin_idx = np.digitize(la_vals, y_bins) - 1

    #   
    ev_bin_idx = np.clip(ev_bin_idx, 0, stat.shape[0] - 1)
    la_bin_idx = np.clip(la_bin_idx, 0, stat.shape[1] - 1)

    #   shifted xRV
    shifted_xrv = np.array([stat[ei, li] for ei, li in zip(ev_bin_idx, la_bin_idx)])

    # NaN  (   )
    valid_mask = ~np.isnan(shifted_xrv)
    shifted_mean = shifted_xrv[valid_mask].mean()
    original_mean = spt_subset.loc[valid_mask, 'xrv_target'].mean() if valid_mask.any() else spt_subset['xrv_target'].mean()

    print(f"\n  EV +2.4 mph  :")
    print(f"      EV: {spt_subset['launch_speed'].mean() + 2.4:.1f} mph")
    print(f"     xRV: {original_mean:+.4f}")
    print(f"    shifted xRV: {shifted_mean:+.4f}")
    print(f"    : {shifted_mean - original_mean:+.4f} xRV per batted ball")
    print(f"    wOBA : {(shifted_mean - original_mean) * 1.25:+.4f}")
    print(f"    Valid lookup: {valid_mask.sum():,} / {len(spt_subset):,}")


if __name__ == "__main__":
    main()
