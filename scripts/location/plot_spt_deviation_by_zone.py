"""
plate_x × plate_z SPT  
- -season  SPT   swings 
- stand=L plate_x   (=, =)
- season swings 400items   
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from _paths import DATA_FILE, FIGURES_DIR
from scipy.stats import binned_statistic_2d


def main():
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    plt.rcParams['font.family'] = 'DejaVu Sans'
    plt.rcParams['axes.unicode_minus'] = False

    # Load data
    print("📂 Loading...")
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
    print(f"   Valid: {len(df):,}rows")

    # -season swings   (400items )
    counts = df.groupby(['batter', 'game_year']).size().reset_index(name='n_swings')
    qualified = counts[counts['n_swings'] >= 400][['batter', 'game_year']]
    df = df.merge(qualified, on=['batter', 'game_year'], how='inner')
    print(f"   season 400swings+ : {len(df):,}rows ({qualified.shape[0]}players-season)")

    # -season  SPT
    batter_mean = df.groupby(['batter', 'game_year'])['swing_path_tilt'].mean().reset_index(name='spt_mean')
    df = df.merge(batter_mean, on=['batter', 'game_year'], how='left')
    df['spt_dev'] = df['swing_path_tilt'] - df['spt_mean']

    # plate_x : L   → =, =
    df['plate_x_adj'] = np.where(df['stand'] == 'L', -df['plate_x'], df['plate_x'])

    #  
    px_min, px_max = -1.5, 1.5
    pz_min, pz_max = 0.5, 4.0
    df_plot = df[(df['plate_x_adj'] >= px_min) & (df['plate_x_adj'] <= px_max) &
                 (df['plate_z'] >= pz_min) & (df['plate_z'] <= pz_max)]
    print(f"   Plot range: {len(df_plot):,}rows")

    # 2D binned statistic
    x_bins = np.arange(px_min, px_max + 0.15, 0.15)
    y_bins = np.arange(pz_min, pz_max + 0.15, 0.15)

    stat, x_edges, y_edges, _ = binned_statistic_2d(
        df_plot['plate_x_adj'].values, df_plot['plate_z'].values, df_plot['spt_dev'].values,
        statistic='mean', bins=[x_bins, y_bins]
    )
    count, _, _, _ = binned_statistic_2d(
        df_plot['plate_x_adj'].values, df_plot['plate_z'].values, df_plot['spt_dev'].values,
        statistic='count', bins=[x_bins, y_bins]
    )

    stat[count < 30] = np.nan
    filled = np.sum(~np.isnan(stat))
    print(f"   Filled bins (≥30): {filled}/{stat.size}")

    # Visualization
    fig, ax = plt.subplots(figsize=(10, 12))

    cmap = plt.cm.RdBu_r  # =steep, =flat
    cmap.set_bad(color='#f0f0f0')

    X, Y = np.meshgrid(x_edges, y_edges)
    vmax = np.nanpercentile(np.abs(stat), 95)

    im = ax.pcolormesh(X, Y, stat.T, cmap=cmap, shading='flat', vmin=-vmax, vmax=vmax)

    #   
    sz_x = [-0.83, 0.83, 0.83, -0.83, -0.83]
    sz_z = [1.5, 1.5, 3.5, 3.5, 1.5]
    ax.plot(sz_x, sz_z, color='black', linewidth=2, linestyle='-')

    cbar = plt.colorbar(im, ax=ax, pad=0.02, fraction=0.04)
    cbar.set_label('SPT  (°)\nBlue=Flat / Red=Steep', fontsize=11)

    ax.set_xlabel('plate_x (adjusted)\n← Inside          Outside →', fontsize=13)
    ax.set_ylabel('plate_z (ft)\n← Low          High →', fontsize=13)
    ax.set_title('SPT Deviation by Zone Location (vs Batter-Season Avg, 2021-2025)', fontsize=14, fontweight='bold')
    ax.set_aspect('equal')

    # info_text = (
    #     "■ LHB plate_x flipped (negative=inside, positive=outside)\n"
    #     "■ 400+ swings/season only | bin: 0.15ft x 0.15ft\n"
    #     f"■ Number of Data: {len(df_plot):,}"
    # )
    # ax.text(0.5, -0.08, info_text, transform=ax.transAxes,
    #         fontsize=9.5, ha='center', va='top',
    #         bbox=dict(boxstyle='round,pad=0.5', facecolor='lightyellow', alpha=0.9))

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / 'spt_deviation_by_zone.png', dpi=150, bbox_inches='tight')
    plt.close()

    print("\n✅ Saved: spt_deviation_by_zone.png")


if __name__ == "__main__":
    main()
