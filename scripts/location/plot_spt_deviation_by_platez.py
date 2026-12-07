"""
plate_z Swing Path Tilt  
-    SPT   ,  swings     
- X: plate_z ( )
- Y: Frequency or  = SPT  ( )
- : flat  ( SPT ), : steep  ( SPT )
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from _paths import DATA_FILE, FIGURES_DIR

# Visualization (heatmap: X=SPT, Y=plate_z, =Frequency)
from scipy.stats import binned_statistic_2d


def main():
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    plt.rcParams['font.family'] = 'DejaVu Sans'
    plt.rcParams['axes.unicode_minus'] = False

    # Load data
    print("📂 Loading...")
    df = pd.read_parquet(
        DATA_FILE,
        columns=['batter', 'game_year', 'plate_z', 'swing_path_tilt'],
        engine='pyarrow'
    )
    print(f"   Total: {len(df):,}rows")

    for col in ['plate_z', 'swing_path_tilt']:
        df[col] = pd.to_numeric(df[col], errors='coerce').astype('float64')
    df['batter'] = pd.to_numeric(df['batter'], errors='coerce')
    df['game_year'] = pd.to_numeric(df['game_year'], errors='coerce')

    # Valid data
    mask = df[['batter', 'game_year', 'plate_z', 'swing_path_tilt']].notna().all(axis=1)
    df_valid = df[mask].copy()
    print(f"   Valid: {len(df_valid):,}rows")

    # - SPT 
    batter_year_mean = df_valid.groupby(['batter', 'game_year'])['swing_path_tilt'].mean().reset_index()
    batter_year_mean.columns = ['batter', 'game_year', 'spt_mean']

    # 
    df_valid = df_valid.merge(batter_year_mean, on=['batter', 'game_year'], how='left')

    #   ( = steep ,  = flat )
    df_valid['spt_deviation'] = df_valid['swing_path_tilt'] - df_valid['spt_mean']

    print(f"   SPT  : {df_valid['spt_deviation'].min():.1f} ~ {df_valid['spt_deviation'].max():.1f}")
    print(f"   SPT  : {df_valid['spt_deviation'].mean():.3f}")

    # plate_z   (1~99 percentile)
    pz_min, pz_max = np.percentile(df_valid['plate_z'], [1, 99])
    df_plot = df_valid[(df_valid['plate_z'] >= pz_min) & (df_valid['plate_z'] <= pz_max)].copy()
    print(f"   Plot range: plate_z {pz_min:.2f} ~ {pz_max:.2f} ft ({len(df_plot):,}rows)")

    # plate_z   SPT 
    bins = np.arange(pz_min, pz_max + 0.1, 0.1)
    df_plot['pz_bin'] = pd.cut(df_plot['plate_z'], bins=bins)

    summary = df_plot.groupby('pz_bin', observed=True).agg(
        mean_dev=('spt_deviation', 'mean'),
        count=('spt_deviation', 'count')
    ).reset_index()
    summary = summary[summary['count'] >= 100]

    midpoints = [(interval.left + interval.right) / 2 for interval in summary['pz_bin']]

    print(f"\n   plate_z   SPT :")
    for _, row in summary.iterrows():
        direction = "steep↑" if row['mean_dev'] > 0 else "flat↓"
        print(f"   {str(row['pz_bin']):>14s}: {row['mean_dev']:+.3f}° ({direction})  n={row['count']:,}")

    #   
    dev_min, dev_max = np.percentile(df_plot['spt_deviation'], [2, 98])
    df_hm = df_plot[(df_plot['spt_deviation'] >= dev_min) & (df_plot['spt_deviation'] <= dev_max)].copy()

    x_bins = np.arange(dev_min, dev_max + 0.5, 0.5)      # SPT : 0.5
    y_bins = np.arange(pz_min, pz_max + 0.1, 0.1)        # plate_z: 0.1ft

    count, x_edges, y_edges, _ = binned_statistic_2d(
        df_hm['spt_deviation'].values, df_hm['plate_z'].values, None,
        statistic='count', bins=[x_bins, y_bins]
    )

    count[count == 0] = np.nan

    fig, ax = plt.subplots(figsize=(12, 10))

    cmap = plt.cm.hot_r
    cmap.set_bad(color='#f0f0f0')

    X, Y = np.meshgrid(x_edges, y_edges)
    im = ax.pcolormesh(X, Y, count.T, cmap=cmap, shading='flat',
                       vmin=1, vmax=np.nanpercentile(count, 95))

    cbar = plt.colorbar(im, ax=ax, pad=0.02)
    cbar.set_label('Frequency (pitches)', fontsize=12)

    ax.axvline(x=0, color='white', linewidth=1.5, linestyle='--', alpha=0.8)

    ax.set_xlabel('SPT Deviation (° from batter-season avg)\n← Flat (below avg)                    Steep (above avg) →', fontsize=12)
    ax.set_ylabel('plate_z (ft)\n← Low                    High →', fontsize=13)
    ax.set_title('SPT  vs  : Frequency  (2021-2025)', fontsize=15, fontweight='bold')

    info_text = (
        "■ X: SPT  (-  , =flat, =steep)\n"
        "■ Y: plate_z ( )\n"
        "■ :    Frequency \n"
        f"■  : 0.5° × 0.1ft | : {len(df_hm):,}items"
    )
    ax.text(0.5, -0.13, info_text, transform=ax.transAxes,
            fontsize=9.5, ha='center', va='top',
            bbox=dict(boxstyle='round,pad=0.5', facecolor='lightyellow', alpha=0.9))

    plt.tight_layout()
    plt.subplots_adjust(bottom=0.20)
    plt.savefig(FIGURES_DIR / 'spt_deviation_by_platez.png', dpi=150, bbox_inches='tight')
    plt.close()

    print("\n✅ Saved: spt_deviation_by_platez.png")


if __name__ == "__main__":
    main()
