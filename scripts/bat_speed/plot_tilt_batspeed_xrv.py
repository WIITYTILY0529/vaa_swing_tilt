"""
Swing Path Tilt vs Bat Speed: Mean xRV 
- X: Swing Path Tilt
- Y: Bat Speed (mph)
- : Mean xRV (=, =)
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
        columns=['swing_path_tilt', 'bat_speed', 'xrv_target'],
        engine='pyarrow'
    )
    for col in df.columns:
        df[col] = pd.to_numeric(df[col], errors='coerce').astype('float64')

    df = df.dropna()
    print(f"   Valid: {len(df):,}rows")

    #   (2~98 percentile)
    spt_min, spt_max = np.percentile(df['swing_path_tilt'], [2, 98])
    bs_min, bs_max = np.percentile(df['bat_speed'], [2, 98])

    df_plot = df[
        (df['swing_path_tilt'] >= spt_min) & (df['swing_path_tilt'] <= spt_max) &
        (df['bat_speed'] >= bs_min) & (df['bat_speed'] <= bs_max)
    ].copy()

    print(f"   Plot range: {len(df_plot):,}rows")
    print(f"   SPT: {spt_min:.1f}° ~ {spt_max:.1f}°")
    print(f"   Bat Speed: {bs_min:.1f} ~ {bs_max:.1f} mph")

    # 2D binned statistic
    x_bins = np.arange(spt_min, spt_max + 1, 1)       # SPT: 1
    y_bins = np.arange(bs_min, bs_max + 1, 1)          # bat_speed: 1mph

    stat, x_edges, y_edges, _ = binned_statistic_2d(
        df_plot['swing_path_tilt'].values, df_plot['bat_speed'].values, df_plot['xrv_target'].values,
        statistic='mean', bins=[x_bins, y_bins]
    )
    count, _, _, _ = binned_statistic_2d(
        df_plot['swing_path_tilt'].values, df_plot['bat_speed'].values, df_plot['xrv_target'].values,
        statistic='count', bins=[x_bins, y_bins]
    )

    min_samples = 30
    stat[count < min_samples] = np.nan

    filled = np.sum(~np.isnan(stat))
    print(f"   Filled bins (≥{min_samples}): {filled}/{stat.size} ({filled/stat.size*100:.1f}%)")

    # Visualization
    fig, ax = plt.subplots(figsize=(14, 10))

    cmap = plt.cm.RdBu_r
    cmap.set_bad(color='#f0f0f0')

    X, Y = np.meshgrid(x_edges, y_edges)
    vmax = np.nanpercentile(np.abs(stat), 95)

    im = ax.pcolormesh(X, Y, stat.T, cmap=cmap, shading='flat', vmin=-vmax, vmax=vmax)

    cbar = plt.colorbar(im, ax=ax, pad=0.02)
    cbar.set_label('Mean xRV\n(+: batter favored / -: pitcher favored)', fontsize=12)

    ax.set_xlabel('Swing Path Tilt (°)\n← Flat                    Steep →', fontsize=13)
    ax.set_ylabel('Bat Speed (mph)', fontsize=13)
    ax.set_title('Swing Path Tilt vs Bat Speed: Mean xRV (2021-2025)', fontsize=15, fontweight='bold')

    info_text = (
        "■ X: Swing Path Tilt | Y: Bat Speed (mph)\n"
        "■ :  =  xRV ( ) |  =  xRV ( )\n"
        f"■  : 1° × 1mph |  {min_samples}items  | : {len(df_plot):,}items"
    )
    ax.text(0.5, -0.11, info_text, transform=ax.transAxes,
            fontsize=9.5, ha='center', va='top',
            bbox=dict(boxstyle='round,pad=0.5', facecolor='lightyellow', alpha=0.9))

    plt.tight_layout()
    plt.subplots_adjust(bottom=0.18)
    plt.savefig(FIGURES_DIR / 'tilt_batspeed_xrv_heatmap.png', dpi=150, bbox_inches='tight')
    plt.close()

    print("\n✅ Saved: tilt_batspeed_xrv_heatmap.png")


if __name__ == "__main__":
    main()
