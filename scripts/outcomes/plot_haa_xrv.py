"""
HAA-based xRV analysis (mirrors VAA analysis)
- HAA: Horizontal Approach Angle
- LHB: sign flipped so + = away, - = inside for all batters
- 1. HAA bar plot (mean xRV by HAA bin)
- 2. SPT vs HAA heatmap (mean xRV)
- 3. SPT + HAA match bar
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

    # Load
    print("Loading...")
    df = pd.read_parquet(
        DATA_FILE,
        columns=['vx0', 'ax', 'vy0', 'ay', 'stand', 'swing_path_tilt', 'xrv_target'],
        engine='pyarrow'
    )
    for col in ['vx0', 'ax', 'vy0', 'ay', 'swing_path_tilt', 'xrv_target']:
        df[col] = pd.to_numeric(df[col], errors='coerce').astype('float64')

    # HAA calculation
    y0, yf = 50.0, 17.0/12.0
    inside_sqrt = df['vy0'].values**2 - (2*df['ay'].values*(y0-yf))
    vy_f = np.where(inside_sqrt>=0, -np.sqrt(np.where(inside_sqrt>=0, inside_sqrt, 0)), np.nan)
    t = (vy_f - df['vy0'].values) / df['ay'].values
    vx_f = df['vx0'].values + df['ax'].values * t
    df['haa'] = -np.arctan(vx_f / vy_f) * (180/np.pi)

    # Flip LHB so + = away, - = inside for all batters
    df.loc[df['stand'] == 'L', 'haa'] = -df.loc[df['stand'] == 'L', 'haa']

    print(f"   Total: {len(df):,}")

    # ============================================================
    # 1. HAA bar plot (all pitches with xrv_target)
    # ============================================================
    df_bar = df.dropna(subset=['haa', 'xrv_target'])
    haa_min, haa_max = np.percentile(df_bar['haa'], [1, 99])
    df_bar = df_bar[(df_bar['haa'] >= haa_min) & (df_bar['haa'] <= haa_max)]

    bins = np.arange(np.floor(haa_min*2)/2, np.ceil(haa_max*2)/2 + 0.5, 0.5)
    df_bar['haa_bin'] = pd.cut(df_bar['haa'], bins=bins)
    summary = df_bar.groupby('haa_bin', observed=True).agg(
        mean_xrv=('xrv_target', 'mean'), count=('xrv_target', 'count')
    ).reset_index()
    summary = summary[summary['count'] >= 100]
    mids = [(i.left+i.right)/2 for i in summary['haa_bin']]

    fig, ax = plt.subplots(figsize=(12, 7))
    colors = ['#2166ac' if v < 0 else '#b2182b' for v in summary['mean_xrv']]
    ax.bar(mids, summary['mean_xrv'], width=0.4, color=colors, alpha=0.8, edgecolor='black', linewidth=0.5)
    ax.axhline(y=0, color='black', linewidth=1)
    ax.set_xlabel('HAA (°, batter-adjusted)\n← Inside (toward batter)          Away (from batter) →', fontsize=13)
    ax.set_ylabel('Mean xRV', fontsize=13)
    ax.set_title('Mean xRV by HAA (2021-2025)', fontsize=15, fontweight='bold')
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / 'haa_xrv_bar.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("✅ Saved: haa_xrv_bar.png")

    # ============================================================
    # 2. SPT vs HAA heatmap
    # ============================================================
    df_hm = df.dropna(subset=['swing_path_tilt', 'haa', 'xrv_target'])
    spt_min, spt_max = np.percentile(df_hm['swing_path_tilt'], [1, 99])
    haa_min2, haa_max2 = np.percentile(df_hm['haa'], [1, 99])

    df_hm = df_hm[
        (df_hm['swing_path_tilt'] >= spt_min) & (df_hm['swing_path_tilt'] <= spt_max) &
        (df_hm['haa'] >= haa_min2) & (df_hm['haa'] <= haa_max2)
    ]
    print(f"   SPT vs HAA heatmap: {len(df_hm):,}")

    x_bins = np.arange(spt_min, spt_max + 0.5, 0.5)
    y_bins = np.arange(haa_min2, haa_max2 + 0.2, 0.2)

    stat, x_edges, y_edges, _ = binned_statistic_2d(
        df_hm['swing_path_tilt'].values, df_hm['haa'].values, df_hm['xrv_target'].values,
        statistic='mean', bins=[x_bins, y_bins]
    )
    count, _, _, _ = binned_statistic_2d(
        df_hm['swing_path_tilt'].values, df_hm['haa'].values, df_hm['xrv_target'].values,
        statistic='count', bins=[x_bins, y_bins]
    )
    stat[count < 30] = np.nan

    fig, ax = plt.subplots(figsize=(14, 10))
    cmap = plt.cm.RdBu_r
    cmap.set_bad(color='#f0f0f0')
    X, Y = np.meshgrid(x_edges, y_edges)
    vmax = np.nanpercentile(np.abs(stat), 95)
    im = ax.pcolormesh(X, Y, stat.T, cmap=cmap, shading='flat', vmin=-vmax, vmax=vmax)
    cbar = plt.colorbar(im, ax=ax, pad=0.02)
    cbar.set_label('Mean xRV (+: batter / -: pitcher)', fontsize=12)
    ax.set_xlabel('Swing Path Tilt (°)\n← Flat          Steep →', fontsize=13)
    ax.set_ylabel('HAA (°, batter-adjusted)\n← Inside          Away →', fontsize=13)
    ax.set_title('SPT vs HAA: Mean xRV (2021-2025)', fontsize=15, fontweight='bold')
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / 'spt_haa_xrv_heatmap.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("✅ Saved: spt_haa_xrv_heatmap.png")


if __name__ == "__main__":
    main()
