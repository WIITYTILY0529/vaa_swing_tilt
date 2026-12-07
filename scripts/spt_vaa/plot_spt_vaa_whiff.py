"""SPT vs VAA: Whiff Rate heatmap"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import binned_statistic_2d
from scipy.ndimage import gaussian_filter
from _paths import DATA_FILE, FIGURES_DIR


def main():
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    plt.rcParams['font.family'] = 'DejaVu Sans'
    plt.rcParams['axes.unicode_minus'] = False

    print("Loading...")
    df = pd.read_parquet(
        DATA_FILE,
        columns=['vy0', 'ay', 'vz0', 'az', 'swing_path_tilt', 'description'],
        engine='pyarrow'
    )
    for col in ['vy0', 'ay', 'vz0', 'az', 'swing_path_tilt']:
        df[col] = pd.to_numeric(df[col], errors='coerce').astype('float64')

    # VAA
    y0, yf = 50.0, 17.0/12.0
    inside_sqrt = df['vy0'].values**2 - (2*df['ay'].values*(y0-yf))
    vy_f = np.where(inside_sqrt>=0, -np.sqrt(np.where(inside_sqrt>=0, inside_sqrt, 0)), np.nan)
    t = (vy_f - df['vy0'].values) / df['ay'].values
    vz_f = df['vz0'].values + df['az'].values * t
    df['vaa'] = -np.arctan(vz_f / vy_f) * (180/np.pi)

    # Swings only (SPT exists)
    df = df[df['swing_path_tilt'].notna()].dropna(subset=['vaa'])
    whiff_descs = ['swinging_strike', 'swinging_strike_blocked', 'foul_tip', 'missed_bunt']
    df['is_whiff'] = df['description'].isin(whiff_descs).astype(float)

    print(f"   Swings: {len(df):,}, Whiffs: {int(df['is_whiff'].sum()):,} ({df['is_whiff'].mean()*100:.1f}%)")

    # Range
    spt_min, spt_max = np.percentile(df['swing_path_tilt'], [1, 99])
    vaa_min, vaa_max = np.percentile(df['vaa'], [1, 99])
    df = df[(df['swing_path_tilt']>=spt_min)&(df['swing_path_tilt']<=spt_max)&
             (df['vaa']>=vaa_min)&(df['vaa']<=vaa_max)]

    x_bins = np.arange(spt_min, spt_max + 0.5, 0.5)
    y_bins = np.arange(vaa_min, vaa_max + 0.2, 0.2)

    stat, xe, ye, _ = binned_statistic_2d(
        df['swing_path_tilt'].values, df['vaa'].values, df['is_whiff'].values,
        statistic='mean', bins=[x_bins, y_bins]
    )
    cnt, _, _, _ = binned_statistic_2d(
        df['swing_path_tilt'].values, df['vaa'].values, df['is_whiff'].values,
        statistic='count', bins=[x_bins, y_bins]
    )

    min_samples = 30
    stat[cnt < min_samples] = np.nan

    # Smooth
    mask = np.isnan(stat)
    stat_s = stat.copy()
    stat_s[mask] = 0
    stat_s = gaussian_filter(stat_s, sigma=1.5)
    stat_s[mask] = np.nan

    # Plot
    fig, ax = plt.subplots(figsize=(14, 10))
    cmap = plt.cm.RdBu_r
    cmap.set_bad(color='#f0f0f0')

    X, Y = np.meshgrid(xe, ye)
    vmin_val = np.nanpercentile(stat_s, 5)
    vmax_val = np.nanpercentile(stat_s, 95)

    im = ax.pcolormesh(X, Y, stat_s.T, cmap=cmap, shading='flat', vmin=vmin_val, vmax=vmax_val)
    cbar = plt.colorbar(im, ax=ax, pad=0.02)
    cbar.set_label('Whiff Rate', fontsize=12)

    ax.set_xlabel('Swing Path Tilt (°)\n← Flat          Steep →', fontsize=13)
    ax.set_ylabel('VAA (°)\n← Steep          Flat →', fontsize=13)
    ax.set_title('SPT vs VAA: Whiff Rate (2021-2025)', fontsize=15, fontweight='bold')

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / 'spt_vaa_whiff_heatmap.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("✅ Saved: spt_vaa_whiff_heatmap.png")


if __name__ == "__main__":
    main()
