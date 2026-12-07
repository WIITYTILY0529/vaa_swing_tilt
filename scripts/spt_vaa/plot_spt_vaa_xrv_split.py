"""SPT vs VAA heatmap: All swings (BNIP+BIP) and In-Play only, side by side"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import binned_statistic_2d
from _paths import DATA_FILE, FIGURES_DIR


def main():
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    plt.rcParams['font.family'] = 'DejaVu Sans'
    plt.rcParams['axes.unicode_minus'] = False

    print("Loading...")
    df = pd.read_parquet(
        DATA_FILE,
        columns=['vy0', 'ay', 'vz0', 'az', 'swing_path_tilt', 'xrv_target', 'description'],
        engine='pyarrow'
    )
    for col in ['vy0', 'ay', 'vz0', 'az', 'swing_path_tilt', 'xrv_target']:
        df[col] = pd.to_numeric(df[col], errors='coerce').astype('float64')

    # VAA
    y0, yf = 50.0, 17.0/12.0
    inside_sqrt = df['vy0'].values**2 - (2*df['ay'].values*(y0-yf))
    vy_f = np.where(inside_sqrt>=0, -np.sqrt(np.where(inside_sqrt>=0, inside_sqrt, 0)), np.nan)
    t = (vy_f - df['vy0'].values) / df['ay'].values
    vz_f = df['vz0'].values + df['az'].values * t
    df['vaa'] = -np.arctan(vz_f / vy_f) * (180/np.pi)

    # All swings (SPT exists)
    all_swings = df.dropna(subset=['swing_path_tilt', 'vaa', 'xrv_target']).copy()
    inplay = all_swings[all_swings['description'] == 'hit_into_play'].copy()

    print(f"   All swings: {len(all_swings):,}")
    print(f"   In-play only: {len(inplay):,}")

    # Shared range
    spt_min, spt_max = np.percentile(all_swings['swing_path_tilt'], [1, 99])
    vaa_min, vaa_max = np.percentile(all_swings['vaa'], [1, 99])

    x_bins = np.arange(spt_min, spt_max + 0.5, 0.5)
    y_bins = np.arange(vaa_min, vaa_max + 0.2, 0.2)

    fig, axes = plt.subplots(1, 2, figsize=(22, 9))
    min_samples = 30

    for ax, data, title in zip(axes, [all_swings, inplay],
                                ['All Swings (BNIP + BIP)', 'In-Play Only (BIP)']):
        sub = data[(data['swing_path_tilt']>=spt_min)&(data['swing_path_tilt']<=spt_max)&
                   (data['vaa']>=vaa_min)&(data['vaa']<=vaa_max)]

        stat, xe, ye, _ = binned_statistic_2d(
            sub['swing_path_tilt'].values, sub['vaa'].values, sub['xrv_target'].values,
            statistic='mean', bins=[x_bins, y_bins]
        )
        cnt, _, _, _ = binned_statistic_2d(
            sub['swing_path_tilt'].values, sub['vaa'].values, sub['xrv_target'].values,
            statistic='count', bins=[x_bins, y_bins]
        )
        stat[cnt < min_samples] = np.nan

        cmap = plt.cm.RdBu_r
        cmap.set_bad(color='#f0f0f0')
        X, Y = np.meshgrid(xe, ye)
        # Each panel gets its own color range
        vmin_val = np.nanpercentile(stat, 5)
        vmax_val = np.nanpercentile(stat, 95)
    
        # Gaussian smoothing for smoother appearance
        from scipy.ndimage import gaussian_filter
        stat_smooth = stat.copy()
        mask = np.isnan(stat_smooth)
        stat_smooth[mask] = 0
        stat_smooth = gaussian_filter(stat_smooth, sigma=1.5)
        # Restore NaN where original had no data
        count_mask = cnt < min_samples
        stat_smooth[count_mask] = np.nan
    
        im = ax.pcolormesh(X, Y, stat_smooth.T, cmap=cmap, shading='flat', vmin=vmin_val, vmax=vmax_val)
        plt.colorbar(im, ax=ax, pad=0.02).set_label('Mean xRV', fontsize=11)

        ax.set_xlabel('Swing Path Tilt (°)\n← Flat          Steep →', fontsize=12)
        ax.set_ylabel('VAA (°)\n← Steep          Flat →', fontsize=12)
        ax.set_title(f'{title}\n(n={len(sub):,})', fontsize=13, fontweight='bold')

    plt.suptitle('SPT vs VAA: Mean xRV (2021-2025)', fontsize=15, fontweight='bold', y=1.01)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / 'spt_vaa_xrv_heatmap_split.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("✅ Saved: spt_vaa_xrv_heatmap_split.png")


if __name__ == "__main__":
    main()
