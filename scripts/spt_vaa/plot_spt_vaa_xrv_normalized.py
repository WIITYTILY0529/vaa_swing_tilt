"""
SPT vs VAA heatmap: Bat Speed Normalized (In-Play only)
- Each SPT×VAA bin's EV adjusted so all bins have league-avg bat speed
- bat speed 1 mph → EV 1.2 mph
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import binned_statistic_2d
from scipy.ndimage import gaussian_filter
from _paths import DATA_FILE, FIGURES_DIR

# Smooth
def smooth(arr, sigma=1.5):
    out = arr.copy()
    mask = np.isnan(out)
    out[mask] = 0
    out = gaussian_filter(out, sigma=sigma)
    out[mask] = np.nan
    return out


def main():
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    plt.rcParams['font.family'] = 'DejaVu Sans'
    plt.rcParams['axes.unicode_minus'] = False

    print("Loading...")
    df = pd.read_parquet(
        DATA_FILE,
        columns=['vy0', 'ay', 'vz0', 'az', 'swing_path_tilt', 'bat_speed',
                 'launch_speed', 'launch_angle', 'xrv_target', 'description'],
        engine='pyarrow'
    )
    for col in ['vy0', 'ay', 'vz0', 'az', 'swing_path_tilt', 'bat_speed',
                'launch_speed', 'launch_angle', 'xrv_target']:
        df[col] = pd.to_numeric(df[col], errors='coerce').astype('float64')

    # VAA
    y0, yf = 50.0, 17.0/12.0
    inside_sqrt = df['vy0'].values**2 - (2*df['ay'].values*(y0-yf))
    vy_f = np.where(inside_sqrt>=0, -np.sqrt(np.where(inside_sqrt>=0, inside_sqrt, 0)), np.nan)
    t = (vy_f - df['vy0'].values) / df['ay'].values
    vz_f = df['vz0'].values + df['az'].values * t
    df['vaa'] = -np.arctan(vz_f / vy_f) * (180/np.pi)

    # In-play only with all columns
    df = df[(df['description'] == 'hit_into_play')].dropna(
        subset=['swing_path_tilt', 'vaa', 'bat_speed', 'launch_speed', 'launch_angle', 'xrv_target']
    )
    print(f"   In-play valid: {len(df):,}")

    # League avg bat speed
    league_avg_bs = df['bat_speed'].mean()
    print(f"   League avg bat speed: {league_avg_bs:.1f} mph")

    # EV-LA xRV lookup table
    ev_bins_lookup = np.arange(40, 120, 1)
    la_bins_lookup = np.arange(-90, 90, 2)
    lookup, _, _, _ = binned_statistic_2d(
        df['launch_speed'].values, df['launch_angle'].values, df['xrv_target'].values,
        statistic='mean', bins=[ev_bins_lookup, la_bins_lookup]
    )

    # SPT × VAA bins
    spt_min, spt_max = np.percentile(df['swing_path_tilt'], [1, 99])
    vaa_min, vaa_max = np.percentile(df['vaa'], [1, 99])
    df = df[(df['swing_path_tilt']>=spt_min)&(df['swing_path_tilt']<=spt_max)&
             (df['vaa']>=vaa_min)&(df['vaa']<=vaa_max)]

    x_bins = np.arange(spt_min, spt_max + 0.5, 0.5)
    y_bins = np.arange(vaa_min, vaa_max + 0.2, 0.2)

    # Assign bin indices
    df['spt_bin_idx'] = np.digitize(df['swing_path_tilt'].values, x_bins) - 1
    df['vaa_bin_idx'] = np.digitize(df['vaa'].values, y_bins) - 1
    df['spt_bin_idx'] = df['spt_bin_idx'].clip(0, len(x_bins)-2)
    df['vaa_bin_idx'] = df['vaa_bin_idx'].clip(0, len(y_bins)-2)

    # For each SPT×VAA bin: compute normalized xRV
    min_samples = 30
    n_spt = len(x_bins) - 1
    n_vaa = len(y_bins) - 1

    stat_orig = np.full((n_spt, n_vaa), np.nan)
    stat_norm = np.full((n_spt, n_vaa), np.nan)

    for si in range(n_spt):
        for vi in range(n_vaa):
            mask = (df['spt_bin_idx'] == si) & (df['vaa_bin_idx'] == vi)
            subset = df[mask]
            if len(subset) < min_samples:
                continue

            stat_orig[si, vi] = subset['xrv_target'].mean()

            # Normalize: adjust EV by (league_avg - bin_avg) * 1.2
            bin_avg_bs = subset['bat_speed'].mean()
            ev_adj = (league_avg_bs - bin_avg_bs) * 1.2

            ev_shifted = subset['launch_speed'].values + ev_adj
            la_vals = subset['launch_angle'].values
            ev_idx = np.clip(np.digitize(ev_shifted, ev_bins_lookup) - 1, 0, lookup.shape[0]-1)
            la_idx = np.clip(np.digitize(la_vals, la_bins_lookup) - 1, 0, lookup.shape[1]-1)
            shifted_xrv = np.array([lookup[ei, li] for ei, li in zip(ev_idx, la_idx)])
            valid = ~np.isnan(shifted_xrv)

            if valid.sum() >= min_samples:
                stat_norm[si, vi] = shifted_xrv[valid].mean()

    filled_orig = np.sum(~np.isnan(stat_orig))
    filled_norm = np.sum(~np.isnan(stat_norm))
    print(f"   Filled bins - Original: {filled_orig}, Normalized: {filled_norm}")

    stat_orig_s = smooth(stat_orig)
    stat_norm_s = smooth(stat_norm)

    # Plot side by side
    fig, axes = plt.subplots(1, 2, figsize=(22, 9))
    X, Y = np.meshgrid(x_bins, y_bins)

    for ax, data, title in zip(axes, [stat_orig_s, stat_norm_s],
                                ['Original (actual bat speed)', f'Normalized (all → {league_avg_bs:.1f} mph)']):
        cmap = plt.cm.RdBu_r
        cmap.set_bad(color='#f0f0f0')
        vmin_val = np.nanpercentile(data, 5)
        vmax_val = np.nanpercentile(data, 95)
        im = ax.pcolormesh(X, Y, data.T, cmap=cmap, shading='flat', vmin=vmin_val, vmax=vmax_val)
        plt.colorbar(im, ax=ax, pad=0.02).set_label('Mean xRV', fontsize=11)
        ax.set_xlabel('Swing Path Tilt (°)\n← Flat          Steep →', fontsize=12)
        ax.set_ylabel('VAA (°)\n← Steep          Flat →', fontsize=12)
        ax.set_title(title, fontsize=13, fontweight='bold')

    plt.suptitle('SPT vs VAA: In-Play xRV — Bat Speed Normalized (2021-2025)', fontsize=15, fontweight='bold', y=1.01)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / 'spt_vaa_xrv_normalized.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("✅ Saved: spt_vaa_xrv_normalized.png")


if __name__ == "__main__":
    main()
