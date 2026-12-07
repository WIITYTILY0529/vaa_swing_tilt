"""
plate_z ( ) vs VAA: Mean xRV 
- Y: plate_z ( )
- X: VAA ()
- :  Mean xRV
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
        columns=['vy0', 'ay', 'vz0', 'az', 'plate_z', 'xrv_target'],
        engine='pyarrow'
    )
    print(f"   Total: {len(df):,}rows")

    for col in df.columns:
        df[col] = pd.to_numeric(df[col], errors='coerce').astype('float64')

    # VAA 
    y0 = 50.0
    yf = 17.0 / 12.0
    inside_sqrt = df['vy0'].values**2 - (2 * df['ay'].values * (y0 - yf))
    vy_f = np.where(inside_sqrt >= 0, -np.sqrt(np.where(inside_sqrt >= 0, inside_sqrt, 0)), np.nan)
    t_plate = (vy_f - df['vy0'].values) / df['ay'].values
    vz_f = df['vz0'].values + (df['az'].values * t_plate)
    df['vaa'] = -np.arctan(vz_f / vy_f) * (180 / np.pi)

    # Valid data 
    mask = df[['plate_z', 'vaa', 'xrv_target']].notna().all(axis=1)
    df_valid = df[mask].copy()

    # 1~99 percentile
    vaa_min, vaa_max = np.percentile(df_valid['vaa'], [1, 99])
    pz_min, pz_max = np.percentile(df_valid['plate_z'], [1, 99])

    df_plot = df_valid[
        (df_valid['vaa'] >= vaa_min) & (df_valid['vaa'] <= vaa_max) &
        (df_valid['plate_z'] >= pz_min) & (df_valid['plate_z'] <= pz_max)
    ].copy()

    print(f"   Valid: {len(df_plot):,}rows")
    print(f"   VAA: {vaa_min:.2f}° ~ {vaa_max:.2f}°")
    print(f"   plate_z: {pz_min:.2f} ~ {pz_max:.2f} ft")

    # 2D binned statistic
    x_bins = np.arange(vaa_min, vaa_max + 0.2, 0.2)   # VAA: 0.2
    y_bins = np.arange(pz_min, pz_max + 0.1, 0.1)     # plate_z: 0.1ft

    stat, x_edges, y_edges, _ = binned_statistic_2d(
        df_plot['vaa'].values, df_plot['plate_z'].values, df_plot['xrv_target'].values,
        statistic='mean', bins=[x_bins, y_bins]
    )
    count, _, _, _ = binned_statistic_2d(
        df_plot['vaa'].values, df_plot['plate_z'].values, df_plot['xrv_target'].values,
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

    ax.set_xlabel('VAA (°)\n← Steep                    Flat →', fontsize=13)
    ax.set_ylabel('plate_z (ft)\n← Low                    High →', fontsize=13)
    ax.set_title('VAA vs  : Mean xRV (2021-2025)', fontsize=15, fontweight='bold')

    info_text = (
        "■ X-axis (VAA): more negative = Steep, closer to 0 = Flat\n"
        "■ Y-axis (plate_z): higher = high zone, lower = low zone\n"
        "■ Color: Red = positive xRV (batter favored) | Blue = negative xRV (pitcher favored)\n"
        f"■  : 0.2° × 0.1ft |  {min_samples}items  | : {len(df_plot):,}items"
    )
    ax.text(0.5, -0.13, info_text, transform=ax.transAxes,
            fontsize=9.5, ha='center', va='top',
            bbox=dict(boxstyle='round,pad=0.5', facecolor='lightyellow', alpha=0.9))

    plt.tight_layout()
    plt.subplots_adjust(bottom=0.20)
    plt.savefig(FIGURES_DIR / 'platez_vaa_xrv_heatmap.png', dpi=150, bbox_inches='tight')
    plt.close()

    print("\n✅ Saved: platez_vaa_xrv_heatmap.png")


if __name__ == "__main__":
    main()
