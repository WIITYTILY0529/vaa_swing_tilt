"""
VAA vs Swing Path Tilt: Mean xRV 
- xRV  =   ( )
- xRV  =   ( )
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import binned_statistic_2d
from _paths import DATA_FILE, FIGURES_DIR


def main():
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    # Font settings
    plt.rcParams['font.family'] = 'DejaVu Sans'
    plt.rcParams['axes.unicode_minus'] = False

    # ============================================================
    # Load data (Parquet,  )
    # ============================================================

    input_file = DATA_FILE
    print(f"📂 Loading: {input_file}")
    usecols = ['vy0', 'ay', 'vz0', 'az', 'swing_path_tilt', 'xrv_target']
    df = pd.read_parquet(input_file, columns=usecols, engine='pyarrow')
    print(f"   Total: {len(df):,}rows")

    # float64 
    for col in usecols:
        df[col] = pd.to_numeric(df[col], errors='coerce').astype('float64')

    # VAA  (  float   )
    y0 = 50.0
    yf = 17.0 / 12.0
    inside_sqrt = df['vy0']**2 - (2 * df['ay'] * (y0 - yf))
    df['vy_f'] = np.where(inside_sqrt >= 0, -np.sqrt(inside_sqrt), np.nan)
    df['t_plate'] = (df['vy_f'] - df['vy0']) / df['ay']
    df['vz_f'] = df['vz0'] + (df['az'] * df['t_plate'])
    df['vaa'] = -np.arctan(df['vz_f'] / df['vy_f']) * (180 / np.pi)

    # ============================================================
    # : swing_path_tilt, vaa, xrv_target  Valid
    # ============================================================

    mask = df[['swing_path_tilt', 'vaa', 'xrv_target']].notna().all(axis=1)
    df_valid = df[mask].copy()
    print(f"   Valid data (SPT + VAA + xRV): {len(df_valid):,}rows")

    # 1~99 percentile  
    spt_min, spt_max = np.percentile(df_valid['swing_path_tilt'], [1, 99])
    vaa_min, vaa_max = np.percentile(df_valid['vaa'], [1, 99])

    range_mask = (
        (df_valid['swing_path_tilt'] >= spt_min) & (df_valid['swing_path_tilt'] <= spt_max) &
        (df_valid['vaa'] >= vaa_min) & (df_valid['vaa'] <= vaa_max)
    )
    df_plot = df_valid[range_mask].copy()

    print(f"   Plot range : {len(df_plot):,}rows")
    print(f"   Swing Path Tilt: {spt_min:.1f}° ~ {spt_max:.1f}°")
    print(f"   VAA: {vaa_min:.2f}° ~ {vaa_max:.2f}°")
    print(f"   xRV : {df_plot['xrv_target'].mean():+.4f}")

    # ============================================================
    # 2D Binned Statistic
    # ============================================================

    x_data = df_plot['swing_path_tilt'].values
    y_data = df_plot['vaa'].values
    z_data = df_plot['xrv_target'].values

    # Bin settings
    x_bins = np.arange(spt_min, spt_max + 0.5, 0.5)  # SPT: 0.5 
    y_bins = np.arange(vaa_min, vaa_max + 0.2, 0.2)   # VAA: 0.2 

    print(f"\n    items: X(SPT)={len(x_bins)-1}, Y(VAA)={len(y_bins)-1}")

    # Mean xRV per bin
    stat, x_edges, y_edges, _ = binned_statistic_2d(
        x_data, y_data, z_data,
        statistic='mean',
        bins=[x_bins, y_bins]
    )

    #  
    count, _, _, _ = binned_statistic_2d(
        x_data, y_data, z_data,
        statistic='count',
        bins=[x_bins, y_bins]
    )

    #    
    min_samples = 30
    stat[count < min_samples] = np.nan

    filled = np.sum(~np.isnan(stat))
    total_bins = stat.size
    print(f"   Filled bins (≥{min_samples} ): {filled}/{total_bins} ({filled/total_bins*100:.1f}%)")

    # ============================================================
    # Visualization
    # ============================================================

    fig, ax = plt.subplots(figsize=(14, 10))

    # : ( , ) ~ ( , )
    cmap = plt.cm.RdBu_r  # Red = ( ), Blue = ( )
    cmap.set_bad(color='#f0f0f0')

    X, Y = np.meshgrid(x_edges, y_edges)

    #   
    vmax = np.nanpercentile(np.abs(stat), 95)
    vmin = -vmax

    im = ax.pcolormesh(X, Y, stat.T, cmap=cmap, shading='flat',
                       vmin=vmin, vmax=vmax)

    # Colorbar
    cbar = plt.colorbar(im, ax=ax, pad=0.02)
    cbar.set_label('Mean xRV\n(+: batter favored / -: pitcher favored)', fontsize=12)

    # Axis labels
    ax.set_xlabel('Swing Path Tilt (°)\n← Flat                    Steep →', fontsize=13)
    ax.set_ylabel('VAA (°)\n← Steep                    Flat →', fontsize=13)
    ax.set_title('Swing Path Tilt vs VAA: Mean xRV (2021-2025)', fontsize=15, fontweight='bold')

    # Info text
    info_text = (
        "■ X-axis (SPT): lower = Flat swing, higher = Steep swing\n"
        "■ Y-axis (VAA): more negative = Steep approach, closer to 0 = Flat approach\n"
        "■ Color: Red = positive xRV (batter favored) | Blue = negative xRV (pitcher favored)\n"
        f"■  : 0.5° × 0.2° |  {min_samples}items    | : {len(df_plot):,}items\n"
        "■ xRV:      (+: batter / -: pitcher)"
    )
    ax.text(0.5, -0.14, info_text, transform=ax.transAxes,
            fontsize=9.5, ha='center', va='top',
            bbox=dict(boxstyle='round,pad=0.5', facecolor='lightyellow', alpha=0.9))

    plt.tight_layout()
    plt.subplots_adjust(bottom=0.22)
    plt.savefig(FIGURES_DIR / 'spt_vaa_xrv_heatmap.png', dpi=150, bbox_inches='tight')
    plt.close()

    print("\n✅  : spt_vaa_xrv_heatmap.png")

    # ============================================================
    #  : SPT + VAA ( ) vs xRV
    # ============================================================

    print("\n" + "="*60)
    print("   : SPT + VAA ( ) xRV ")
    print("="*60)

    # SPT , VAA  → SPT + VAA 0  swings   
    # SPT + VAA > 0: swings   
    # SPT + VAA < 0: swings   
    df_plot['spt_plus_vaa'] = df_plot['swing_path_tilt'] + df_plot['vaa']

    print(f"  SPT + VAA : {df_plot['spt_plus_vaa'].min():.1f} ~ {df_plot['spt_plus_vaa'].max():.1f}")
    print(f"  SPT + VAA : {df_plot['spt_plus_vaa'].mean():.1f}")

    # 1  Mean xRV
    bins_match = np.arange(
        np.floor(df_plot['spt_plus_vaa'].min()),
        np.ceil(df_plot['spt_plus_vaa'].max()) + 1,
        1
    )
    df_plot['match_bin'] = pd.cut(df_plot['spt_plus_vaa'], bins=bins_match)
    summary = df_plot.groupby('match_bin', observed=True).agg(
        mean_xrv=('xrv_target', 'mean'),
        count=('xrv_target', 'count')
    ).reset_index()

    print("\n  SPT + VAA  Mean xRV (n≥100):")
    print("  " + "-"*55)
    for _, row in summary.iterrows():
        if row['count'] >= 100:
            print(f"  {str(row['match_bin']):>12s}: xRV = {row['mean_xrv']:+.4f}  (n={row['count']:,})")

    # Visualization
    fig, ax = plt.subplots(figsize=(12, 7))

    valid_summary = summary[summary['count'] >= 100].copy()
    midpoints = [(interval.left + interval.right) / 2 for interval in valid_summary['match_bin']]

    colors = ['#2166ac' if v < 0 else '#b2182b' for v in valid_summary['mean_xrv']]
    ax.bar(midpoints, valid_summary['mean_xrv'], width=0.8, color=colors, alpha=0.8, edgecolor='black', linewidth=0.5)
    ax.axhline(y=0, color='black', linewidth=1, linestyle='-')

    ax.set_xlabel('SPT + VAA (°)\n← Swing flatter than pitch     Match (0)     Swing steeper than pitch →', fontsize=13)
    ax.set_ylabel('Mean xRV', fontsize=13)
    ax.set_title('Swing-Pitch Angle Match vs xRV (2021-2025)', fontsize=14, fontweight='bold')

    info_text2 = (
        "■ X-axis: SPT + VAA (closer to 0 = better swing-pitch match)\n"
        "■ Y: Mean xRV (+: batter / -: pitcher)\n"
        "■ SPT(+) + VAA(-): sum indicates swing-pitch angle match"
    )
    ax.text(0.5, -0.18, info_text2, transform=ax.transAxes,
            fontsize=9.5, ha='center', va='top',
            bbox=dict(boxstyle='round,pad=0.5', facecolor='lightyellow', alpha=0.9))

    plt.tight_layout()
    plt.subplots_adjust(bottom=0.22)
    plt.savefig(FIGURES_DIR / 'spt_vaa_match_xrv_bar.png', dpi=150, bbox_inches='tight')
    plt.close()

    print("\n✅  : spt_vaa_match_xrv_bar.png")
    print("\n🎉   !")


if __name__ == "__main__":
    main()
