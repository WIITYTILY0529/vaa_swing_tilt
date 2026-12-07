"""
Swing Speed  (Slow/Middle/High) Tilt  xRV
- X: Swing Path Tilt
- Y: Mean xRV
- 3items  
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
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

    # Speed   (65/75)
    df['speed_group'] = pd.cut(
        df['bat_speed'],
        bins=[-np.inf, 65, 75, np.inf],
        labels=['Slow (<65 mph)', 'Middle (65-75 mph)', 'High (75+ mph)']
    )

    # SPT  
    spt_min, spt_max = np.percentile(df['swing_path_tilt'], [2, 98])
    df_plot = df[(df['swing_path_tilt'] >= spt_min) & (df['swing_path_tilt'] <= spt_max)].copy()
    print(f"   Plot range: SPT {spt_min:.1f}° ~ {spt_max:.1f}° ({len(df_plot):,}rows)")

    groups = ['Slow (<65 mph)', 'Middle (65-75 mph)', 'High (75+ mph)']
    colors = {'Slow (<65 mph)': '#2166ac', 'Middle (65-75 mph)': '#4d4d4d', 'High (75+ mph)': '#b2182b'}

    # Visualization
    fig, ax = plt.subplots(figsize=(13, 7))

    bins = np.arange(np.floor(spt_min), np.ceil(spt_max) + 1, 1)

    for group in groups:
        gdf = df_plot[df_plot['speed_group'] == group].copy()
        gdf['spt_bin'] = pd.cut(gdf['swing_path_tilt'], bins=bins)
    
        summary = gdf.groupby('spt_bin', observed=True).agg(
            mean_xrv=('xrv_target', 'mean'),
            count=('xrv_target', 'count')
        ).reset_index()
        summary = summary[summary['count'] >= 50]
    
        mids = [(interval.left + interval.right) / 2 for interval in summary['spt_bin']]
    
        ax.plot(mids, summary['mean_xrv'], color=colors[group], linewidth=2.5,
                marker='o', markersize=4, alpha=0.85, label=f"{group} (n={len(gdf):,})")

    ax.axhline(y=0, color='gray', linewidth=0.8, linestyle='--')
    ax.legend(fontsize=11, loc='best')

    ax.set_xlabel('Swing Path Tilt (°)\n← Flat                    Steep →', fontsize=13)
    ax.set_ylabel('Mean xRV\n(+: batter favored / -: pitcher favored)', fontsize=13)
    ax.set_title('xRV by Tilt, Grouped by Swing Speed (2021-2025)', fontsize=15, fontweight='bold')

    info_text = (
        "■ Slow: <65 mph | Middle: 65-75 mph | High: 75+ mph\n"
        "■ 1°  Mean xRV |  50items \n"
        f"■ : {len(df_plot):,}items"
    )
    ax.text(0.5, -0.14, info_text, transform=ax.transAxes,
            fontsize=9.5, ha='center', va='top',
            bbox=dict(boxstyle='round,pad=0.5', facecolor='lightyellow', alpha=0.9))

    plt.tight_layout()
    plt.subplots_adjust(bottom=0.20)
    plt.savefig(FIGURES_DIR / 'tilt_xrv_by_speed.png', dpi=150, bbox_inches='tight')
    plt.close()

    print("\n✅ Saved: tilt_xrv_by_speed.png")


if __name__ == "__main__":
    main()
