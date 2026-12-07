"""
Swing Path Tilt vs Mean xRV
- X: Swing Path Tilt ()
- Y: Mean xRV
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
        columns=['swing_path_tilt', 'xrv_target'],
        engine='pyarrow'
    )
    print(f"   Total: {len(df):,}rows")

    for col in df.columns:
        df[col] = pd.to_numeric(df[col], errors='coerce').astype('float64')

    # Valid data
    df_valid = df.dropna().copy()
    print(f"   Valid (SPT + xRV): {len(df_valid):,}rows")

    # 1~99 percentile
    spt_min, spt_max = np.percentile(df_valid['swing_path_tilt'], [1, 99])
    df_plot = df_valid[(df_valid['swing_path_tilt'] >= spt_min) & (df_valid['swing_path_tilt'] <= spt_max)].copy()
    print(f"   Plot range: {spt_min:.1f}° ~ {spt_max:.1f}° ({len(df_plot):,}rows)")

    # 1  
    bins = np.arange(np.floor(spt_min), np.ceil(spt_max) + 1, 1)
    df_plot['spt_bin'] = pd.cut(df_plot['swing_path_tilt'], bins=bins)

    summary = df_plot.groupby('spt_bin', observed=True).agg(
        mean_xrv=('xrv_target', 'mean'),
        count=('xrv_target', 'count')
    ).reset_index()
    summary = summary[summary['count'] >= 100]

    midpoints = [(interval.left + interval.right) / 2 for interval in summary['spt_bin']]

    print(f"\n   SPT  xRV (1° , n≥100):")
    for _, row in summary.iterrows():
        print(f"   {str(row['spt_bin']):>12s}: xRV = {row['mean_xrv']:+.4f}  (n={row['count']:,})")

    # Visualization
    fig, ax = plt.subplots(figsize=(12, 7))

    colors = ['#2166ac' if v < 0 else '#b2182b' for v in summary['mean_xrv']]
    ax.bar(midpoints, summary['mean_xrv'], width=0.8, color=colors, alpha=0.8, edgecolor='black', linewidth=0.5)
    ax.axhline(y=0, color='black', linewidth=1)

    ax.set_xlabel('Swing Path Tilt (°)\n← Flat                    Steep →', fontsize=13)
    ax.set_ylabel('Mean xRV', fontsize=13)
    ax.set_title('Swing Path Tilt Mean xRV (2021-2025)', fontsize=15, fontweight='bold')

    info_text = (
        "■ X: Swing Path Tilt ( ,   swings)\n"
        "■ Y: Mean xRV (+: batter / -: pitcher)\n"
        f"■ 1°   |  100items  | : {len(df_plot):,}items"
    )
    ax.text(0.5, -0.15, info_text, transform=ax.transAxes,
            fontsize=9.5, ha='center', va='top',
            bbox=dict(boxstyle='round,pad=0.5', facecolor='lightyellow', alpha=0.9))

    plt.tight_layout()
    plt.subplots_adjust(bottom=0.20)
    plt.savefig(FIGURES_DIR / 'spt_xrv_bar.png', dpi=150, bbox_inches='tight')
    plt.close()

    print("\n✅ Saved: spt_xrv_bar.png")


if __name__ == "__main__":
    main()
