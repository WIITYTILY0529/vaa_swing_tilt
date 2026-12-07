"""
VAA Mean xRV bar plot
- X: VAA ()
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
        columns=['vy0', 'ay', 'vz0', 'az', 'xrv_target'],
        engine='pyarrow'
    )
    print(f"   Total: {len(df):,}rows")

    for col in df.columns:
        df[col] = pd.to_numeric(df[col], errors='coerce').astype('float64')

    # VAA 
    y0, yf = 50.0, 17.0 / 12.0
    inside_sqrt = df['vy0'].values**2 - (2 * df['ay'].values * (y0 - yf))
    vy_f = np.where(inside_sqrt >= 0, -np.sqrt(np.where(inside_sqrt >= 0, inside_sqrt, 0)), np.nan)
    t_plate = (vy_f - df['vy0'].values) / df['ay'].values
    vz_f = df['vz0'].values + (df['az'].values * t_plate)
    df['vaa'] = -np.arctan(vz_f / vy_f) * (180 / np.pi)

    # Valid data
    df_valid = df[['vaa', 'xrv_target']].dropna().copy()
    print(f"   Valid: {len(df_valid):,}rows")

    # 1~99 percentile
    vaa_min, vaa_max = np.percentile(df_valid['vaa'], [1, 99])
    df_plot = df_valid[(df_valid['vaa'] >= vaa_min) & (df_valid['vaa'] <= vaa_max)].copy()
    print(f"   Plot range: {vaa_min:.2f}° ~ {vaa_max:.2f}° ({len(df_plot):,}rows)")

    # 0.5  
    bins = np.arange(np.floor(vaa_min * 2) / 2, np.ceil(vaa_max * 2) / 2 + 0.5, 0.5)
    df_plot['vaa_bin'] = pd.cut(df_plot['vaa'], bins=bins)

    summary = df_plot.groupby('vaa_bin', observed=True).agg(
        mean_xrv=('xrv_target', 'mean'),
        count=('xrv_target', 'count')
    ).reset_index()
    summary = summary[summary['count'] >= 100]

    midpoints = [(interval.left + interval.right) / 2 for interval in summary['vaa_bin']]

    # Visualization
    fig, ax = plt.subplots(figsize=(12, 7))

    colors = ['#2166ac' if v < 0 else '#b2182b' for v in summary['mean_xrv']]
    ax.bar(midpoints, summary['mean_xrv'], width=0.4, color=colors, alpha=0.8, edgecolor='black', linewidth=0.5)
    ax.axhline(y=0, color='black', linewidth=1)

    ax.set_xlabel('VAA (°)\n← Flat                    Steep →', fontsize=13)
    ax.set_ylabel('Mean xRV', fontsize=13)
    ax.set_title('VAA Mean xRV (2021-2025)', fontsize=15, fontweight='bold')
    ax.invert_xaxis()

    info_text = (
        "■ X-axis: VAA (more negative = steep, closer to 0 = flat)\n"
        "■ Y: Mean xRV (+: batter / -: pitcher)\n"
        f"■ 0.5°   |  100items  | : {len(df_plot):,}items"
    )
    ax.text(0.5, -0.15, info_text, transform=ax.transAxes,
            fontsize=9.5, ha='center', va='top',
            bbox=dict(boxstyle='round,pad=0.5', facecolor='lightyellow', alpha=0.9))

    plt.tight_layout()
    plt.subplots_adjust(bottom=0.20)
    plt.savefig(FIGURES_DIR / 'vaa_xrv_bar.png', dpi=150, bbox_inches='tight')
    plt.close()

    print("\n✅ Saved: vaa_xrv_bar.png")


if __name__ == "__main__":
    main()
