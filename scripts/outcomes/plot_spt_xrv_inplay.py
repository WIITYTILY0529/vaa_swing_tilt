"""SPT In-Play xRV ()"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from _paths import DATA_FILE, FIGURES_DIR


def main():
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    plt.rcParams['font.family'] = 'DejaVu Sans'
    plt.rcParams['axes.unicode_minus'] = False

    df = pd.read_parquet(
        DATA_FILE,
        columns=['swing_path_tilt', 'description', 'xrv_target'],
        engine='pyarrow'
    )
    df['swing_path_tilt'] = pd.to_numeric(df['swing_path_tilt'], errors='coerce').astype('float64')
    df['xrv_target'] = pd.to_numeric(df['xrv_target'], errors='coerce').astype('float64')

    # in-play
    df = df[(df['description'] == 'hit_into_play') & df['swing_path_tilt'].notna() & df['xrv_target'].notna()]
    print(f"In-play with SPT: {len(df):,}")

    spt_min, spt_max = np.percentile(df['swing_path_tilt'], [2, 98])
    df = df[(df['swing_path_tilt'] >= spt_min) & (df['swing_path_tilt'] <= spt_max)]

    bins = np.arange(np.floor(spt_min), np.ceil(spt_max) + 1, 1)
    df['spt_bin'] = pd.cut(df['swing_path_tilt'], bins=bins)

    summary = df.groupby('spt_bin', observed=True).agg(
        mean_xrv=('xrv_target', 'mean'),
        count=('xrv_target', 'count')
    ).reset_index()
    summary = summary[summary['count'] >= 50]
    mids = [(interval.left + interval.right) / 2 for interval in summary['spt_bin']]

    fig, ax = plt.subplots(figsize=(13, 7))
    colors = ['#2166ac' if v < 0 else '#b2182b' for v in summary['mean_xrv']]
    ax.bar(mids, summary['mean_xrv'], width=0.8, color=colors, alpha=0.8, edgecolor='black', linewidth=0.5)
    ax.axhline(y=0, color='black', linewidth=1)

    #   (2 )
    for i, (x, y) in enumerate(zip(mids, summary['mean_xrv'])):
        if i % 2 == 0:
            ax.text(x, y + 0.002, f'{y:.3f}', ha='center', va='bottom', fontsize=7.5, fontweight='bold')

    # Y    
    y_min = summary['mean_xrv'].min() - 0.01
    y_max = summary['mean_xrv'].max() + 0.01
    ax.set_ylim(y_min, y_max)

    ax.set_xlabel('Swing Path Tilt (°)\n← Flat                    Steep →', fontsize=13)
    ax.set_ylabel('Mean xRV (In-Play only)', fontsize=13)
    ax.set_title('In-Play xRV by Swing Path Tilt (2021-2025)', fontsize=15, fontweight='bold')

    # info = f"■ In-play batted balls only (xwOBA/1.25) | 1° bins | n={len(df):,}"
    # ax.text(0.5, -0.12, info, transform=ax.transAxes, fontsize=10, ha='center', va='top',
    #         bbox=dict(boxstyle='round,pad=0.5', facecolor='lightyellow', alpha=0.9))

    # plt.tight_layout()
    plt.subplots_adjust(bottom=0.16)
    plt.savefig(FIGURES_DIR / 'spt_xrv_inplay.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("✅ Saved: spt_xrv_inplay.png")


if __name__ == "__main__":
    main()
