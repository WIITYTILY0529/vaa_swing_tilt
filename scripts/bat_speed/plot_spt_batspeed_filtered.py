"""SPT  Bat Speed ( SPT bin   10% )"""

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
        columns=['swing_path_tilt', 'bat_speed'],
        engine='pyarrow'
    )
    df['swing_path_tilt'] = pd.to_numeric(df['swing_path_tilt'], errors='coerce').astype('float64')
    df['bat_speed'] = pd.to_numeric(df['bat_speed'], errors='coerce').astype('float64')
    df = df.dropna()

    spt_min, spt_max = np.percentile(df['swing_path_tilt'], [2, 98])
    df = df[(df['swing_path_tilt'] >= spt_min) & (df['swing_path_tilt'] <= spt_max)]

    bins = np.arange(np.floor(spt_min), np.ceil(spt_max) + 1, 1)
    df['spt_bin'] = pd.cut(df['swing_path_tilt'], bins=bins)

    #  bin   10% 
    df = df.groupby('spt_bin', group_keys=False, observed=True).apply(
        lambda g: g[g['bat_speed'] >= g['bat_speed'].quantile(0.10)]
    )

    print(f"After per-bin bottom 10% removal: {len(df):,}")

    summary = df.groupby('spt_bin', observed=True).agg(
        mean_speed=('bat_speed', 'mean'),
        count=('bat_speed', 'count')
    ).reset_index()
    summary = summary[summary['count'] >= 50]
    mids = [(interval.left + interval.right) / 2 for interval in summary['spt_bin']]

    fig, ax = plt.subplots(figsize=(13, 7))
    ax.bar(mids, summary['mean_speed'], width=0.8, color='#3498db', alpha=0.8, edgecolor='black', linewidth=0.5)

    #   (2 )
    for i, (x, y) in enumerate(zip(mids, summary['mean_speed'])):
        if i % 2 == 0:
            ax.text(x, y + 0.05, f'{y:.1f}', ha='center', va='bottom', fontsize=8, fontweight='bold')

    # Y    
    y_min = summary['mean_speed'].min() - 0.5
    y_max = summary['mean_speed'].max() + 0.5
    ax.set_ylim(y_min, y_max)

    ax.set_xlabel('Swing Path Tilt (°)\n← Flat                    Steep →', fontsize=13)
    ax.set_ylabel('Mean Bat Speed (mph)', fontsize=13)
    ax.set_title('Bat Speed by SPT (bottom 10% removed per bin)', fontsize=14, fontweight='bold')

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / 'spt_batspeed.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("✅ Saved: spt_batspeed.png")


if __name__ == "__main__":
    main()
