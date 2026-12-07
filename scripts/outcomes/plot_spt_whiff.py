"""
Swing Path Tilt swings(Whiff Rate) 
- swings   swings  SPT  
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
        columns=['swing_path_tilt', 'description', 'pitch_type', 'plate_z'],
        engine='pyarrow'
    )
    df['swing_path_tilt'] = pd.to_numeric(df['swing_path_tilt'], errors='coerce').astype('float64')
    df['plate_z'] = pd.to_numeric(df['plate_z'], errors='coerce').astype('float64')

    # SPT  rows = swings 
    df = df[df['swing_path_tilt'].notna()].copy()
    print(f"   swings : {len(df):,}rows")

    # swings 
    whiff_descs = ['swinging_strike', 'swinging_strike_blocked']
    df['is_whiff'] = df['description'].isin(whiff_descs).astype(int)

    total_whiff = df['is_whiff'].sum()
    print(f"   swings: {total_whiff:,}rows ({total_whiff/len(df)*100:.1f}%)")

    # SPT 
    spt_min, spt_max = np.percentile(df['swing_path_tilt'], [2, 98])
    df_plot = df[(df['swing_path_tilt'] >= spt_min) & (df['swing_path_tilt'] <= spt_max)].copy()

    # ============================================================
    # 1. SPT Whiff Rate (Total)
    # ============================================================
    bins = np.arange(np.floor(spt_min), np.ceil(spt_max) + 1, 1)
    df_plot['spt_bin'] = pd.cut(df_plot['swing_path_tilt'], bins=bins)

    summary = df_plot.groupby('spt_bin', observed=True).agg(
        whiff_rate=('is_whiff', 'mean'),
        count=('is_whiff', 'count')
    ).reset_index()
    summary = summary[summary['count'] >= 100]
    mids = [(interval.left + interval.right) / 2 for interval in summary['spt_bin']]

    print(f"\n   SPT Whiff Rate:")
    for _, row in summary.iterrows():
        print(f"   {str(row['spt_bin']):>12s}: {row['whiff_rate']*100:.1f}%  (n={row['count']:,})")

    # ============================================================
    # 2. : Total +  + 
    # ============================================================

    fig, axes = plt.subplots(2, 2, figsize=(14, 11))

    # (1) Total SPT vs Whiff Rate
    ax = axes[0, 0]
    ax.bar(mids, summary['whiff_rate'] * 100, width=0.8, color='#e74c3c', alpha=0.8, edgecolor='black', linewidth=0.3)
    ax.set_xlabel('Swing Path Tilt (°)', fontsize=11)
    ax.set_ylabel('Whiff Rate (%)', fontsize=11)
    ax.set_title('Overall: Whiff Rate by SPT', fontsize=12, fontweight='bold')
    ax.axhline(y=df_plot['is_whiff'].mean()*100, color='gray', linestyle='--', linewidth=1, label=f" {df_plot['is_whiff'].mean()*100:.1f}%")
    ax.legend()

    # (2)  SPT vs Whiff Rate
    ax = axes[0, 1]
    pitch_types = ['FF', 'SI', 'SL', 'CU', 'CH', 'ST']
    colors_pt = {'FF': '#e74c3c', 'SI': '#e67e22', 'SL': '#2ecc71', 'CU': '#3498db', 'CH': '#9b59b6', 'ST': '#1abc9c'}

    for pt in pitch_types:
        subset = df_plot[df_plot['pitch_type'] == pt].copy()
        if len(subset) < 500:
            continue
        subset['spt_bin'] = pd.cut(subset['swing_path_tilt'], bins=bins)
        s = subset.groupby('spt_bin', observed=True).agg(
            whiff_rate=('is_whiff', 'mean'),
            count=('is_whiff', 'count')
        ).reset_index()
        s = s[s['count'] >= 50]
        m = [(interval.left + interval.right) / 2 for interval in s['spt_bin']]
        ax.plot(m, s['whiff_rate'] * 100, color=colors_pt[pt], linewidth=2, alpha=0.8, label=pt)

    ax.set_xlabel('Swing Path Tilt (°)', fontsize=11)
    ax.set_ylabel('Whiff Rate (%)', fontsize=11)
    ax.set_title('By Pitch Type: SPT vs Whiff Rate', fontsize=12, fontweight='bold')
    ax.legend(fontsize=9, ncol=2)

    # (3)  SPT vs Whiff Rate
    ax = axes[1, 0]
    df_plot_h = df_plot[df_plot['plate_z'].notna()].copy()
    pz_33 = df_plot_h['plate_z'].quantile(0.33)
    pz_66 = df_plot_h['plate_z'].quantile(0.66)
    df_plot_h['height'] = np.select(
        [df_plot_h['plate_z'] <= pz_33, df_plot_h['plate_z'] <= pz_66, df_plot_h['plate_z'] > pz_66],
        ['Low', 'Mid', 'High'], default='Mid'
    )

    colors_h = {'Low': '#e74c3c', 'Mid': '#f39c12', 'High': '#3498db'}
    for h in ['Low', 'Mid', 'High']:
        subset = df_plot_h[df_plot_h['height'] == h].copy()
        subset['spt_bin'] = pd.cut(subset['swing_path_tilt'], bins=bins)
        s = subset.groupby('spt_bin', observed=True).agg(
            whiff_rate=('is_whiff', 'mean'),
            count=('is_whiff', 'count')
        ).reset_index()
        s = s[s['count'] >= 50]
        m = [(interval.left + interval.right) / 2 for interval in s['spt_bin']]
        ax.plot(m, s['whiff_rate'] * 100, color=colors_h[h], linewidth=2.5, alpha=0.85, label=f'{h} Zone')

    ax.set_xlabel('Swing Path Tilt (°)', fontsize=11)
    ax.set_ylabel('Whiff Rate (%)', fontsize=11)
    ax.set_title('By Height: SPT vs Whiff Rate', fontsize=12, fontweight='bold')
    ax.legend(fontsize=10)

    # (4) SPT  vs Whiff Rate (  )
    ax = axes[1, 1]
    #   SPT
    batter_mean = pd.read_parquet(DATA_FILE, columns=['batter','game_year','swing_path_tilt'], engine='pyarrow')
    batter_mean['swing_path_tilt'] = pd.to_numeric(batter_mean['swing_path_tilt'], errors='coerce').astype('float64')
    batter_mean['batter'] = pd.to_numeric(batter_mean['batter'], errors='coerce')
    batter_mean['game_year'] = pd.to_numeric(batter_mean['game_year'], errors='coerce')
    batter_mean = batter_mean.dropna()
    bm = batter_mean.groupby(['batter','game_year'])['swing_path_tilt'].mean().reset_index()
    bm.columns = ['batter','game_year','spt_mean']

    #  
    df_dev = pd.read_parquet(DATA_FILE, columns=['batter','game_year','swing_path_tilt','description'], engine='pyarrow')
    df_dev['swing_path_tilt'] = pd.to_numeric(df_dev['swing_path_tilt'], errors='coerce').astype('float64')
    df_dev['batter'] = pd.to_numeric(df_dev['batter'], errors='coerce')
    df_dev['game_year'] = pd.to_numeric(df_dev['game_year'], errors='coerce')
    df_dev = df_dev[df_dev['swing_path_tilt'].notna()].copy()
    df_dev['is_whiff'] = df_dev['description'].isin(whiff_descs).astype(int)
    df_dev = df_dev.merge(bm, on=['batter','game_year'], how='left')
    df_dev['spt_dev'] = df_dev['swing_path_tilt'] - df_dev['spt_mean']

    dev_min, dev_max = np.percentile(df_dev['spt_dev'].dropna(), [2, 98])
    df_dev = df_dev[(df_dev['spt_dev'] >= dev_min) & (df_dev['spt_dev'] <= dev_max)]

    dev_bins = np.arange(np.floor(dev_min), np.ceil(dev_max) + 1, 1)
    df_dev['dev_bin'] = pd.cut(df_dev['spt_dev'], bins=dev_bins)
    s_dev = df_dev.groupby('dev_bin', observed=True).agg(
        whiff_rate=('is_whiff', 'mean'),
        count=('is_whiff', 'count')
    ).reset_index()
    s_dev = s_dev[s_dev['count'] >= 100]
    m_dev = [(interval.left + interval.right) / 2 for interval in s_dev['dev_bin']]

    colors_dev = ['#2166ac' if v < 0 else '#b2182b' for v in m_dev]
    ax.bar(m_dev, s_dev['whiff_rate'] * 100, width=0.8, color=colors_dev, alpha=0.8, edgecolor='black', linewidth=0.3)
    ax.axhline(y=df_dev['is_whiff'].mean()*100, color='gray', linestyle='--', linewidth=1)
    ax.axvline(x=0, color='black', linewidth=1)
    ax.set_xlabel('SPT Deviation (° from batter avg)\n← Flat          Steep →', fontsize=11)
    ax.set_ylabel('Whiff Rate (%)', fontsize=11)
    ax.set_title('SPT Deviation (from avg) vs Whiff Rate', fontsize=12, fontweight='bold')

    plt.suptitle('Swing Path Tilt vs Whiff Rate (2021-2025)', fontsize=15, fontweight='bold', y=1.01)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / 'spt_whiff_analysis.png', dpi=150, bbox_inches='tight')
    plt.close()

    print("\n✅ Saved: spt_whiff_analysis.png")


if __name__ == "__main__":
    main()
