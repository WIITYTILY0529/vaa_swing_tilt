"""
Pitch Type x Height × Swing Path Tilt: Mean xRV
- 8items  × 3items  = 24items  (8rows 3)
-  : X=SPT, Y=Mean xRV,  =xRV 
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from _paths import DATA_FILE, FIGURES_DIR

#  3 ()
def assign_height(group):
    low_t = group['plate_z'].quantile(0.33)
    high_t = group['plate_z'].quantile(0.66)
    conditions = [
        group['plate_z'] <= low_t,
        group['plate_z'] <= high_t,
        group['plate_z'] > high_t
    ]
    group['height'] = np.select(conditions, ['Low', 'Mid', 'High'], default='Mid')
    return group


def main():
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    plt.rcParams['font.family'] = 'DejaVu Sans'
    plt.rcParams['axes.unicode_minus'] = False

    # Load data
    print("📂 Loading...")
    df = pd.read_parquet(
        DATA_FILE,
        columns=['pitch_type', 'plate_z', 'swing_path_tilt', 'xrv_target'],
        engine='pyarrow'
    )
    df['plate_z'] = pd.to_numeric(df['plate_z'], errors='coerce').astype('float64')
    df['swing_path_tilt'] = pd.to_numeric(df['swing_path_tilt'], errors='coerce').astype('float64')
    df['xrv_target'] = pd.to_numeric(df['xrv_target'], errors='coerce').astype('float64')

    df = df.dropna(subset=['pitch_type', 'plate_z', 'swing_path_tilt', 'xrv_target'])
    print(f"   Valid: {len(df):,}rows")

    #  
    pitch_types = ['FF', 'SI', 'FC', 'CU', 'SL', 'ST', 'FS', 'CH']
    pitch_labels = {
        'FF': '4-Seam FB', 'SI': 'Sinker', 'FC': 'Cutter',
        'CU': 'Curveball', 'SL': 'Slider', 'ST': 'Sweeper',
        'FS': 'Splitter', 'CH': 'Changeup'
    }

    df = df[df['pitch_type'].isin(pitch_types)].copy()

    df = df.groupby('pitch_type', group_keys=False).apply(assign_height)

    # SPT 
    spt_min, spt_max = np.percentile(df['swing_path_tilt'], [2, 98])
    df = df[(df['swing_path_tilt'] >= spt_min) & (df['swing_path_tilt'] <= spt_max)]
    print(f"   SPT: {spt_min:.1f}° ~ {spt_max:.1f}°, : {len(df):,}rows")

    # Bin settings
    spt_bins = np.arange(np.floor(spt_min), np.ceil(spt_max) + 2, 2)

    # : 8rows() × 3(High/Mid/Low)
    heights = ['High', 'Mid', 'Low']
    fig, axes = plt.subplots(8, 3, figsize=(16, 22), sharex=True, sharey=True)

    for i, pt in enumerate(pitch_types):
        for j, h in enumerate(heights):
            ax = axes[i, j]
            subset = df[(df['pitch_type'] == pt) & (df['height'] == h)]
        
            if len(subset) < 50:
                ax.set_visible(False)
                continue
        
            #  
            subset_copy = subset.copy()
            subset_copy['spt_bin'] = pd.cut(subset_copy['swing_path_tilt'], bins=spt_bins)
            summary = subset_copy.groupby('spt_bin', observed=True).agg(
                mean_xrv=('xrv_target', 'mean'),
                count=('xrv_target', 'count')
            ).reset_index()
            summary = summary[summary['count'] >= 20]
        
            mids = [(interval.left + interval.right) / 2 for interval in summary['spt_bin']]
            colors = ['#b2182b' if v > 0 else '#2166ac' for v in summary['mean_xrv']]
        
            ax.bar(mids, summary['mean_xrv'], width=1.6, color=colors, alpha=0.8, edgecolor='none')
            ax.axhline(y=0, color='black', linewidth=0.5)
        
            # 
            if j == 0:
                ax.set_ylabel(pitch_labels[pt], fontsize=11, fontweight='bold')
            if i == 0:
                ax.set_title(f'{h} Zone', fontsize=12, fontweight='bold')
        
            # n 
            ax.text(0.95, 0.92, f'n={len(subset):,}', transform=ax.transAxes,
                    fontsize=7.5, ha='right', va='top', color='gray')
        
            ax.set_xlim(spt_min - 1, spt_max + 1)

    #   
    fig.text(0.5, 0.02, 'Swing Path Tilt (°)  ← Flat          Steep →', ha='center', fontsize=13)
    fig.text(0.02, 0.5, 'Mean xRV  (= / =)', va='center', rotation='vertical', fontsize=13)

    fig.suptitle('xRV by Swing Tilt: Pitch Type x Height (2021-2025)', fontsize=16, fontweight='bold', y=0.995)

    plt.tight_layout(rect=[0.03, 0.03, 1, 0.99])
    plt.savefig(FIGURES_DIR / 'pitch_height_tilt_xrv_heatmap.png', dpi=150, bbox_inches='tight')
    plt.close()

    print("\n✅ Saved: pitch_height_tilt_xrv_heatmap.png")


if __name__ == "__main__":
    main()
