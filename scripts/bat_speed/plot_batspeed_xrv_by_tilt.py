"""
Tilt  swings  1mph   xRV 
- Flat (20~28°), Normal (29~37°), Steep (37°+)
- X: bat_speed (mph)
- Y: Mean xRV
-      = 1mph xRV 
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import linregress
from _paths import DATA_FILE, FIGURES_DIR

# Tilt  
def classify_tilt(spt):
    if spt < 29:
        return 'Flat (20-28°)'
    elif spt < 38:
        return 'Normal (29-37°)'
    else:
        return 'Steep (38°+)'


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
    print(f"   Total: {len(df):,}rows")

    for col in df.columns:
        df[col] = pd.to_numeric(df[col], errors='coerce').astype('float64')

    # Valid data
    df_valid = df.dropna().copy()
    print(f"   Valid: {len(df_valid):,}rows")

    df_valid = df_valid[(df_valid['swing_path_tilt'] >= 20)].copy()
    df_valid['tilt_group'] = df_valid['swing_path_tilt'].apply(classify_tilt)

    # bat_speed  
    bs_min, bs_max = np.percentile(df_valid['bat_speed'], [1, 99])
    df_plot = df_valid[(df_valid['bat_speed'] >= bs_min) & (df_valid['bat_speed'] <= bs_max)].copy()
    print(f"   Plot range: bat_speed {bs_min:.1f} ~ {bs_max:.1f} mph ({len(df_plot):,}rows)")

    groups = ['Flat (20-28°)', 'Normal (29-37°)', 'Steep (38°+)']
    colors = {'Flat (20-28°)': '#2166ac', 'Normal (29-37°)': '#4d4d4d', 'Steep (38°+)': '#b2182b'}

    print(f"\n    :")
    print(f"   {'':<16s} {'n':>10s} {' (xRV/mph)':>18s} {'R²':>8s}")
    print(f"   {'-'*55}")

    # Visualization
    fig, ax = plt.subplots(figsize=(12, 7))

    for group in groups:
        gdf = df_plot[df_plot['tilt_group'] == group]
    
        # 1mph   Mean xRV
        bins = np.arange(np.floor(bs_min), np.ceil(bs_max) + 1, 1)
        gdf_binned = gdf.copy()
        gdf_binned['bs_bin'] = pd.cut(gdf_binned['bat_speed'], bins=bins)
        summary = gdf_binned.groupby('bs_bin', observed=True).agg(
            mean_xrv=('xrv_target', 'mean'),
            count=('xrv_target', 'count')
        ).reset_index()
        summary = summary[summary['count'] >= 50]
        mids = [(interval.left + interval.right) / 2 for interval in summary['bs_bin']]
    
        #   ( )
        slope, intercept, r_value, p_value, std_err = linregress(gdf['bat_speed'], gdf['xrv_target'])
    
        print(f"   {group:<16s} {len(gdf):>10,} {slope:>+18.5f} {r_value**2:>8.4f}")
    
        #    + 
        ax.scatter(mids, summary['mean_xrv'], color=colors[group], alpha=0.6, s=30, zorder=3)
    
        x_line = np.array([bs_min, bs_max])
        y_line = intercept + slope * x_line
        ax.plot(x_line, y_line, color=colors[group], linewidth=2.5, 
                label=f"{group}: {slope:+.4f} xRV/mph (R²={r_value**2:.3f})")

    ax.axhline(y=0, color='gray', linewidth=0.8, linestyle='--')
    ax.legend(fontsize=11, loc='upper left')

    ax.set_xlabel('Bat Speed (mph)', fontsize=13)
    ax.set_ylabel('Mean xRV', fontsize=13)
    ax.set_title('Bat Speed vs xRV by Tilt Group (2021-2025)', fontsize=15, fontweight='bold')

    info_text = (
        "■ Flat (20-28°) | Normal (29-37°) | Steep (38°+)\n"
        "■ Slope = xRV change per 1 mph bat speed increase\n"
        "■  = 1mph  Mean xRV |  =  \n"
        f"■ : {len(df_plot):,}items (bat_speed {bs_min:.0f}~{bs_max:.0f} mph)"
    )
    ax.text(0.5, -0.15, info_text, transform=ax.transAxes,
            fontsize=9.5, ha='center', va='top',
            bbox=dict(boxstyle='round,pad=0.5', facecolor='lightyellow', alpha=0.9))

    plt.tight_layout()
    plt.subplots_adjust(bottom=0.22)
    plt.savefig(FIGURES_DIR / 'batspeed_xrv_by_tilt.png', dpi=150, bbox_inches='tight')
    plt.close()

    print("\n✅ Saved: batspeed_xrv_by_tilt.png")


if __name__ == "__main__":
    main()
