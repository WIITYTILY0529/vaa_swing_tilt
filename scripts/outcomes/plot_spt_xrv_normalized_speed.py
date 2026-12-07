"""
SPT In-Play xRV (bat speed   )
-  SPT bin  bat speed   
- EV  xRV  (EV-LA heatmap lookup)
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
        columns=['description', 'swing_path_tilt', 'bat_speed', 'launch_speed', 'launch_angle', 'xrv_target'],
        engine='pyarrow'
    )
    for col in ['swing_path_tilt', 'bat_speed', 'launch_speed', 'launch_angle', 'xrv_target']:
        df[col] = pd.to_numeric(df[col], errors='coerce').astype('float64')

    # in-play +   Valid
    df = df[(df['description'] == 'hit_into_play')].dropna()
    print(f"   In-play with all cols: {len(df):,}")

    #   bat speed (in-play )
    league_avg_bs = df['bat_speed'].mean()
    print(f"   League avg bat speed (in-play): {league_avg_bs:.1f} mph")

    # EV-LA xRV lookup table 
    ev_bins = np.arange(40, 120, 1)  # 1 mph
    la_bins = np.arange(-90, 90, 2)  # 2 degrees

    stat_lookup, ev_edges, la_edges, _ = binned_statistic_2d(
        df['launch_speed'].values, df['launch_angle'].values, df['xrv_target'].values,
        statistic='mean', bins=[ev_bins, la_bins]
    )

    # SPT 
    spt_min, spt_max = np.percentile(df['swing_path_tilt'], [2, 98])
    df = df[(df['swing_path_tilt'] >= spt_min) & (df['swing_path_tilt'] <= spt_max)]

    bins = np.arange(np.floor(spt_min), np.ceil(spt_max) + 1, 1)
    df['spt_bin'] = pd.cut(df['swing_path_tilt'], bins=bins)

    #  bin  bat speed    → EV 
    # : bat speed 1 mph → exit velo 1.2 mph
    bin_means = df.groupby('spt_bin', observed=True)['bat_speed'].mean()

    results = []
    for spt_bin in bin_means.index:
        subset = df[df['spt_bin'] == spt_bin]
        if len(subset) < 50:
            continue

        bin_avg_bs = bin_means[spt_bin]
        ev_adjustment = (league_avg_bs - bin_avg_bs) * 1.2  # bat speed 1 mph → EV 1.2 mph

        #  EV xRV lookup
        ev_shifted = subset['launch_speed'].values + ev_adjustment
        la_vals = subset['launch_angle'].values

        ev_idx = np.digitize(ev_shifted, ev_bins) - 1
        la_idx = np.digitize(la_vals, la_bins) - 1
        ev_idx = np.clip(ev_idx, 0, stat_lookup.shape[0] - 1)
        la_idx = np.clip(la_idx, 0, stat_lookup.shape[1] - 1)

        shifted_xrv = np.array([stat_lookup[ei, li] for ei, li in zip(ev_idx, la_idx)])
        valid = ~np.isnan(shifted_xrv)

        if valid.sum() < 30:
            continue

        results.append({
            'spt_bin': spt_bin,
            'mid': (spt_bin.left + spt_bin.right) / 2,
            'original_xrv': subset['xrv_target'].mean(),
            'normalized_xrv': shifted_xrv[valid].mean(),
            'bin_bs': bin_avg_bs,
            'ev_adj': ev_adjustment,
            'n': len(subset),
        })

    res = pd.DataFrame(results)

    print(f"\n{'SPT':>6s} | {'Bin BS':>7s} | {'EV adj':>7s} | {'Original':>9s} | {'Normalized':>11s} | {'Diff':>7s}")
    print("-" * 60)
    for _, r in res.iterrows():
        print(f"{r['mid']:>5.0f}° | {r['bin_bs']:>6.1f} | {r['ev_adj']:>+6.1f} | {r['original_xrv']:>+9.4f} | {r['normalized_xrv']:>+11.4f} | {r['normalized_xrv']-r['original_xrv']:>+7.4f}")

    # Visualization:  vs 
    fig, ax = plt.subplots(figsize=(13, 7))

    ax.plot(res['mid'], res['original_xrv'], color='gray', linewidth=2, marker='o', markersize=4, alpha=0.6, label='Original (actual bat speed)')
    ax.plot(res['mid'], res['normalized_xrv'], color='#e74c3c', linewidth=2.5, marker='s', markersize=4, label=f'Normalized (all bins → {league_avg_bs:.1f} mph)')

    #   (, 3 )
    for i, (x, y) in enumerate(zip(res['mid'], res['normalized_xrv'])):
        if i % 3 == 0:
            ax.text(x, y + 0.003, f'{y:.3f}', ha='center', va='bottom', fontsize=7.5, color='#e74c3c', fontweight='bold')

    y_min = min(res['original_xrv'].min(), res['normalized_xrv'].min()) - 0.01
    y_max = max(res['original_xrv'].max(), res['normalized_xrv'].max()) + 0.015
    ax.set_ylim(y_min, y_max)

    ax.set_xlabel('Swing Path Tilt (°)\n← Flat                    Steep →', fontsize=13)
    ax.set_ylabel('Mean xRV (In-Play)', fontsize=13)
    ax.set_title(f'In-Play xRV by SPT: Bat Speed Normalized to League Avg ({league_avg_bs:.1f} mph)', fontsize=14, fontweight='bold')
    ax.legend(fontsize=11)
    ax.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / 'spt_xrv_inplay_normalized.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("\n✅ Saved: spt_xrv_inplay_normalized.png")


if __name__ == "__main__":
    main()
