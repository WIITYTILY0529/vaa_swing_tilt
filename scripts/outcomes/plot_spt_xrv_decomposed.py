"""
SPT xRV : Whiff / Foul / In-Play   xRV 
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from _paths import DATA_FILE, FIGURES_DIR


def main():
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    plt.rcParams['font.family'] = 'DejaVu Sans'
    plt.rcParams['axes.unicode_minus'] = False

    print("📂 Loading...")
    df = pd.read_parquet(
        DATA_FILE,
        columns=['swing_path_tilt', 'description', 'xrv_target'],
        engine='pyarrow'
    )
    df['swing_path_tilt'] = pd.to_numeric(df['swing_path_tilt'], errors='coerce').astype('float64')
    df['xrv_target'] = pd.to_numeric(df['xrv_target'], errors='coerce').astype('float64')

    df = df.dropna(subset=['swing_path_tilt', 'xrv_target'])
    print(f"   Valid: {len(df):,}")

    # Classify outcomes
    whiff_descs = ['swinging_strike', 'swinging_strike_blocked', 'foul_tip', 'missed_bunt']
    foul_descs = ['foul', 'foul_bunt']

    df['outcome'] = 'in_play'
    df.loc[df['description'].isin(whiff_descs), 'outcome'] = 'whiff'
    df.loc[df['description'].isin(foul_descs), 'outcome'] = 'foul'

    # SPT 
    spt_min, spt_max = np.percentile(df['swing_path_tilt'], [2, 98])
    df = df[(df['swing_path_tilt'] >= spt_min) & (df['swing_path_tilt'] <= spt_max)]

    # 1 
    bins = np.arange(np.floor(spt_min), np.ceil(spt_max) + 1, 1)
    df['spt_bin'] = pd.cut(df['swing_path_tilt'], bins=bins)

    # Bin aggregation
    summary = df.groupby('spt_bin', observed=True).apply(
        lambda g: pd.Series({
            'n': len(g),
            'whiff_rate': (g['outcome'] == 'whiff').mean(),
            'foul_rate': (g['outcome'] == 'foul').mean(),
            'inplay_rate': (g['outcome'] == 'in_play').mean(),
            'xrv_whiff': g.loc[g['outcome'] == 'whiff', 'xrv_target'].mean(),
            'xrv_foul': g.loc[g['outcome'] == 'foul', 'xrv_target'].mean(),
            'xrv_inplay': g.loc[g['outcome'] == 'in_play', 'xrv_target'].mean(),
            'xrv_total': g['xrv_target'].mean(),
        })
    ).reset_index()

    summary = summary[summary['n'] >= 100]
    mids = [(interval.left + interval.right) / 2 for interval in summary['spt_bin']]

    # Visualization: 3
    fig, axes = plt.subplots(3, 1, figsize=(13, 14), sharex=True)

    # Panel 1: Outcome rates
    ax = axes[0]
    ax.plot(mids, summary['whiff_rate'] * 100, color='#e74c3c', linewidth=2.5, label='Whiff Rate')
    ax.plot(mids, summary['foul_rate'] * 100, color='#f39c12', linewidth=2.5, label='Foul Rate')
    ax.plot(mids, summary['inplay_rate'] * 100, color='#2ecc71', linewidth=2.5, label='In-Play Rate')
    ax.set_ylabel('Rate (%)', fontsize=12)
    ax.set_title('Swing Outcome Rates by SPT', fontsize=13, fontweight='bold')
    ax.legend(fontsize=10)
    ax.grid(alpha=0.3)

    # Panel 2: xRV by outcome type
    ax = axes[1]
    ax.plot(mids, summary['xrv_inplay'], color='#2ecc71', linewidth=2.5, label='In-Play xRV')
    ax.axhline(y=-0.1030, color='#e74c3c', linewidth=1, linestyle='--', alpha=0.7, label='Whiff xRV (fixed: -0.103)')
    ax.axhline(y=-0.0376, color='#f39c12', linewidth=1, linestyle='--', alpha=0.7, label='Foul xRV (fixed: -0.038)')
    ax.set_ylabel('Mean xRV', fontsize=12)
    ax.set_title('xRV by Outcome Type (Whiff/Foul are fixed, In-Play varies)', fontsize=13, fontweight='bold')
    ax.legend(fontsize=10)
    ax.grid(alpha=0.3)

    # Panel 3: Total xRV decomposition (stacked contribution)
    # contribution = rate × xRV for each outcome
    summary['contrib_whiff'] = summary['whiff_rate'] * summary['xrv_whiff']
    summary['contrib_foul'] = summary['foul_rate'] * summary['xrv_foul']
    summary['contrib_inplay'] = summary['inplay_rate'] * summary['xrv_inplay']

    ax = axes[2]
    ax.bar(mids, summary['contrib_whiff'], width=0.8, color='#e74c3c', alpha=0.8, label='Whiff contribution')
    ax.bar(mids, summary['contrib_foul'], width=0.8, bottom=summary['contrib_whiff'], color='#f39c12', alpha=0.8, label='Foul contribution')
    ax.bar(mids, summary['contrib_inplay'], width=0.8, bottom=summary['contrib_whiff'] + summary['contrib_foul'], color='#2ecc71', alpha=0.8, label='In-Play contribution')
    ax.plot(mids, summary['xrv_total'], color='black', linewidth=2, marker='o', markersize=3, label='Total xRV')
    ax.axhline(y=0, color='gray', linewidth=0.8, linestyle='-')
    ax.set_xlabel('Swing Path Tilt (°)\n← Flat                    Steep →', fontsize=12)
    ax.set_ylabel('xRV Contribution', fontsize=12)
    ax.set_title('xRV Decomposition: Rate × Value per Outcome', fontsize=13, fontweight='bold')
    ax.legend(fontsize=9, ncol=2)
    ax.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / 'spt_xrv_decomposed.png', dpi=150, bbox_inches='tight')
    plt.close()

    print("\n✅ Saved: spt_xrv_decomposed.png")


if __name__ == "__main__":
    main()
