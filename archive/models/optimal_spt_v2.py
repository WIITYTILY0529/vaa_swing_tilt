"""
Optimal SPT Model v2

Given a pitcher's pitch mix (location, pitch_type or VAA, usage%), and a batter's bat speed,
find the swing path tilt that maximizes expected xRV.

=== Calculation Process ===

For each candidate SPT, expected xRV is:

  E[xRV] = Σ (usage_i × xRV_at_spt_for_pitch_i)

Where xRV for a single pitch at a given SPT is decomposed as:

  xRV(spt) = whiff_rate(spt, vaa) × (-0.1030)       [whiff penalty]
           + foul_rate(spt, vaa)  × (-0.0376)        [foul penalty]
           + bip_rate(spt, vaa)   × xRV_bip(spt, bat_speed)  [in-play value]

Components:
- whiff_rate(spt, vaa): from SPT×VAA whiff heatmap lookup
- foul_rate: approximated as (1 - whiff_rate - bip_rate)
- bip_rate(spt, vaa): from SPT×VAA BIP rate heatmap
- xRV_bip(spt, bat_speed): from SPT→BIP xRV lookup, adjusted by bat speed
  - Adjustment: (bat_speed - 71.1) × 1.2 mph EV × 0.015 xRV/mph

VAA is derived from pitch_type + height:
  VAA(pitch, height) = base_vaa[pitch] + height_adj[height]
  height_adj: High=+0.65, Mid=0, Low=-0.65

=== Usage ===

model = OptimalSPTModel()
result = model.find_optimal(
    pitch_mix=[
        {'pitch_type': 'FF', 'height': 'high', 'location': 'inside', 'usage': 0.30},
        {'pitch_type': 'SL', 'height': 'low', 'location': 'outside', 'usage': 0.25},
        {'pitch_type': 'CU', 'height': 'low', 'location': 'middle', 'usage': 0.15},
    ],
    bat_speed=72.0
)
# Or specify VAA directly:
result = model.find_optimal(
    pitch_mix=[
        {'vaa': -4.8, 'location': 'inside', 'usage': 0.30},
    ],
    bat_speed=72.0
)
"""

import pandas as pd
import numpy as np
from scipy.stats import binned_statistic_2d
from scipy.ndimage import gaussian_filter
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_FILE = PROJECT_ROOT / "data" / "processed" / "statcast_2021_2025_xrv.parquet"


class OptimalSPTModel:
    # Base VAA per pitch type (zone 4-5-6 mid average)
    BASE_VAA = {
        'FF': -5.09, 'SI': -5.75, 'FC': -6.20, 'SL': -7.10,
        'ST': -7.18, 'CU': -9.10, 'CH': -6.75, 'FS': -6.95,
    }
    # Height adjustment per pitch type (relative to mid)
    HEIGHT_ADJ = {
        'FF':  {'high': +0.67, 'mid': 0.0, 'low': -0.69},
        'SI':  {'high': +0.68, 'mid': 0.0, 'low': -0.69},
        'FC':  {'high': +0.71, 'mid': 0.0, 'low': -0.75},
        'SL':  {'high': +0.66, 'mid': 0.0, 'low': -0.70},
        'ST':  {'high': +0.60, 'mid': 0.0, 'low': -0.69},
        'CU':  {'high': +0.53, 'mid': 0.0, 'low': -0.62},
        'CH':  {'high': +0.63, 'mid': 0.0, 'low': -0.66},
        'FS':  {'high': +0.65, 'mid': 0.0, 'low': -0.65},
    }

    def __init__(self):
        self._build_tables()
        self._build_zone_deviation()

    def _build_tables(self):
        """Build SPT×VAA lookup tables from raw data (location-independent)."""
        print("Building model tables...")
        df = pd.read_parquet(
            DATA_FILE,
            columns=['vy0', 'ay', 'vz0', 'az', 'swing_path_tilt',
                     'description', 'xrv_target'],
            engine='pyarrow'
        )
        for col in ['vy0', 'ay', 'vz0', 'az', 'swing_path_tilt', 'xrv_target']:
            df[col] = pd.to_numeric(df[col], errors='coerce').astype('float64')

        # VAA
        y0, yf = 50.0, 17.0/12.0
        inside_sqrt = df['vy0'].values**2 - (2*df['ay'].values*(y0-yf))
        vy_f = np.where(inside_sqrt>=0, -np.sqrt(np.where(inside_sqrt>=0, inside_sqrt, 0)), np.nan)
        t = (vy_f - df['vy0'].values) / df['ay'].values
        vz_f = df['vz0'].values + df['az'].values * t
        df['vaa'] = -np.arctan(vz_f / vy_f) * (180/np.pi)

        # Swings only
        swings = df[df['swing_path_tilt'].notna()].dropna(subset=['vaa', 'xrv_target']).copy()

        # Classify outcomes
        whiff_descs = ['swinging_strike', 'swinging_strike_blocked', 'foul_tip', 'missed_bunt']
        foul_descs = ['foul', 'foul_bunt']
        swings['is_whiff'] = swings['description'].isin(whiff_descs).astype(float)
        swings['is_bip'] = (swings['description'] == 'hit_into_play').astype(float)
        swings['is_foul'] = swings['description'].isin(foul_descs).astype(float)

        # Bin definitions
        self.spt_bins = np.arange(15, 50.5, 0.5)
        self.vaa_bins = np.arange(-12, -2.5, 0.25)
        self.spt_mids = (self.spt_bins[:-1] + self.spt_bins[1:]) / 2
        self.vaa_mids = (self.vaa_bins[:-1] + self.vaa_bins[1:]) / 2

        # Build single SPT×VAA table (no location split)
        self.rate_table = self._build_rate_table(swings)

        # BIP xRV table
        bip = swings[swings['is_bip'] == 1]
        count_bip, _, _ = np.histogram2d(
            bip['swing_path_tilt'].values, bip['vaa'].values,
            bins=[self.spt_bins, self.vaa_bins]
        )
        xrv_sum, _, _ = np.histogram2d(
            bip['swing_path_tilt'].values, bip['vaa'].values,
            bins=[self.spt_bins, self.vaa_bins],
            weights=bip['xrv_target'].values
        )
        with np.errstate(divide='ignore', invalid='ignore'):
            self.bip_xrv = np.where(count_bip >= 20, xrv_sum / count_bip, np.nan)

        print(f"   Model ready. Swings: {len(swings):,}")

    def _build_zone_deviation(self):
        """Build hor_loc × ver_loc → SPT deviation table."""
        df = pd.read_parquet(
            DATA_FILE,
            columns=['batter', 'game_year', 'stand', 'plate_x', 'plate_z', 'swing_path_tilt'],
            engine='pyarrow'
        )
        df['plate_x'] = pd.to_numeric(df['plate_x'], errors='coerce').astype('float64')
        df['plate_z'] = pd.to_numeric(df['plate_z'], errors='coerce').astype('float64')
        df['swing_path_tilt'] = pd.to_numeric(df['swing_path_tilt'], errors='coerce').astype('float64')
        df['batter'] = pd.to_numeric(df['batter'], errors='coerce')
        df['game_year'] = pd.to_numeric(df['game_year'], errors='coerce')
        df = df.dropna()

        # 400+ swings filter
        counts = df.groupby(['batter', 'game_year']).size().reset_index(name='n')
        qualified = counts[counts['n'] >= 400][['batter', 'game_year']]
        df = df.merge(qualified, on=['batter', 'game_year'], how='inner')

        # Batter-season avg
        bm = df.groupby(['batter', 'game_year'])['swing_path_tilt'].mean().reset_index(name='spt_mean')
        df = df.merge(bm, on=['batter', 'game_year'], how='left')
        df['spt_dev'] = df['swing_path_tilt'] - df['spt_mean']

        # Adjust plate_x: LHB flip
        df['px_adj'] = np.where(df['stand'] == 'L', -df['plate_x'], df['plate_x'])

        # Classify hor_loc and ver_loc
        df['hor_loc'] = 'middle'
        df.loc[df['px_adj'] < -0.3, 'hor_loc'] = 'inside'
        df.loc[df['px_adj'] > 0.3, 'hor_loc'] = 'outside'

        df['ver_loc'] = 'mid'
        df.loc[df['plate_z'] >= 2.8, 'ver_loc'] = 'high'
        df.loc[df['plate_z'] <= 1.8, 'ver_loc'] = 'low'

        # Compute mean SPT deviation per hor_loc × ver_loc
        self.zone_dev = df.groupby(['hor_loc', 'ver_loc'])['spt_dev'].mean().to_dict()
        print("   Zone SPT deviations:")
        for (h, v), dev in sorted(self.zone_dev.items()):
            print(f"     {h:<8s} {v:<4s}: {dev:+.2f}°")

    def _build_rate_table(self, data):
        """Build whiff/foul/bip rate table (SPT × VAA, location-independent)."""
        count, _, _ = np.histogram2d(
            data['swing_path_tilt'].values, data['vaa'].values,
            bins=[self.spt_bins, self.vaa_bins]
        )
        whiff_sum, _, _ = np.histogram2d(
            data['swing_path_tilt'].values, data['vaa'].values,
            bins=[self.spt_bins, self.vaa_bins],
            weights=data['is_whiff'].values
        )
        bip_sum, _, _ = np.histogram2d(
            data['swing_path_tilt'].values, data['vaa'].values,
            bins=[self.spt_bins, self.vaa_bins],
            weights=data['is_bip'].values
        )
        foul_sum, _, _ = np.histogram2d(
            data['swing_path_tilt'].values, data['vaa'].values,
            bins=[self.spt_bins, self.vaa_bins],
            weights=data['is_foul'].values
        )

        min_n = 20
        with np.errstate(divide='ignore', invalid='ignore'):
            whiff_rate = np.where(count >= min_n, whiff_sum / count, np.nan)
            bip_rate = np.where(count >= min_n, bip_sum / count, np.nan)
            foul_rate = np.where(count >= min_n, foul_sum / count, np.nan)

        # Smooth with normalized weights
        for arr in [whiff_rate, bip_rate, foul_rate]:
            mask = np.isnan(arr)
            arr_filled = arr.copy()
            arr_filled[mask] = 0
            smoothed = gaussian_filter(arr_filled, sigma=1.5)
            weight = (~mask).astype(float)
            weight_smooth = gaussian_filter(weight, sigma=1.5)
            with np.errstate(divide='ignore', invalid='ignore'):
                arr[:] = np.where(weight_smooth > 0.1, smoothed / weight_smooth, np.nan)

        return {'whiff_rate': whiff_rate, 'bip_rate': bip_rate, 'foul_rate': foul_rate}

    def _lookup(self, spt, vaa, field):
        """Bilinear interpolation from SPT×VAA rate table."""
        table = self.rate_table
        si = np.interp(spt, self.spt_mids, np.arange(len(self.spt_mids)))
        vi = np.interp(vaa, self.vaa_mids, np.arange(len(self.vaa_mids)))

        si0 = int(np.clip(np.floor(si), 0, table[field].shape[0]-2))
        si1 = si0 + 1
        vi0 = int(np.clip(np.floor(vi), 0, table[field].shape[1]-2))
        vi1 = vi0 + 1

        fs = si - si0
        fv = vi - vi0

        val = (table[field][si0, vi0] * (1-fs) * (1-fv) +
               table[field][si1, vi0] * fs * (1-fv) +
               table[field][si0, vi1] * (1-fs) * fv +
               table[field][si1, vi1] * fs * fv)
        return val

    def _get_bip_xrv(self, spt, vaa):
        """Get BIP xRV for given SPT and VAA."""
        si = np.interp(spt, self.spt_mids, np.arange(len(self.spt_mids)))
        vi = np.interp(vaa, self.vaa_mids, np.arange(len(self.vaa_mids)))
        si0 = int(np.clip(np.floor(si), 0, self.bip_xrv.shape[0]-2))
        si1 = si0 + 1
        vi0 = int(np.clip(np.floor(vi), 0, self.bip_xrv.shape[1]-2))
        vi1 = vi0 + 1
        fs = si - si0
        fv = vi - vi0

        vals = [self.bip_xrv[si0,vi0], self.bip_xrv[si1,vi0],
                self.bip_xrv[si0,vi1], self.bip_xrv[si1,vi1]]
        # Handle NaN
        valid_vals = [v for v in vals if not np.isnan(v)]
        if not valid_vals:
            return 0.28  # league avg BIP xRV fallback
        return np.nanmean(vals)  # simplified

    def get_zone_deviation(self, hor_loc, ver_loc):
        """Get expected SPT deviation for a zone."""
        return self.zone_dev.get((hor_loc, ver_loc), 0.0)

    def xrv_for_pitch(self, spt, vaa, hor_loc, ver_loc, bat_speed):
        """
        Calculate expected xRV for a single pitch given candidate SPT.

        The candidate SPT is the batter's actual swing tilt.
        Zone deviation tells us how much the batter naturally adjusts —
        we use the SPT×VAA table directly with the candidate SPT.
        """
        whiff_r = self._lookup(spt, vaa, 'whiff_rate')
        bip_r = self._lookup(spt, vaa, 'bip_rate')
        foul_r = self._lookup(spt, vaa, 'foul_rate')

        # Normalize rates
        total = whiff_r + bip_r + foul_r
        if total > 0:
            whiff_r /= total
            bip_r /= total
            foul_r /= total

        # BIP xRV with bat speed adjustment
        bip_xrv = self._get_bip_xrv(spt, vaa)
        ev_adj = (bat_speed - 71.1) * 1.2  # bat speed → EV
        bip_xrv_adj = bip_xrv + ev_adj * 0.015  # EV → xRV

        xrv = (whiff_r * (-0.1030) +
               foul_r * (-0.0376) +
               bip_r * bip_xrv_adj)
        return xrv

    def _resolve_vaa(self, pitch):
        """Resolve VAA from pitch dict. Uses 'vaa' if given, else pitch_type + ver_loc."""
        if 'vaa' in pitch and pitch['vaa'] is not None:
            return pitch['vaa']
        pt = pitch.get('pitch_type', 'FF')
        ver_loc = pitch.get('ver_loc', pitch.get('height', 'mid')).lower()
        base = self.BASE_VAA.get(pt, -6.0)
        adj_table = self.HEIGHT_ADJ.get(pt, {'high': +0.65, 'mid': 0.0, 'low': -0.65})
        adj = adj_table.get(ver_loc, 0.0)
        return base + adj

    def find_optimal(self, pitch_mix, bat_speed):
        """
        Find optimal SPT given a pitcher's pitch mix and batter's bat speed.

        Args:
            pitch_mix: list of dicts with keys:
                - pitch_type: 'FF', 'SL', etc. (or provide 'vaa' directly)
                - ver_loc: 'high', 'mid', 'low'
                - hor_loc: 'inside', 'middle', 'outside'
                - usage: float (0-1)
            bat_speed: float (mph)

        Returns:
            dict with optimal_spt, optimal_xrv, zone_adjusted_spt, candidates
        """
        # Normalize usage
        total_usage = sum(p['usage'] for p in pitch_mix)
        for p in pitch_mix:
            p['usage_norm'] = p['usage'] / total_usage

        candidates = np.arange(18, 48, 0.5)
        results = []

        for spt in candidates:
            weighted_xrv = 0
            for pitch in pitch_mix:
                vaa = self._resolve_vaa(pitch)
                hor_loc = pitch.get('hor_loc', pitch.get('location', 'middle'))
                ver_loc = pitch.get('ver_loc', pitch.get('height', 'mid')).lower()

                # Zone deviation: how much the batter naturally adjusts SPT at this zone
                zone_dev = self.get_zone_deviation(hor_loc, ver_loc)

                # The actual SPT the batter would use at this zone
                # If batter's "base" SPT intent is `spt`, at this zone they'd swing at spt + zone_dev
                actual_spt = spt + zone_dev

                xrv = self.xrv_for_pitch(actual_spt, vaa, hor_loc, ver_loc, bat_speed)
                weighted_xrv += pitch['usage_norm'] * xrv
            results.append({'spt': spt, 'xrv': weighted_xrv})

        results_df = pd.DataFrame(results)
        best_idx = results_df['xrv'].idxmax()
        best = results_df.loc[best_idx]

        return {
            'optimal_spt': best['spt'],
            'optimal_xrv': best['xrv'],
            'candidates': results_df,
        }

    def compare_bat_speeds(self, pitch_mix, speeds):
        """
        Compare optimal SPT across different bat speeds.

        Args:
            pitch_mix: same as find_optimal
            speeds: list of bat speeds to compare

        Returns:
            DataFrame with bat_speed, optimal_spt, optimal_xrv
        """
        rows = []
        for bs in speeds:
            result = self.find_optimal(pitch_mix, bs)
            rows.append({
                'bat_speed': bs,
                'optimal_spt': result['optimal_spt'],
                'optimal_xrv': result['optimal_xrv'],
            })
        return pd.DataFrame(rows)


# ============================================================
# Demo
# ============================================================
if __name__ == '__main__':
    model = OptimalSPTModel()

    print("\n" + "="*60)
    print("  DEMO 1: Optimal SPT for a pitch mix (pitch_type + height)")
    print("="*60)

    # Example: RHP with FF/SL/CU mix
    pitch_mix = [
        {'pitch_type': 'FF', 'ver_loc': 'high', 'hor_loc': 'inside',  'usage': 0.20},
        {'pitch_type': 'FF', 'ver_loc': 'mid',  'hor_loc': 'middle',  'usage': 0.15},
        {'pitch_type': 'FF', 'ver_loc': 'mid',  'hor_loc': 'outside', 'usage': 0.10},
        {'pitch_type': 'SL', 'ver_loc': 'low',  'hor_loc': 'outside', 'usage': 0.25},
        {'pitch_type': 'CU', 'ver_loc': 'low',  'hor_loc': 'middle',  'usage': 0.15},
        {'pitch_type': 'SI', 'ver_loc': 'low',  'hor_loc': 'inside',  'usage': 0.15},
    ]

    print("\n  Pitch mix:")
    for p in pitch_mix:
        vaa = model._resolve_vaa(p)
        zone_dev = model.get_zone_deviation(p['hor_loc'], p['ver_loc'])
        print(f"    {p['pitch_type']} {p['ver_loc']:<4s} {p['hor_loc']:<8s} usage={p['usage']:.0%} → VAA={vaa:+.2f}°, zone_dev={zone_dev:+.1f}°")

    for bs in [63, 68, 72, 76, 80]:
        result = model.find_optimal(pitch_mix, bat_speed=bs)
        print(f"\n  Bat Speed {bs} mph → Optimal SPT: {result['optimal_spt']:.1f}°, xRV: {result['optimal_xrv']:+.4f}")

    print("\n" + "="*60)
    print("  DEMO 2: How optimal SPT changes with bat speed")
    print("="*60)

    speeds = list(range(60, 82, 2))
    comparison = model.compare_bat_speeds(pitch_mix, speeds)
    print(f"\n  {'Bat Speed':>10s} | {'Optimal SPT':>11s} | {'xRV':>8s}")
    print("  " + "-"*35)
    for _, row in comparison.iterrows():
        print(f"  {row['bat_speed']:>8.0f} mph | {row['optimal_spt']:>10.1f}° | {row['optimal_xrv']:>+7.4f}")

    print("\n" + "="*60)
    print("  DEMO 3: Different pitcher profiles")
    print("="*60)

    # Power pitcher (high FF dominant)
    power = [
        {'pitch_type': 'FF', 'ver_loc': 'high', 'hor_loc': 'inside',  'usage': 0.35},
        {'pitch_type': 'FF', 'ver_loc': 'high', 'hor_loc': 'outside', 'usage': 0.25},
        {'pitch_type': 'FF', 'ver_loc': 'mid',  'hor_loc': 'middle',  'usage': 0.20},
        {'pitch_type': 'SL', 'ver_loc': 'mid',  'hor_loc': 'outside', 'usage': 0.20},
    ]

    # Breaking ball pitcher (CU/SL heavy, low zone)
    breaking = [
        {'pitch_type': 'CU', 'ver_loc': 'low',  'hor_loc': 'middle',  'usage': 0.25},
        {'pitch_type': 'SL', 'ver_loc': 'low',  'hor_loc': 'outside', 'usage': 0.30},
        {'pitch_type': 'CH', 'ver_loc': 'low',  'hor_loc': 'outside', 'usage': 0.15},
        {'pitch_type': 'FF', 'ver_loc': 'high', 'hor_loc': 'inside',  'usage': 0.15},
        {'pitch_type': 'FF', 'ver_loc': 'mid',  'hor_loc': 'middle',  'usage': 0.15},
    ]

    print(f"\n  {'Pitcher Type':<20s} | {'BS 65':>8s} | {'BS 72':>8s} | {'BS 78':>8s}")
    print("  " + "-"*50)
    for name, mix in [('Power (high FF)', power), ('Breaking (low CU/SL)', breaking)]:
        spts = []
        for bs in [65, 72, 78]:
            r = model.find_optimal(mix, bs)
            spts.append(f"{r['optimal_spt']:.1f}°")
        print(f"  {name:<20s} | {spts[0]:>8s} | {spts[1]:>8s} | {spts[2]:>8s}")
