"""
xRV Calculator v4

Structure:
1. pitch_type + ver_loc → VAA
2. hor_loc + ver_loc → zone_dev → actual_spt = base_spt + zone_dev
3. actual_spt × VAA → whiff%, foul%, bip% (rate table)
4. deviation → bat speed change → effective_bs
5. actual_spt × effective_bs → BIP xRV (BIP table)
6. pitch_xrv = whiff%×(-0.103) + foul%×(-0.038) + bip%×bip_xrv + deviation_penalty
7. total_xrv = Σ usage × pitch_xrv
"""

import pandas as pd
import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.stats import binned_statistic_2d
from .paths import PROCESSED_DATA_FILE


class xRVCalculator:
    BASE_VAA = {
        'FF': -5.09, 'SI': -5.75, 'FC': -6.20, 'SL': -7.10,
        'ST': -7.18, 'CU': -9.10, 'CH': -6.75, 'FS': -6.95,
    }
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
        self._build()

    def _build(self):
        print("Building tables...")
        df = pd.read_parquet(
            PROCESSED_DATA_FILE,
            columns=['vy0','ay','vz0','az','swing_path_tilt','bat_speed',
                     'description','xrv_target','batter','game_year','stand','plate_x','plate_z'],
            engine='pyarrow'
        )
        for col in ['vy0','ay','vz0','az','swing_path_tilt','bat_speed','xrv_target','plate_x','plate_z']:
            df[col] = pd.to_numeric(df[col], errors='coerce').astype('float64')
        df['batter'] = pd.to_numeric(df['batter'], errors='coerce')
        df['game_year'] = pd.to_numeric(df['game_year'], errors='coerce')

        # VAA
        y0, yf = 50.0, 17.0/12.0
        sq = df['vy0'].values**2 - (2*df['ay'].values*(y0-yf))
        vy_f = np.where(sq>=0, -np.sqrt(np.where(sq>=0, sq, 0)), np.nan)
        t = (vy_f - df['vy0'].values) / df['ay'].values
        vz_f = df['vz0'].values + df['az'].values * t
        df['vaa'] = -np.arctan(vz_f / vy_f) * (180/np.pi)

        # Swings
        swings = df[df['swing_path_tilt'].notna()].dropna(subset=['vaa','xrv_target']).copy()
        whiff_d = ['swinging_strike','swinging_strike_blocked','foul_tip','missed_bunt']
        foul_d = ['foul','foul_bunt']
        swings['is_whiff'] = swings['description'].isin(whiff_d).astype(float)
        swings['is_bip'] = (swings['description']=='hit_into_play').astype(float)
        swings['is_foul'] = swings['description'].isin(foul_d).astype(float)

        # --- Table 1: SPT × VAA → rates ---
        self.spt_bins = np.arange(15, 50.5, 0.5)
        self.vaa_bins = np.arange(-12, -2.5, 0.25)
        self.spt_mids = (self.spt_bins[:-1]+self.spt_bins[1:])/2
        self.vaa_mids = (self.vaa_bins[:-1]+self.vaa_bins[1:])/2

        self.rates = {}
        for name, col in [('whiff','is_whiff'),('bip','is_bip'),('foul','is_foul')]:
            cnt, _, _ = np.histogram2d(swings['swing_path_tilt'].values, swings['vaa'].values, bins=[self.spt_bins, self.vaa_bins])
            s, _, _ = np.histogram2d(swings['swing_path_tilt'].values, swings['vaa'].values, bins=[self.spt_bins, self.vaa_bins], weights=swings[col].values)
            with np.errstate(divide='ignore', invalid='ignore'):
                rate = np.where(cnt>=20, s/cnt, np.nan)
            mask = np.isnan(rate)
            filled = rate.copy(); filled[mask]=0
            sm = gaussian_filter(filled, sigma=1.5)
            w = (~mask).astype(float)
            ws = gaussian_filter(w, sigma=1.5)
            with np.errstate(divide='ignore', invalid='ignore'):
                self.rates[name] = np.where(ws>0.1, sm/ws, np.nan)

        # --- Table 2: SPT × BS → BIP xRV ---
        bip = swings[swings['is_bip']==1].dropna(subset=['bat_speed'])
        self.bs_bins = np.arange(40, 90, 1)
        self.bs_mids = (self.bs_bins[:-1]+self.bs_bins[1:])/2

        stat, _, _, _ = binned_statistic_2d(
            bip['swing_path_tilt'].values, bip['bat_speed'].values, bip['xrv_target'].values,
            statistic='mean', bins=[self.spt_bins, self.bs_bins]
        )
        cnt2, _, _, _ = binned_statistic_2d(
            bip['swing_path_tilt'].values, bip['bat_speed'].values, bip['xrv_target'].values,
            statistic='count', bins=[self.spt_bins, self.bs_bins]
        )
        stat[cnt2 < 20] = np.nan
        mask2 = np.isnan(stat)
        filled2 = stat.copy(); filled2[mask2]=0
        sm2 = gaussian_filter(filled2, sigma=1.5)
        w2 = (~mask2).astype(float)
        ws2 = gaussian_filter(w2, sigma=1.5)
        with np.errstate(divide='ignore', invalid='ignore'):
            self.bip_table = np.where(ws2>0.1, sm2/ws2, np.nan)

        # --- Zone deviation ---
        self._build_zone_dev(df)
        print(f"   Ready. Swings: {len(swings):,}")

    def _build_zone_dev(self, df):
        swings = df[df['swing_path_tilt'].notna()].dropna(subset=['batter','game_year','stand','plate_x','plate_z']).copy()
        counts = swings.groupby(['batter','game_year']).size().reset_index(name='n')
        qual = counts[counts['n']>=400][['batter','game_year']]
        swings = swings.merge(qual, on=['batter','game_year'], how='inner')
        bm = swings.groupby(['batter','game_year'])['swing_path_tilt'].mean().reset_index(name='spt_mean')
        swings = swings.merge(bm, on=['batter','game_year'], how='left')
        swings['spt_dev'] = swings['swing_path_tilt'] - swings['spt_mean']
        swings['px_adj'] = np.where(swings['stand']=='L', -swings['plate_x'], swings['plate_x'])
        swings['hor'] = 'middle'
        swings.loc[swings['px_adj']<-0.3, 'hor'] = 'inside'
        swings.loc[swings['px_adj']>0.3, 'hor'] = 'outside'
        swings['ver'] = 'mid'
        swings.loc[swings['plate_z']>=2.8, 'ver'] = 'high'
        swings.loc[swings['plate_z']<=1.8, 'ver'] = 'low'
        self.zone_dev = swings.groupby(['hor','ver'])['spt_dev'].mean().to_dict()

    def _interp_rate(self, spt, vaa, field):
        table = self.rates[field]
        si = np.interp(spt, self.spt_mids, np.arange(len(self.spt_mids)))
        vi = np.interp(vaa, self.vaa_mids, np.arange(len(self.vaa_mids)))
        s0 = int(np.clip(np.floor(si), 0, table.shape[0]-2)); s1=s0+1
        v0 = int(np.clip(np.floor(vi), 0, table.shape[1]-2)); v1=v0+1
        fs, fv = si-s0, vi-v0
        return (table[s0,v0]*(1-fs)*(1-fv) + table[s1,v0]*fs*(1-fv) +
                table[s0,v1]*(1-fs)*fv + table[s1,v1]*fs*fv)

    def _interp_bip_xrv(self, spt, bs):
        si = np.interp(spt, self.spt_mids, np.arange(len(self.spt_mids)))
        bi = np.interp(bs, self.bs_mids, np.arange(len(self.bs_mids)))
        s0 = int(np.clip(np.floor(si), 0, self.bip_table.shape[0]-2)); s1=s0+1
        b0 = int(np.clip(np.floor(bi), 0, self.bip_table.shape[1]-2)); b1=b0+1
        fs, fb = si-s0, bi-b0
        val = (self.bip_table[s0,b0]*(1-fs)*(1-fb) + self.bip_table[s1,b0]*fs*(1-fb) +
               self.bip_table[s0,b1]*(1-fs)*fb + self.bip_table[s1,b1]*fs*fb)
        return val if not np.isnan(val) else 0.28

    def _resolve_vaa(self, pitch):
        if 'vaa' in pitch and pitch['vaa'] is not None:
            return pitch['vaa']
        pt = pitch.get('pitch_type', 'FF')
        ver = pitch.get('ver_loc', 'mid').lower()
        base = self.BASE_VAA.get(pt, -6.0)
        adj = self.HEIGHT_ADJ.get(pt, {}).get(ver, 0.0)
        return base + adj

    def _bat_speed_change(self, deviation):
        return -0.02163 * deviation**2 + 0.04801 * deviation + 0.90381

    # ============================================================
    # Public API
    # ============================================================

    def expected_xrv(self, pitch_mix, bat_speed, base_spt):
        """Expected xRV per pitch."""
        total_usage = sum(p['usage'] for p in pitch_mix)
        result = 0.0

        for pitch in pitch_mix:
            usage = pitch['usage'] / total_usage
            vaa = self._resolve_vaa(pitch)
            hor = pitch.get('hor_loc', 'middle')
            ver = pitch.get('ver_loc', 'mid').lower()

            # actual SPT
            zone_dev = self.zone_dev.get((hor, ver), 0.0)
            actual_spt = base_spt + zone_dev
            deviation = zone_dev

            # Rates from SPT × VAA
            wr = self._interp_rate(actual_spt, vaa, 'whiff')
            br = self._interp_rate(actual_spt, vaa, 'bip')
            fr = self._interp_rate(actual_spt, vaa, 'foul')
            total_r = wr + br + fr
            if total_r > 0:
                wr /= total_r; br /= total_r; fr /= total_r

            # Effective bat speed (deviation adjustment)
            bs_change = self._bat_speed_change(deviation)
            effective_bs = bat_speed + bs_change

            # BIP xRV from SPT × BS table
            bip_xrv = self._interp_bip_xrv(actual_spt, effective_bs)

            # Combine
            pitch_xrv = wr*(-0.1030) + fr*(-0.0376) + br*bip_xrv

            # Deviation penalty
            pitch_xrv += -0.000115 * deviation**2

            result += usage * pitch_xrv

        return result

    def compare(self, pitch_mix, batter_a, batter_b):
        a = self.expected_xrv(pitch_mix, batter_a['bat_speed'], batter_a['spt'])
        b = self.expected_xrv(pitch_mix, batter_b['bat_speed'], batter_b['spt'])
        return {'xrv_a': a, 'xrv_b': b, 'diff': a-b, 'diff_woba': (a-b)*1.25}

    def speed_change(self, pitch_mix, base_spt, old_speed, new_speed):
        old = self.expected_xrv(pitch_mix, old_speed, base_spt)
        new = self.expected_xrv(pitch_mix, new_speed, base_spt)
        return {'old_xrv': old, 'new_xrv': new, 'delta_xrv': new-old, 'delta_woba': (new-old)*1.25}

    def find_optimal_spt(self, pitch_mix, bat_speed, search_min=18, search_max=47):
        best_spt, best_xrv = None, -999
        for spt in np.arange(search_min, search_max+0.5, 0.5):
            xrv = self.expected_xrv(pitch_mix, bat_speed, spt)
            if xrv > best_xrv:
                best_xrv = xrv
                best_spt = spt
        return {'optimal_spt': best_spt, 'optimal_xrv': best_xrv}


# ============================================================
if __name__ == '__main__':
    calc = xRVCalculator()

    pitcher = [
        {'pitch_type': 'FF', 'ver_loc': 'high', 'hor_loc': 'inside',  'usage': 0.25},
        {'pitch_type': 'FF', 'ver_loc': 'mid',  'hor_loc': 'outside', 'usage': 0.20},
        {'pitch_type': 'SL', 'ver_loc': 'low',  'hor_loc': 'outside', 'usage': 0.30},
        {'pitch_type': 'CH', 'ver_loc': 'low',  'hor_loc': 'middle',  'usage': 0.25},
    ]

    print("\n=== 1. xRV by SPT (BS 72) ===")
    print("SPT\txRV")
    for spt in range(20, 44, 2):
        xrv = calc.expected_xrv(pitcher, 72, spt)
        print(f"{spt}\t{xrv:+.4f}")

    print("\n=== 2. xRV by BS (SPT 30) ===")
    print("BS\txRV")
    for bs in [62, 66, 70, 72, 74, 78, 80]:
        xrv = calc.expected_xrv(pitcher, bs, 30)
        print(f"{bs}\t{xrv:+.4f}")

    print("\n=== 3. Compare ===")
    r = calc.compare(pitcher, {'bat_speed':76,'spt':28}, {'bat_speed':68,'spt':35})
    print(f"76mph/28: {r['xrv_a']:+.4f}  68mph/35: {r['xrv_b']:+.4f}  diff: {r['diff']:+.4f}")

    print("\n=== 4. Speed +2 ===")
    for spt in [22, 30, 38]:
        r = calc.speed_change(pitcher, spt, 72, 74)
        print(f"SPT {spt}: delta={r['delta_xrv']:+.4f}")

    print("\n=== 5. Optimal ===")
    for bs in [65, 72, 78]:
        r = calc.find_optimal_spt(pitcher, bs)
        print(f"BS {bs}: Optimal SPT={r['optimal_spt']:.1f}, xRV={r['optimal_xrv']:+.4f}")
