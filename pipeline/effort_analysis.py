"""Task 2's question: how much does acceleration-based effort "buy" a team in future pitch control?

Unit: every official Task 1/2 window (1,839; 40 s of play before the cutoff, 40 s after). For each window and team
we measure effort over the 40 s before the cutoff in six ways, all from the supplied tracking fields:

  mb_effort40       Mortensen & Bornn (2020) effort: the supplied rolling 40-s sum of |acceleration| * dt, team mean
  acc_load10        the same over the last 10 s only (recent load)
  distance40        metres covered in the last 40 s, team mean
  hi_distance40     metres covered above 5.5 m/s (19.8 km/h), team mean
  hard_accels40     seconds spent accelerating hard (speed up > 2.5 m/s within 1 s), per player (bursts)
  effort_off_ball   Mortensen-Bornn effort accumulated while the other team had the ball (Team Tech 1's key variable)

Each metric enters as the home-minus-away difference, standardised (1 SD over all windows). Outcome: the change in
the home share of the pitch (percentage points) from the cutoff to +10, +20 and +40 s.

(1) What does one extra SD of effort buy? OLS of the change on the effort difference, controlling for the current
    share, who has the ball, where the ball is (home attacking direction), the share's 5-s trend and match fixed
    effects. Uncertainty: the same regression within each match separately (six slopes); we report their mean, a 95%
    t-interval across matches (5 df) and in how many matches the slope is positive.
(2) Does effort help a forecast? Leave one match out: linear forecast of the change with the controls alone vs
    controls + the metric; reported as the change in MAE (points). Our full gradient-boosting control model was tested
    the same way with and without its ten effort features (results/lomo_results.json).

Usage: python pipeline/effort_analysis.py --data WORK/data --out results/effort_analysis.json
"""
import argparse
import glob
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from football_insights import home_attack_sign  # noqa: E402

FPS, W = 25, 1000
METRICS = ['mb_effort40', 'acc_load10', 'distance40', 'hi_distance40', 'hard_accels40', 'effort_off_ball']
LABELS = {'mb_effort40': 'Mortensen–Bornn effort (40 s)', 'acc_load10': 'Acceleration load (last 10 s)', 'distance40': 'Distance covered (40 s)',
          'hi_distance40': 'High-intensity distance > 5.5 m/s', 'hard_accels40': 'Time in hard accelerations (> 2.5 m/s per s)', 'effort_off_ball': 'Effort without the ball'}
HORIZONS = (10, 20, 40)
PITCH_M2 = 105 * 68


def team_metrics(d, side, c, poss_side):
    sl = slice(c - W + 1, c + 1)
    sp = np.clip(d[f'{side}_speed'][sl].astype(float), 0, 12.0)        # tracking glitches above 12 m/s (43 km/h) are capped
    ac = np.abs(d[f'{side}_acceleration'][sl].astype(float))           # supplied frame-to-frame |a| (Codabench definition)
    sp_full = np.clip(d[f'{side}_speed'][max(0, c - W - FPS + 1):c + 1].astype(float), 0, 12.0)
    a1s = (sp_full[FPS:] - sp_full[:-FPS])[-W:]                          # 1-s change in speed: a noise-robust acceleration
    with np.errstate(invalid='ignore'), __import__('warnings').catch_warnings():
        __import__('warnings').simplefilter('ignore', RuntimeWarning)
        out = dict(
            mb_effort40=np.nanmean(d[f'{side}_effort40'][c].astype(float)),
            acc_load10=np.nanmean(np.nansum(ac[-250:], 0) / FPS),
            distance40=np.nanmean(np.nansum(sp, 0) / FPS),
            hi_distance40=np.nanmean(np.nansum(np.where(sp > 5.5, sp, 0), 0) / FPS),
            hard_accels40=np.nanmean(np.nansum(a1s > 2.5, 0) / FPS),
            effort_off_ball=np.nanmean(np.nansum(np.where(((poss_side[sl] != 0) & (poss_side[sl] != (1 if side == 'home' else 2)))[:, None], ac, 0), 0) / FPS))
    return out


def build(data_dir):
    rows = []
    for m in sorted(glob.glob(os.path.join(data_dir, 'J*'))):
        mid = os.path.basename(m); man = json.load(open(os.path.join(m, 'manifest.json')))
        for half in man['halves']:
            d = dict(np.load(os.path.join(m, half + '.npz'), allow_pickle=False))
            sgn = home_attack_sign(d['home']); ctrl = d['control'][:, 0]; poss = d['possession'].astype(int)
            for w in [w for w in man['windows']['task1'] if w['half'] == half]:
                c = w['cutoff_index']
                h = team_metrics(d, 'home', c, poss); a = team_metrics(d, 'away', c, poss)
                r = dict(match=mid, share=100 * ctrl[c], trend5=100 * (ctrl[c] - ctrl[c - 125]), home_ball=float(poss[c] == 1),
                         ball_x=float(d['ball'][c, 0] * sgn), **{f'd_{k}': h[k] - a[k] for k in METRICS},
                         **{f'h_{k}': h[k] for k in METRICS}, **{f'a_{k}': a[k] for k in METRICS})
                for hz in HORIZONS:
                    r[f'dy{hz}'] = 100 * (ctrl[c + hz * FPS] - ctrl[c])
                rows.append(r)
    return rows


def design(R, metric):
    ms = sorted(set(r['match'] for r in R))
    X = np.array([[r['share'], r['trend5'], r['home_ball'], r['ball_x']] + [float(r['match'] == m) for m in ms] for r in R])
    z = None
    if metric:
        v = np.array([r[f'd_{metric}'] for r in R]); z = (v - np.nanmean(v)) / np.nanstd(v)
        X = np.column_stack([np.nan_to_num(z), X])
    return X


def ols(X, y):
    return np.linalg.lstsq(X, y, rcond=None)[0]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--data', required=True); ap.add_argument('--out', required=True)
    a = ap.parse_args()
    R = build(a.data); M = np.array([r['match'] for r in R]); ms = sorted(set(M)); rng = np.random.default_rng(7)
    res = dict(windows=len(R), pitch_m2_per_point=PITCH_M2 / 100, metrics={})
    raw = {k: dict(home_mean=float(np.nanmean([r[f'h_{k}'] for r in R])), sd_of_difference=float(np.nanstd([r[f'd_{k}'] for r in R]))) for k in METRICS}
    for k in METRICS:
        X = design(R, k); out = dict(label=LABELS[k], **raw[k])
        for hz in HORIZONS:
            y = np.array([r[f'dy{hz}'] for r in R]); b = ols(X, y)[0]
            per = []
            for m in ms:
                idx = M == m; Xm_ = X[idx][:, :5]; Xm_ = np.column_stack([np.ones(idx.sum()), Xm_])
                per.append(ols(Xm_, y[idx])[1])
            per = np.array(per); se = per.std(ddof=1) / np.sqrt(len(per)); t975 = 2.571
            lo, hi = per.mean() - t975 * se, per.mean() + t975 * se
            # leave one match out: controls only vs controls + metric (match dummies dropped: unseen match)
            Xc = X[:, 1:5]; Xm = X[:, :5]; e0 = []; e1 = []
            for m in ms:
                tr, te = M != m, M == m
                A0 = np.column_stack([np.ones(tr.sum()), Xc[tr]]); A1 = np.column_stack([np.ones(tr.sum()), Xm[tr]])
                p0 = np.column_stack([np.ones(te.sum()), Xc[te]]) @ ols(A0, y[tr]); p1 = np.column_stack([np.ones(te.sum()), Xm[te]]) @ ols(A1, y[tr])
                e0.append(np.abs(p0 - y[te])); e1.append(np.abs(p1 - y[te]))
            mae0, mae1 = float(np.mean(np.concatenate(e0))), float(np.mean(np.concatenate(e1)))
            out[f'{hz}s'] = dict(points_per_sd=round(float(b), 3), per_match_mean=round(float(per.mean()), 3), ci95=[round(float(lo), 3), round(float(hi), 3)],
                                 matches_positive=int((per > 0).sum()), per_match=[round(float(v), 2) for v in per],
                                 m2_per_sd=round(float(b) * PITCH_M2 / 100, 1), lomo_mae_controls=round(mae0, 3),
                                 lomo_mae_with_metric=round(mae1, 3), lomo_mae_change=round(mae1 - mae0, 3))
        res['metrics'][k] = out
        print(f"{LABELS[k]:44s} " + '  '.join(f"{hz}s: {out[f'{hz}s']['points_per_sd']:+.2f} [{out[f'{hz}s']['ci95'][0]:+.2f},{out[f'{hz}s']['ci95'][1]:+.2f}] {out[f'{hz}s']['matches_positive']}/6+, "
                                                  f"MAE {out[f'{hz}s']['lomo_mae_change']:+.3f}" for hz in HORIZONS), flush=True)
    L = json.load(open(os.path.join(HERE, '..', 'results', 'lomo_results.json')))
    po = L['pooled']
    res['full_model_effort_ablation'] = dict(with_effort=po['ours']['control_mae'], without_effort=po['ours_without_effort']['control_mae'])
    # what share does the harder-working team actually have 40 s later? (raw, uncontrolled)
    d40 = np.array([r['dy40'] for r in R]); dm = np.array([r['d_mb_effort40'] for r in R])
    res['raw_harder_working_team_gain_40s_points'] = round(float(np.mean(np.where(dm > 0, d40, -d40))), 3)
    json.dump(res, open(a.out, 'w'), indent=1)
    print('saved', a.out)


if __name__ == '__main__':
    main()
