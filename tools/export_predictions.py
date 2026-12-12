"""Every held-out prediction as CSV (each made by a model that never saw that match).

  results/heldout_predictions_task12.csv   1,839 official Task 1/2 windows: possession changes forecast vs actual and their
                                           timing, share of frames right (ours / "same team keeps it"), control at
                                           +10/20/30/40 s forecast vs actual, control MAE per 10-s band (ours / "nothing changes")
  results/heldout_predictions_task3.csv    284 official Task 3 windows: calibrated P(shot), P(foul), the call, what happened,
                                           points; plus P(corner won by the team on the ball, 30 s) and P(shot by it, 15 s)

Usage: python tools/export_predictions.py --features WORK/features --submission submission
"""
import argparse
import csv
import os

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MATCHES = ['J03WMX', 'J03WOH', 'J03WOY', 'J03WPY', 'J03WQQ', 'J03WR9']


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--features', required=True)
    ap.add_argument('--submission', default=os.path.join(REPO, 'submission')); a = ap.parse_args()
    res = os.path.join(REPO, 'results')
    P = np.load(os.path.join(res, 'lomo_predictions.npz'))
    ids = []
    for m in MATCHES:
        T = np.load(os.path.join(a.features, m + '.npz'), allow_pickle=True); g = T['grid']
        ids += [(m, str(h), int(k)) for h, k in zip(T['half'][g], T['k'][g])]
    assert len(ids) == len(P['y_poss'])
    ch = lambda lab: np.where(lab[1:] != lab[:-1])[0] + 1
    with open(os.path.join(res, 'heldout_predictions_task12.csv'), 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['match', 'half', 'cutoff_frame', 'changes_forecast', 'changes_actual', 'change_times_forecast_s', 'change_times_actual_s',
                    'frames_right', 'frames_right_same_team', 'home_share_now'] +
                   [f'home_share_{s}s_{k}' for s in (10, 20, 30, 40) for k in ('forecast', 'actual')] +
                   [f'control_mae_{b}_{k}' for b in ('0_10', '10_20', '20_30', '30_40') for k in ('ours', 'nothing_changes')])
        for i, (m, h, k) in enumerate(ids):
            y, p, l = P['y_poss'][i], P['p_poss'][i], P['last_poss'][i]
            yc, pc, lc = P['y_ctrl'][i], P['p_ctrl'][i], P['last_ctrl'][i]
            row = [m, h, k, len(ch(p)), len(ch(y)), ' '.join(f'{x / 25:.1f}' for x in ch(p)), ' '.join(f'{x / 25:.1f}' for x in ch(y)),
                   round(float((p == y).mean()), 3), round(float((l == y).mean()), 3), round(float(lc[0]), 3)]
            row += [round(float(v), 3) for s in (10, 20, 30, 40) for v in (pc[s * 25 - 1], yc[s * 25 - 1])]
            for b in range(4):
                sl = slice(250 * b, 250 * (b + 1))
                row += [round(float(100 * np.abs(pc[sl] - yc[sl]).mean()), 2), round(float(100 * np.abs(lc[sl] - yc[sl]).mean()), 2)]
            w.writerow(row)
    E = np.load(os.path.join(res, 'event_predictions.npz'), allow_pickle=False)
    W = np.load(os.path.join(a.submission, 'event_weights.npz'), allow_pickle=False)
    cal = lambda t, p: np.interp(p, W[f'{t}_cal_x'], W[f'{t}_cal_y'])
    o = E['official']
    pts = lambda c, y: np.where(c == y, 3, -1)
    with open(os.path.join(res, 'heldout_predictions_task3.csv'), 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['match', 'half', 'cutoff_frame', 'p_shot_30', 'p_foul_30', 'call_shot', 'call_foul', 'shot_happened', 'foul_happened',
                    'points_shot', 'points_foul', 'p_corner_team_30', 'p_shot_team_15'])
        ps, pf = cal('shot_any_30', E['p_shot_any_30']), cal('foul_any_30', E['p_foul_any_30'])
        pcn, pst = cal('corner_team_30', E['p_corner_team_30']), cal('shot_team_15', E['p_shot_team_15'])
        tot = [0, 0]
        for i in np.where(o)[0]:
            cs, cf = int(ps[i] > 0.5), int(pf[i] > 0.5); ys, yf = int(E['y_shot_any_30'][i]), int(E['y_foul_any_30'][i])
            a1, a2 = int(pts(cs, ys)), int(pts(cf, yf)); tot[0] += a1; tot[1] += a2
            w.writerow([E['match'][i], E['half'][i], int(E['frame'][i]), round(float(ps[i]), 3), round(float(pf[i]), 3), cs, cf, ys, yf, a1, a2,
                        round(float(pcn[i]), 3), round(float(pst[i]), 3)])
    print('task12 rows', len(ids), '| task3 rows', int(o.sum()), 'points', tot, 'of', 3 * int(o.sum()), 'each')


if __name__ == '__main__':
    main()
