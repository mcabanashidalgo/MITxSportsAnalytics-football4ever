"""Event-forecast dataset: one row per live second (plus every official Task 3 window), features from the submission's
own f4e_lib.event_features, labels from the official event definitions.

Labels for horizon h in {15, 30, 40} s (event_time in (t, t + h], inside the same half):
  shot_any / foul_any         either team - the Codabench Task 3 targets (at 30 s)
  shot_team / corner_team     by the team on the ball - the Team Tech 2 targets
  foul_def                    committed by the team without the ball - the Team Tech 2 foul target
  corner_any                  either team
Corners are dated when they are won (the ball goes out: start of the dead-ball spell that ends with the CornerKick
event), not when they are taken, which the DFL log records a median 30 s later.

Usage: python pipeline/build_event_data.py --data WORK/data --out WORK/event_data.npz
"""
import argparse
import glob
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'submission'))
import f4e_lib as L  # noqa: E402

HORIZONS = (15, 30, 40)
TARGETS = ('shot_any', 'foul_any', 'shot_team', 'foul_def', 'corner_team', 'corner_any')


def full_half(d):
    """read_tracking on a whole half, with each kept event's available time attached (for _upto filtering)."""
    R = L.read_tracking(d)
    et, ea = d['event_time'].astype(float), d['event_available_time'].astype(float)
    keep = np.isfinite(ea) & (ea <= R['cutoff'] + 1e-6) & np.isfinite(et)
    assert keep.sum() == len(R['ev_t']) and np.allclose(et[keep], R['ev_t']), 'event alignment'
    R['ev_av'] = ea[keep]
    return R


def side_of_events(d):
    hid, aid = set(d['home_ids'].tolist()), set(d['away_ids'].tolist())
    A = [json.loads(x) if x else {} for x in d['event_attributes']]
    club = {}
    for q in A:
        if 'Player' in q and 'Team' in q:
            club.setdefault(q['Team'], 1 if q['Player'] in hid else (2 if q['Player'] in aid else 0))
    team = np.array([club.get(q.get('Team', ''), 0) for q in A])
    fouler = np.array([club.get(q.get('TeamFouler', ''), 0) for q in A])
    return team, fouler


def build(data_dir):
    X, Y, M, O, TIME = [], [], [], [], []
    for m in sorted(glob.glob(os.path.join(data_dir, 'J*'))):
        mid = os.path.basename(m); man = json.load(open(os.path.join(m, 'manifest.json')))
        for half in man['halves']:
            with np.load(os.path.join(m, half + '.npz'), allow_pickle=False) as z:
                d = {k: z[k] for k in z.files}
            R = full_half(d); act = d['active'].astype(bool); t = d['time']
            team, fouler = side_of_events(d); ty = d['event_type']; et = d['event_time']
            off = {w['cutoff_index'] for w in man['windows']['task3'] if w['half'] == half}
            cw = et.copy()                                      # corner won = start of the dead spell before the kick
            for i in np.where(ty == 'CornerKick')[0]:
                j = min(np.searchsorted(t, et[i]), len(act) - 1)
                while j > 0 and act[j]:
                    j -= 1
                while j > 0 and not act[j - 1]:
                    j -= 1
                cw[i] = t[j]
            ks = sorted({k for k in range(25, len(act), 25) if act[k]} | off)
            n0 = len(X)
            for k in ks:
                T = t[k]
                if T + max(HORIZONS) > t[-1] and k not in off:
                    continue
                x, p = L.event_features(R, k)
                row = []
                for h in HORIZONS:
                    win = (et > T) & (et <= T + h); cwin = (cw > T) & (cw <= T + h)
                    row += [int(np.any(win & (ty == 'ShotAtGoal'))), int(np.any(win & (ty == 'Foul'))),
                            int(np.any(win & (ty == 'ShotAtGoal') & (team == p))), int(np.any(win & (ty == 'Foul') & (fouler == 3 - p))),
                            int(np.any(cwin & (ty == 'CornerKick') & (team == p))), int(np.any(cwin & (ty == 'CornerKick')))]
                X.append(x); Y.append(row); M.append(mid); O.append(k in off); TIME.append((half, k))
            print(mid, half, len(X) - n0, 'rows', flush=True)
    cols = [f'{tg}_{h}' for h in HORIZONS for tg in TARGETS]
    return dict(X=np.array(X), Y=np.array(Y, dtype=np.int8), match=np.array(M), official=np.array(O),
                half=np.array([a for a, _ in TIME]), frame=np.array([b for _, b in TIME]), features=np.array(L.EVENT_FEATURES), targets=np.array(cols))


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--data', required=True); ap.add_argument('--out', required=True)
    a = ap.parse_args()
    D = build(a.data); np.savez_compressed(a.out, **D)
    print('saved', a.out, D['X'].shape, 'rates', dict(zip(D['targets'], D['Y'].mean(0).round(3))))
