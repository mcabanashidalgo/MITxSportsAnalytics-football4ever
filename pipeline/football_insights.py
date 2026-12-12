"""Football facts from the six matches: what open play looks like, in numbers.

Everything is measured on ball-in-play time, from the Codabench-format data written by build_dataset.py.
  * possession spells and changes: a change counts when the new team keeps the ball for at least 1 s
    (filters one-frame flickers of the DFL possession flag);
  * how long the team on the ball keeps it: P(same team has the ball h seconds later), on the official windows;
  * turnover risk (Team Tech 2 definition): P(the ball changes team within 5 s), by pitch third (seen from the team on the ball) and by
    the number of opponents within 5 m of the ball;
  * possession and space: the Voronoi share of the team on the ball;
  * transitions: the share of the pitch of the team that wins the ball, from 5 s before to 15 s after the change;
  * how much space moves: |change| in the home share 10, 20 and 40 s ahead (official windows).
Usage: python football_insights.py --data DATA_DIR --out ../results/football_insights.json
"""
import argparse
import json
from pathlib import Path

import numpy as np

FPS = 25
HALVES = ('firstHalf', 'secondHalf')


def home_attack_sign(home):
    """+1 if the home team attacks towards +x in this half (its goalkeeper sits at the most extreme median x)."""
    with np.errstate(all='ignore'):
        med = np.nanmedian(home[..., 0], axis=0)
    pres = np.isfinite(home[..., 0]).mean(0)
    med = np.where(pres > 0.3, med, 0)
    k = int(np.argmax(np.abs(med)))
    return -np.sign(med[k])


def runs(mask):
    m = np.diff(np.r_[0, mask.astype(int), 0])
    return list(zip(np.where(m == 1)[0], np.where(m == -1)[0]))


def clean_spells(poss, a, b, min_len=FPS):
    """Possession spells inside the in-play stretch [a, b): (team, start, end), merging flickers shorter than min_len."""
    seg = []
    p = poss[a:b]
    cut = np.r_[0, np.where(np.diff(p) != 0)[0] + 1, len(p)]
    for s, e in zip(cut[:-1], cut[1:]):
        seg.append([int(p[s]), a + s, a + e])
    out = []
    for t, s, e in seg:                      # short spells are absorbed by the spell before them
        if out and (e - s < min_len or t == out[-1][0]):
            out[-1][2] = e
        else:
            out.append([t, s, e])
    merged = []
    for t, s, e in out:
        if merged and merged[-1][0] == t:
            merged[-1][2] = e
        else:
            merged.append([t, s, e])
    return merged


def main(data_dir, out):
    D = Path(data_dir)
    matches = sorted(p.name for p in D.iterdir() if (p / 'manifest.json').exists())
    live_s = 0.0; spells = []; changes = 0
    risk = {'zone': {k: [0, 0] for k in ('own third', 'middle third', 'final third')}, 'press': {k: [0, 0] for k in ('0', '1', '2+')}, 'all': [0, 0]}
    share_on_ball = []; trans = []; same_curve = []; sw_counts = []; dctrl = {10: [], 20: [], 40: []}
    for m in matches:
        man = json.loads((D / m / 'manifest.json').read_text())
        for half in HALVES:
            d = np.load(D / m / f'{half}.npz')
            act, poss, ball, ctrl = d['active'], d['possession'].astype(int), d['ball'], d['control'][:, 0]
            H, A = d['home'], d['away']
            sgn = home_attack_sign(H)
            team_at = np.zeros(len(act), int)              # cleaned team on the ball per frame (0 = dead ball)
            for a, b in runs(act):
                live_s += (b - a) / FPS
                sp = clean_spells(poss, a, b)
                for t, s, e in sp:
                    team_at[s:e] = t; spells.append((e - s) / FPS)
                changes += len(sp) - 1
                # transitions: previous and new spell >= 3 s, 5 s before and 15 s after all in play
                for (t0, s0, e0), (t1, s1, e1) in zip(sp[:-1], sp[1:]):
                    if e0 - s0 >= 3 * FPS and e1 - s1 >= 3 * FPS and s1 - 5 * FPS >= a and s1 + 15 * FPS <= b:
                        c = ctrl[s1 - 5 * FPS:s1 + 15 * FPS + 1:FPS]
                        trans.append(c if t1 == 1 else 1 - c)
            # second-by-second samples
            # Team Tech 2 definition: every live second, cleaned team on the ball, "lost" = any live frame of the
            # other team within the next 5 s (the ball may go dead in between). Reproduces TT2: 31% / 20% / 51% / 18% / 53%.
            for k in range(0, len(act) - 5 * FPS, FPS):
                if not act[k] or team_at[k] == 0:
                    continue
                t = team_at[k]
                nxt = team_at[k + 1:k + 5 * FPS + 1]
                lost = bool(((nxt != t) & (nxt > 0)).any())
                x_att = ball[k, 0] * sgn * (1 if t == 1 else -1)          # + = towards the goal the team on the ball attacks
                zone = 'own third' if x_att < -17.5 else ('final third' if x_att > 17.5 else 'middle third')
                opp = A[k] if t == 1 else H[k]
                n5 = int(np.sum(np.hypot(*(opp - ball[k]).T) < 5)) if np.isfinite(ball[k]).all() else 0
                pk = '0' if n5 == 0 else ('1' if n5 == 1 else '2+')
                for grp, key in (('zone', zone), ('press', pk)):
                    risk[grp][key][0] += lost; risk[grp][key][1] += 1
                risk['all'][0] += lost; risk['all'][1] += 1
                if np.isfinite(ctrl[k]):
                    share_on_ball.append(ctrl[k] if t == 1 else 1 - ctrl[k])
            # official windows: how long the team on the ball keeps it, change counts, how much space moves
            for w in man['windows']['task1']:
                if w['half'] != half:
                    continue
                i = w['cutoff_index']; fut = poss[i + 1:i + 1001]
                same_curve.append(fut[FPS - 1::FPS] == poss[i])
                sw_counts.append(int(np.sum(np.diff(fut) != 0)))
                for h in dctrl:
                    dctrl[h].append(abs(ctrl[i + h * FPS] - ctrl[i]) * 100)
    sp = np.array(spells); tr = np.array(trans) * 100; sc = np.array(sw_counts); same = np.array(same_curve).mean(0)
    rate = lambda v: round(100 * v[0] / max(v[1], 1), 1)
    res = {
        'matches': matches, 'live_minutes': round(live_s / 60, 1),
        'possession_changes_per_live_minute': round(changes / (live_s / 60), 2),
        'spell_seconds': {'median': round(float(np.median(sp)), 1), 'mean': round(float(sp.mean()), 1), 'share_over_10s': round(float((sp > 10).mean() * 100), 1),
                          'share_over_20s': round(float((sp > 20).mean() * 100), 1)},
        'same_team_after_seconds': {str(h): round(float(same[h - 1]) * 100, 1) for h in (1, 2, 5, 10, 15, 20, 30, 40)},
        'same_team_curve_pct': [round(float(v) * 100, 2) for v in same],
        'official_window_switch_counts': {'mean': round(float(sc.mean()), 2), 'median': float(np.median(sc)), 'share_zero': round(float((sc == 0).mean() * 100), 1),
                                          'share_4_plus': round(float((sc >= 4).mean() * 100), 1), 'histogram_0_to_8plus': [int((sc == k).sum()) for k in range(8)] + [int((sc >= 8).sum())]},
        'turnover_within_5s_pct': {'all': rate(risk['all']), 'by_zone': {k: rate(v) for k, v in risk['zone'].items()},
                                   'by_opponents_within_5m': {k: rate(v) for k, v in risk['press'].items()},
                                   'n_seconds': risk['all'][1]},
        'pitch_share_of_team_on_ball_pct': round(float(np.mean(share_on_ball) * 100), 1),
        'transition': {'n': int(len(tr)), 'seconds': list(range(-5, 16)), 'share_of_winning_team_pct': [round(float(v), 2) for v in tr.mean(0)],
                       'gain_after_5s': round(float(tr[:, 10].mean() - tr[:, 5].mean()), 1), 'gain_after_10s': round(float(tr[:, 15].mean() - tr[:, 5].mean()), 1),
                       'gain_after_15s': round(float(tr[:, 20].mean() - tr[:, 5].mean()), 1)},
        'home_share_abs_change_pts': {str(h): {'median': round(float(np.median(v)), 1), 'p90': round(float(np.percentile(v, 90)), 1)} for h, v in dctrl.items()},
    }
    Path(out).write_text(json.dumps(res, indent=2))
    print(json.dumps({k: v for k, v in res.items() if k not in ('same_team_curve_pct',)}, indent=1))


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('--data', required=True); p.add_argument('--out', required=True)
    a = p.parse_args(); main(a.data, a.out)
