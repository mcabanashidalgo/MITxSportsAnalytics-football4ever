"""Forecast any moment of any match with the submission, exactly as Codabench would, and compare with what happened.

    python tools/predict.py --data WORK/data --match J03WMX --half firstHalf --clock 28:53 [--weights submission] [--card out.png]
    python tools/predict.py --data WORK/data --match J03WMX --half firstHalf --frame 43333
    (second half: --clock takes the match clock, 61:30, or the time into the half, 16:30)

The models receive only the Codabench history prefix (frames and events available up to the cutoff). The script
prints one JSON object with every forecast - possession (frame labels, number and timing of changes), pitch control
(home share at +10/20/30/40 s), shot / foul within 30 s with the points-rule decision, corner within 30 s and shot
within 15 s by the team on the ball - next to the truth from the data when the future is known, and can draw a
forecast card. Use models trained without the match (train.py --exclude, train_events) for an honest check.
"""
import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(REPO, 'pipeline'))
from extract_features import prefix  # noqa: E402


def load_models(wdir):
    sys.path.insert(0, wdir)
    from forecast_model import ForecastModel
    from control_model import ControlModel
    from event_model import EventModel
    return ForecastModel(wdir), ControlModel(wdir), EventModel(wdir)


def changes(lab):
    return [int(i + 1) for i in np.where(lab[1:] != lab[:-1])[0]]


def truth(d, c, cw):
    t = d['time']; T = t[c]; fut = slice(c + 1, c + 1001)
    out = {}
    if c + 1000 < len(t):
        out['possession'] = d['possession'][fut].astype(int)
        out['control_home'] = d['control'][fut, 0]
        out['in_play_next_40s'] = bool(d['active'][fut].all())
    ty, et = d['event_type'], d['event_time']
    if T + 30 <= t[-1]:
        out['shot_30'] = int(np.any((ty == 'ShotAtGoal') & (et > T) & (et <= T + 30)))
        out['foul_30'] = int(np.any((ty == 'Foul') & (et > T) & (et <= T + 30)))
    return out


def card(path, d, c, poss, ctrl, ev, tr, title):
    sys.path.insert(0, os.path.join(REPO, 'media'))
    import matplotlib.pyplot as plt
    from matplotlib.collections import PolyCollection
    from matplotlib.patches import Rectangle
    import kit as K
    fig = plt.figure(figsize=(16, 9), dpi=120, facecolor=K.NIGHT)
    fig.text(0.03, 0.94, 'FOOTBALL 4EVER · FORECAST CARD', color=K.LIME, fontsize=12, fontweight='bold')
    fig.text(0.03, 0.895, title, color=K.INK, fontsize=21, fontweight='bold')
    ax = fig.add_axes([0.02, 0.36, 0.45, 0.5]); K.pitch(ax)
    polys = K.cells(d['home'][c] - 0, d['away'][c])
    ax.add_collection(PolyCollection([p for p, _ in polys], facecolors=[K.HOME if s == 1 else K.AWAY for _, s in polys], edgecolors=K.NIGHT, linewidths=1, alpha=0.6, zorder=2))
    for P_, col in ((d['home'][c], K.HOME), (d['away'][c], K.AWAY)):
        ax.scatter(P_[:, 0], P_[:, 1], s=110, c=col, edgecolors='white', linewidths=1, zorder=6)
    ax.scatter(*d['ball'][c], s=50, c='white', edgecolors=K.NIGHT, zorder=7)
    # possession bars
    a = fig.add_axes([0.58, 0.66, 0.39, 0.2]); a.set_facecolor('none'); a.axis('off')
    rows = [('Forecast', poss)] + ([('What happened', tr['possession'])] if 'possession' in tr else [])
    for i, (name, lab) in enumerate(rows):
        y0 = 1.2 - i * 1.0
        seg = np.r_[0, np.where(lab[1:] != lab[:-1])[0] + 1, 1000]
        for s0, s1 in zip(seg[:-1], seg[1:]):
            a.add_patch(Rectangle((s0 / 25, y0), (s1 - s0) / 25, 0.7, fc=K.HOME if lab[s0] == 1 else K.AWAY))
        a.text(-0.8, y0 + 0.35, name, color=K.INK, fontsize=11, fontweight='bold', ha='right', va='center')
    a.set_xlim(0, 40); a.set_ylim(-0.1, 2.1)
    fig.text(0.58, 0.88, 'TASK 1 · WHO HAS THE BALL (next 40 s)', color=K.LIME, fontsize=11, fontweight='bold')
    # control
    b = fig.add_axes([0.58, 0.36, 0.39, 0.22]); b.set_facecolor('none')
    sec = np.arange(1, 1001) / 25
    b.plot(sec, 100 * ctrl, color=K.LIME, lw=2.5, label='forecast')
    if 'control_home' in tr:
        b.plot(sec, 100 * tr['control_home'], color='white', lw=1.8, label='what happened')
    b.axhline(100 * d['control'][c, 0], color=K.MUTE, lw=1, ls='--', label='now')
    b.tick_params(colors=K.MUTE, labelsize=9); [sp.set_visible(False) for sp in b.spines.values()]
    b.legend(frameon=False, labelcolor=K.INK, fontsize=9, loc='upper left'); b.set_xlim(0, 40)
    fig.text(0.58, 0.6, 'TASK 2 · HOME SHARE OF THE PITCH (%)', color=K.LIME, fontsize=11, fontweight='bold')
    # events
    fig.text(0.03, 0.29, 'TASK 3 AND TEAM TECH 2 EVENTS · calibrated probabilities on unseen matches', color=K.LIME, fontsize=11, fontweight='bold')
    items = [('Shot, either team, 30 s', ev['shot_any_30'], tr.get('shot_30')), ('Foul, either team, 30 s', ev['foul_any_30'], tr.get('foul_30')),
             ('Corner won by team on ball, 30 s', ev['corner_team_30'], None), ('Shot by team on ball, 15 s', ev['shot_team_15'], None)]
    for i, (lab, p, y) in enumerate(items):
        x0 = 0.03 + i * 0.24
        fig.text(x0, 0.22, lab, color=K.SOFT, fontsize=11)
        fig.text(x0, 0.13, f'{100 * p:.0f}%', color=K.INK, fontsize=30, fontweight='bold')
        if i < 2:
            fig.text(x0, 0.07, f'call: {"yes" if p > 0.5 else "no"}' + ('' if y is None else f'   ·   happened: {"yes" if y else "no"}'), color=K.LIME, fontsize=11, fontweight='bold')
    fig.text(0.03, 0.025, '“yes” pays only if p > 0.5 (+3 right, −1 wrong). Pitch cells: the grass each player reaches first. Red = home, blue = away.', color=K.MUTE, fontsize=9.5)
    fig.savefig(path, facecolor=K.NIGHT); plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--data', required=True); ap.add_argument('--match', required=True); ap.add_argument('--half', default='firstHalf')
    g = ap.add_mutually_exclusive_group(required=True); g.add_argument('--frame', type=int); g.add_argument('--clock', help='mm:ss of the half')
    ap.add_argument('--weights', default=os.path.join(REPO, 'submission')); ap.add_argument('--card')
    a = ap.parse_args()
    with np.load(os.path.join(a.data, a.match, a.half + '.npz'), allow_pickle=False) as z:
        d = {k: z[k] for k in z.files}
    if a.frame is None:
        mm, ss = a.clock.split(':'); secs = int(mm) * 60 + int(ss)
        if a.half == 'secondHalf' and secs >= 45 * 60 and secs - 45 * 60 <= d['time'][-1]:
            secs -= 45 * 60                                   # match clock (e.g. 61:30) -> time since the start of the half
        c = int(np.searchsorted(d['time'], secs))
    else:
        c = a.frame
    if not 0 <= c < len(d['time']):
        sys.exit(f"moment outside the half: it lasts {int(d['time'][-1] // 60)}:{int(d['time'][-1] % 60):02d} (second half: 45:00 + that)")
    fm, cm, em = load_models(a.weights)
    tr_in = prefix(d, c)
    poss = np.asarray(fm.predict(tr_in)); ctrl = np.asarray(cm.predict(tr_in))[:, 0]; ev = em.forecast(tr_in); dec = em.predict(tr_in)
    tr = truth(d, c, None)
    out = dict(match=a.match, half=a.half, frame=c, clock=f"{int(d['time'][c] // 60) + (45 if a.half == 'secondHalf' else 0):02d}:{int(d['time'][c] % 60):02d}",
               team_on_ball_now=int(d['possession'][c]), home_share_now=round(float(d['control'][c, 0]), 3),
               task1=dict(changes_forecast=len(changes(poss)), change_times_s=[round(f / 25, 1) for f in changes(poss)]),
               task2=dict(home_share_forecast={f'+{s}s': round(float(ctrl[s * 25 - 1]), 3) for s in (10, 20, 30, 40)}),
               task3=dict(p_shot_30=round(ev['shot_any_30'], 3), p_foul_30=round(ev['foul_any_30'], 3), decision=dec.tolist()),
               team_tech_2=dict(p_corner_team_30=round(ev['corner_team_30'], 3), p_shot_team_15=round(ev['shot_team_15'], 3)))
    if 'possession' in tr:
        y = tr['possession']
        out['task1'].update(changes_actual=len(changes(y)), change_times_actual_s=[round(f / 25, 1) for f in changes(y)],
                            frames_right=round(float(np.mean(poss == y)), 3), frames_right_same_team_keeps_it=round(float(np.mean(y == d['possession'][c])), 3))
        out['task2'].update(home_share_actual={f'+{s}s': round(float(tr['control_home'][s * 25 - 1]), 3) for s in (10, 20, 30, 40)},
                            mae_points=round(float(100 * np.mean(np.abs(ctrl - tr['control_home']))), 2),
                            mae_points_nothing_changes=round(float(100 * np.mean(np.abs(d['control'][c, 0] - tr['control_home']))), 2),
                            in_play_next_40s=tr['in_play_next_40s'])
    if 'shot_30' in tr:
        out['task3'].update(actual=[tr['shot_30'], tr['foul_30']],
                            points=int(sum(3 if dd == yy else -1 for dd, yy in zip(dec, (tr['shot_30'], tr['foul_30'])))))
    print(json.dumps(out, indent=1))
    if a.card:
        card(a.card, d, c, poss, ctrl, ev, tr, f"{a.match} · {a.half} · {out['clock']}")
        print('card ->', a.card, file=sys.stderr)


if __name__ == '__main__':
    main()
