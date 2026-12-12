"""Football 4Ever - run the three Codabench models on the public match and print the eight leaderboard scores.

    python demo.py                      # uses ./public_data (included) and ./submission
    python demo.py --data PATH          # any folder in the public-data format (manifest.json, firstHalf.npz, ...)
    python demo.py --plot               # also saves forecast_example.png (needs matplotlib)
    python demo.py --quick              # every 10th window only (about 10 seconds)

Needs only Python 3.9+ and NumPy (matplotlib for --plot). Works the same on Windows, macOS and Linux.
Note: the final models were trained on all six released matches, including this one, so these scores are
in-sample; the honest held-out numbers are in README.md (section 4).
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
FRAME_KEYS = ('home', 'away', 'ball', 'possession', 'active', 'time', 'frame', 'control', 'home_speed', 'away_speed',
              'home_acceleration', 'away_acceleration', 'home_effort40', 'away_effort40', 'home_effort_coverage40', 'away_effort_coverage40')


def prefix(d, i):
    """What Codabench hands a model at cutoff index i: frames 0..i and events available by then."""
    r = {k: d[k][:i + 1] for k in FRAME_KEYS}
    for k in ('home_ids', 'away_ids', 'pitch_bounds'):
        r[k] = d[k]
    r['framerate'] = 25
    r['cutoff_time'] = float(d['time'][i])
    keep = (d['event_time'] <= r['cutoff_time']) & (d['event_available_time'] <= r['cutoff_time'])
    for k in ('event_time', 'event_available_time', 'event_type', 'event_attributes', 'event_id'):
        r[k] = d[k][keep]
    return r


def load_models(sub):
    sys.path.insert(0, str(sub))
    from forecast_model import ForecastModel
    from control_model import ControlModel
    from event_model import EventModel
    return {'task1': ForecastModel(str(sub)), 'task2': ControlModel(str(sub)), 'task3': EventModel(str(sub))}


def macro_f1(y, p):
    f = []
    for c in (1, 2):
        tp = np.sum((p == c) & (y == c)); fp = np.sum((p == c) & (y != c)); fn = np.sum((p != c) & (y == c))
        f.append(2 * tp / (2 * tp + fp + fn) if tp + fp + fn else 1.0)
    return float(np.mean(f))


def switches(a):
    return (a[:, 1:] != a[:, :-1]).sum(1)


def points(y, p):
    return int(np.sum(np.where(p == 2, 0, np.where(p == y, 3, -1))))


def main():
    ap = argparse.ArgumentParser(description='Run the Football 4Ever models on a match and score them.')
    ap.add_argument('--data', default=str(HERE / 'public_data'))
    ap.add_argument('--submission', default=str(HERE / 'submission'))
    ap.add_argument('--plot', action='store_true'); ap.add_argument('--quick', action='store_true')
    a = ap.parse_args()
    data = Path(a.data)
    if not (data / 'manifest.json').exists():
        sys.exit(f'Could not find {data / "manifest.json"}. Point --data at the public_data folder (it holds manifest.json and firstHalf.npz).')
    man = json.load(open(data / 'manifest.json'))
    models = load_models(Path(a.submission))
    print(f"Match {man.get('match_id', '?')}: running the three models ...")
    P = {t: [] for t in models}; Y = {t: [] for t in models}; t0 = time.time(); example = None
    for half in man['halves']:
        with np.load(data / f'{half}.npz', allow_pickle=False) as z:
            d = {k: z[k] for k in z.files}
        for task, model in models.items():
            ws = [w for w in man['windows'][task] if w['half'] == half]
            ref = np.load(data / 'reference' / f'{task}_{half}.npz')['target']
            step = 10 if a.quick else 1
            for j in range(0, len(ws), step):
                pred = np.asarray(model.predict(prefix(d, ws[j]['cutoff_index'])))
                P[task].append(pred); Y[task].append(ref[j])
                if example is None and task == 'task1' and half == 'firstHalf' and j >= 200:
                    example = (d, ws[j]['cutoff_index'])
        print(f'  {half} done ({time.time() - t0:.0f} s)')
    p1, y1 = np.array(P['task1']), np.array(Y['task1']); p2, y2 = np.array(P['task2']), np.array(Y['task2'])
    p3, y3 = np.array(P['task3']), np.array(Y['task3'])
    s = {'macro_f1': macro_f1(y1, p1), 'switch_count_mae': float(np.mean(np.abs(switches(p1) - switches(y1))))}
    for b, name in enumerate(('0_10', '10_20', '20_30', '30_40')):
        sl = slice(250 * b, 250 * (b + 1)); s[f'control_mae_{name}'] = float(100 * np.mean(np.abs(p2[:, sl] - y2[:, sl])))
    s['shot_points'] = points(y3[:, 0], p3[:, 0]); s['foul_points'] = points(y3[:, 1], p3[:, 1])
    print(f"\nLeaderboard measures on {len(p1)} + {len(p2)} + {len(p3)} windows (in-sample, see note in demo.py):")
    for k, v in s.items():
        print(f'  {k:18s} {v:8.3f}' if isinstance(v, float) else f'  {k:18s} {v:8d}')
    if a.plot and example is not None:
        import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
        d, c = example; tr = prefix(d, c)
        pp = models['task1'].predict(tr); pc = models['task2'].predict(tr)[:, 0]; pe = models['task3'].forecast(tr)
        sec = np.arange(1, 1001) / 25
        fig, ax = plt.subplots(2, 1, figsize=(10, 6), gridspec_kw={'height_ratios': [1, 2]})
        for row, (lab, name) in enumerate(((d['possession'][c + 1:c + 1001], 'what happened'), (pp, 'forecast'))):
            ax[0].scatter(sec, np.full(1000, row), c=np.where(lab == 1, '#E0525C', '#5AA0F2'), s=4, marker='s')
            ax[0].text(-0.5, row, name, ha='right', va='center')
        ax[0].set_yticks([]); ax[0].set_xlim(0, 40); ax[0].set_title('Who has the ball (red = home, blue = away)')
        ax[1].plot(sec, 100 * d['control'][c + 1:c + 1001, 0], color='black', label='what happened')
        ax[1].plot(sec, 100 * pc, color='#13955A', lw=2.5, label='forecast'); ax[1].axhline(100 * d['control'][c, 0], ls='--', color='grey', label='now')
        ax[1].set_xlabel('seconds after the cutoff'); ax[1].set_ylabel('home share of the pitch (%)'); ax[1].legend()
        fig.suptitle(f"P(shot in 30 s) {pe['shot_any_30']:.0%}   P(foul) {pe['foul_any_30']:.0%}   P(corner) {pe['corner_team_30']:.0%}")
        fig.tight_layout(); fig.savefig(HERE / 'forecast_example.png', dpi=120)
        print('\nSaved forecast_example.png')


if __name__ == '__main__':
    main()
