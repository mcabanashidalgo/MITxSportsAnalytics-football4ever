"""Feature and target tables for one match, built with the submission's own feature code.

Rows (cutoff frames):
  * Tasks 1-2: every 5th frame whose next 1,000 frames are all in play and whose last >= 250 frames were in play
    (the official evaluation grid, flag `grid`, is the subset with >= 1,000 in-play frames at 25-frame steps);
  * Task 3: every 25th frame with >= 1,000 in-play frames before it (the official Task 3 condition; flag `grid3`).
For each row the history is cut exactly as Codabench does (frames up to the cutoff, events with event_time and
event_available_time <= cutoff), so the training features are the ones the models will see at prediction time.

Usage: python extract_features.py DATA_DIR MATCH OUT.npz [--swap]
  --swap: the same match with home and away exchanged (swap_teams.py), Task 1-2 rows only: the extra
          training examples of the control model."""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'submission'))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import f4e_lib as L  # noqa: E402
from swap_teams import swap_half  # noqa: E402

FRAME_KEYS = ('home', 'away', 'ball', 'possession', 'active', 'time', 'frame', 'control', 'home_speed', 'away_speed',
              'home_acceleration', 'away_acceleration', 'home_effort40', 'away_effort40', 'home_effort_coverage40', 'away_effort_coverage40')


def prefix(d, i):
    """Same content as Codabench's ingestion_program/history.prefix, as views instead of copies (faster)."""
    r = {k: d[k][:i + 1] for k in FRAME_KEYS}
    for k in ('home_ids', 'away_ids', 'pitch_bounds'):
        r[k] = d[k]
    r['framerate'] = 25; r['cutoff_time'] = float(d['time'][i])
    keep = (d['event_time'] <= r['cutoff_time']) & (d['event_available_time'] <= r['cutoff_time'])
    for k in ('event_time', 'event_available_time', 'event_type', 'event_attributes', 'event_id'):
        r[k] = d[k][keep]
    return r


def run(data_dir, match, out, swap=False):
    man = json.load(open(f'{data_dir}/{match}/manifest.json'))
    rows = []
    for half in ('firstHalf', 'secondHalf'):
        d = dict(np.load(f'{data_dir}/{match}/{half}.npz'))
        if swap:
            d = swap_half(d)
        act = d['active']; T = len(act); cs = np.r_[0, np.cumsum(~act)]
        # length of the in-play run ending at each frame
        run_len = np.zeros(T, int); c = 0
        for i in range(T):
            c = c + 1 if act[i] else 0; run_len[i] = c
        grid = {w['cutoff_index'] for w in man['windows']['task1'] if w['half'] == half}
        grid3 = {w['cutoff_index'] for w in man['windows']['task3'] if w['half'] == half}
        et, ty = d['event_time'], d['event_type']; sh, fo = et[ty == 'ShotAtGoal'], et[ty == 'Foul']
        cand = set()
        for i in range(0, T - 1000, 5):
            if run_len[i] >= 250 and cs[i + 1001] - cs[i + 1] == 0:
                cand.add(i)
        cand |= grid
        c3 = set() if swap else {i for i in range(0, T, 25) if run_len[i] >= 1000} | grid3
        for i in sorted(cand | c3):
            names, x = L.features(L.read_tracking(prefix(d, i)))
            t = d['time'][i]
            r = dict(half=half, k=i, run=min(run_len[i], 5000), t12=i in cand, grid=i in grid, t3=i in c3, grid3=i in grid3, x=x.astype(np.float32),
                     shot=int(np.any((sh > t) & (sh <= t + 30))), foul=int(np.any((fo > t) & (fo <= t + 30))))
            if i in cand:
                r['poss'] = d['possession'][i + 1:i + 1001].astype(np.int8); r['ctrl'] = d['control'][i + 1:i + 1001, 0].astype(np.float32)
            else:
                r['poss'] = np.zeros(1000, np.int8); r['ctrl'] = np.full(1000, np.nan, np.float32)
            rows.append(r)
    np.savez_compressed(out, names=np.array(names), X=np.stack([r['x'] for r in rows]), poss=np.stack([r['poss'] for r in rows]),
                        ctrl=np.stack([r['ctrl'] for r in rows]),
                        **{k: np.array([r[k] for r in rows]) for k in ('half', 'k', 'run', 't12', 'grid', 't3', 'grid3', 'shot', 'foul')})
    print(match, len(rows), 'rows', sum(r['grid'] for r in rows), 'grid', sum(r['t12'] for r in rows), 't12', sum(r['t3'] for r in rows), 't3', flush=True)


if __name__ == '__main__':
    run(sys.argv[1], sys.argv[2], sys.argv[3], swap='--swap' in sys.argv[4:])
