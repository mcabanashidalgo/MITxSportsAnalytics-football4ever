"""Turn raw DFL files into the exact Codabench data format (one folder per match).

For every match it writes, in the layout of the public data folder:
    <out>/<MATCH>/firstHalf.npz, secondHalf.npz     tracking + events, same keys, dtypes and definitions as Codabench
    <out>/<MATCH>/manifest.json                     evaluation windows chosen with the Codabench rule
    <out>/<MATCH>/reference/task{1,2,3}_<half>.npz  targets for those windows

Definitions (all checked against the official public match J03WMX, see verify_dataset.py):
  * home / away (F, P, 2): every player with a FrameSet in the half, in file order; NaN when not on the pitch
  * possession: DFL BallPossession (1 home, 2 away); active: BallStatus == 1
  * control (F, 2): exact Voronoi areas (polygons clipped to 105 x 68 m), goalkeepers included, NaN players ignored
  * speed: displacement / time step, NaN unless the ball is in play in this and the previous frame;
    acceleration: change of speed / time step; effort40: sum of |acceleration| x dt over the last 1,000 frames;
    effort_coverage40: share of those 1,000 frames with a valid acceleration
  * events: one row per DFL Event (Delete rows dropped), type = first child tag, attributes = that tag's XML attributes,
    event_time = CalculatedTimestamp for shots (when present) else EventTime, event_available_time = max(EventTime, event_time),
    both in seconds from the half's first frame; only events inside the half are kept
  * windows: Tasks 1-2 = every 25th frame of each stretch where the 1,000 frames up to the cutoff and the 1,000 after it
    are all in play; Task 3 = greedy, every cutoff with 1,000 in-play frames before it, then a 750-frame jump

Usage:
    python build_dataset.py --raw-xml-dir DIR_WITH_DFL_XML --parsed-dir CACHE --out DATA_DIR [--matches J03WMX ...]
(positions XML files are parsed once into CACHE with parse_positions.py; that step is run automatically when missing.)
"""
import argparse
import datetime as dt
import glob
import json
import os
import re
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from voronoi_exact import control_series  # noqa: E402

FPS = 25
HALVES = ['firstHalf', 'secondHalf']


def ts(s):
    return dt.datetime.fromisoformat(s).timestamp()


def find(raw_dir, kind, match):
    hits = sorted(glob.glob(os.path.join(raw_dir, f'*{kind}*{match}*.xml')))
    if not hits:
        raise FileNotFoundError(f'no {kind} file for {match} in {raw_dir}')
    return hits[0]


def kinematics(P, time, active):
    """Speed, acceleration, effort40 and coverage40 (F, players) exactly as in the Codabench data."""
    dtm = np.diff(time)
    sp = np.hypot(*np.moveaxis(np.diff(P, axis=0), -1, 0)) / dtm[:, None]
    sp = np.r_[np.full((1, P.shape[1]), np.nan), sp]
    sp[~np.r_[False, active[1:] & active[:-1]]] = np.nan
    ac = np.r_[np.full((1, P.shape[1]), np.nan), np.diff(sp, axis=0) / dtm[:, None]]
    a = np.abs(ac) * np.r_[np.nan, dtm][:, None]
    cs = np.r_[np.zeros((1, a.shape[1])), np.cumsum(np.nan_to_num(a), 0)]
    cn = np.r_[np.zeros((1, a.shape[1])), np.cumsum(np.isfinite(a), 0)]
    i = np.arange(len(time)); lo = np.maximum(0, i - 999)
    eff = cs[i + 1] - cs[lo]; cov = (cn[i + 1] - cn[lo]) / 1000.0
    eff[cov == 0] = np.nan
    return sp, ac, eff, cov


def parse_events(path):
    rows = []
    for ev in ET.parse(path).getroot().iter('Event'):
        kids = list(ev)
        if not kids or kids[0].tag == 'Delete':
            continue
        top = kids[0]
        t_ev = ts(ev.get('EventTime'))
        t_calc = ev.get('CalculatedTimestamp')
        t = ts(t_calc) if (t_calc and top.tag == 'ShotAtGoal') else t_ev
        rows.append(dict(id=ev.get('EventId'), type=top.tag, attrs=json.dumps(dict(top.attrib)), t=t, avail=max(t_ev, t)))
    return rows


def windows_task12(active):
    T = len(active); cs = np.r_[0, np.cumsum(~active)]
    i = np.arange(T)
    ok = (i >= 999) & (i + 1000 < T)
    j = np.clip(i, 999, T - 1001)
    ok &= (cs[j + 1001] - cs[j - 999]) == 0
    out = []
    mk = np.diff(np.r_[0, ok.astype(int), 0])
    for a, b in zip(np.where(mk == 1)[0], np.where(mk == -1)[0]):
        out.extend(range(a, b, 25))
    return out


def windows_task3(active):
    T = len(active); cs = np.r_[0, np.cumsum(~active)]
    out, i = [], 999
    while i < T:
        if cs[i + 1] - cs[i - 999] == 0:
            out.append(i); i += 750
        else:
            i += 1
    return out


def build_match(match, raw_dir, parsed_dir, out_dir):
    cache = Path(parsed_dir) / f'{match}.npz'
    if not cache.exists():
        Path(parsed_dir).mkdir(parents=True, exist_ok=True)
        subprocess.run([sys.executable, str(HERE / 'parse_positions.py'), find(raw_dir, 'positions', match), str(cache)], check=True)
    z = np.load(cache)
    meta = z['meta']
    info = ET.parse(find(raw_dir, 'matchinformation', match)).getroot().find('.//General')
    home_id, away_id = info.get('HomeTeamId'), info.get('GuestTeamId')
    events = parse_events(find(raw_dir, 'events', match))
    out = Path(out_dir) / match
    (out / 'reference').mkdir(parents=True, exist_ok=True)
    manifest = {'match_id': match, 'framerate': FPS, 'halves': HALVES, 'windows': {'task1': [], 'task2': [], 'task3': []}}
    for half in HALVES:
        sets = [(i, m) for i, m in enumerate(meta) if m[0] == half]
        b = [i for i, m in sets if m[2] == 'BALL'][0]
        N = z[f's{b}_N'].astype(np.int64); N0 = int(N[0]); F = len(N)
        assert np.array_equal(N, N0 + np.arange(F)), 'ball frames are not contiguous'
        T0 = dt.datetime.fromisoformat(str(z[f's{b}_T0']))
        time = np.array([(T0 + dt.timedelta(milliseconds=40 * k)).timestamp() for k in range(F)]) - T0.timestamp()
        d = dict(ball=np.c_[z[f's{b}_X'], z[f's{b}_Y']], possession=z[f's{b}_BallPossession'].astype(np.int8),
                 active=z[f's{b}_BallStatus'] == 1, time=time, frame=N, framerate=np.array(FPS),
                 pitch_bounds=np.array([-52.5, 52.5, -34.0, 34.0]))
        for side, team in (('home', home_id), ('away', away_id)):
            ids = [i for i, m in sets if m[2] == team]
            P = np.full((F, len(ids), 2), np.nan)
            for j, s in enumerate(ids):
                n = z[f's{s}_N'].astype(np.int64) - N0
                P[n, j, 0] = z[f's{s}_X']; P[n, j, 1] = z[f's{s}_Y']
            d[side] = P
            d[side + '_ids'] = np.array([meta[i][3] for i in ids])
            sp, ac, ef, cv = kinematics(P, time, d['active'])
            d[side + '_speed'], d[side + '_acceleration'] = sp, ac
            d[side + '_effort40'], d[side + '_effort_coverage40'] = ef, cv
        d['control'] = control_series(d['home'], d['away'])
        t0 = T0.timestamp(); dur = time[-1]
        keep = [e for e in events if 0 <= e['t'] - t0 <= dur]
        d['event_time'] = np.array([e['t'] - t0 for e in keep])
        d['event_available_time'] = np.array([e['avail'] - t0 for e in keep])
        d['event_type'] = np.array([e['type'] for e in keep])
        d['event_attributes'] = np.array([e['attrs'] for e in keep])
        d['event_id'] = np.array([e['id'] for e in keep])
        np.savez_compressed(out / f'{half}.npz', **d)
        # windows and targets
        c12 = windows_task12(d['active']); c3 = windows_task3(d['active'])
        for task, cuts in (('task1', c12), ('task2', c12), ('task3', c3)):
            ids = [f'{match}_{half}_{N0 + c}' for c in cuts]
            manifest['windows'][task] += [{'id': i, 'half': half, 'cutoff_index': int(c), 'cutoff_frame': int(N0 + c)} for i, c in zip(ids, cuts)]
            if task == 'task1':
                y = np.array([d['possession'][c + 1:c + 1001] for c in cuts], np.int8).reshape(-1, 1000)
            elif task == 'task2':
                y = np.array([d['control'][c + 1:c + 1001] for c in cuts]).reshape(-1, 1000, 2)
            else:
                et, ty = d['event_time'], d['event_type']
                sh, fo = et[ty == 'ShotAtGoal'], et[ty == 'Foul']
                y = np.array([[np.any((sh > time[c]) & (sh <= time[c] + 30)), np.any((fo > time[c]) & (fo <= time[c] + 30))] for c in cuts], np.int64).reshape(-1, 2)
            np.savez_compressed(out / 'reference' / f'{task}_{half}.npz', target=y, sample_ids=np.array(ids))
        print(match, half, 'frames', F, 'players', d['home'].shape[1], d['away'].shape[1], 'events', len(keep),
              'windows t1/t3', len(c12), len(c3), flush=True)
    txt = json.dumps(manifest)
    (out / 'manifest.json').write_text(txt); (out / 'reference' / 'manifest.json').write_text(txt)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--raw-xml-dir', required=True); p.add_argument('--parsed-dir', required=True); p.add_argument('--out', required=True)
    p.add_argument('--matches', nargs='*')
    a = p.parse_args()
    matches = a.matches or sorted({re.search(r'DFL-MAT-(\w+)\.xml', f).group(1) for f in glob.glob(os.path.join(a.raw_xml_dir, '*positions*.xml'))})
    for m in matches:
        build_match(m, a.raw_xml_dir, a.parsed_dir, a.out)
