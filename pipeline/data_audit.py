"""Audit: are the data we model 100% faithful to the raw DFL files and to the official match facts?

For each match it compares three independent sources:
  * the raw DFL XML (match information + raw event log), parsed here with the standard library;
  * our rebuilt Codabench-format data (WORK/data/<match>/<half>.npz), which every model uses;
  * the official facts reported in Team Tech 2, Table A1 (result, ball in play, shots, fouls, corners).
and checks the possession and control fields of the tracking against their own definitions.

Usage: python pipeline/data_audit.py --raw RAW_XML_DIR --data WORK/data --out results/data_audit.json
"""
import argparse
import glob
import json
import os
import re
import xml.etree.ElementTree as ET

import numpy as np

# Team Tech 2, Table A1 (result, ball-in-play minutes, shots, fouls, corners), checked against official statistics there
# shots in TT2 count every ShotAtGoal, including those inside Penalty / FreeKick wrappers
TT2 = {'J03WMX': ('1:2', 57, 21, 19, 10), 'J03WOH': ('4:0', 48, 27, 31, 6), 'J03WOY': ('3:1', 51, 22, 24, 2),
       'J03WPY': ('0:1', 54, 26, 18, 11), 'J03WQQ': ('1:0', 56, 27, 19, 15), 'J03WR9': ('1:2', 57, 27, 25, 6)}


def raw_counts(raw_dir, mid):
    info = ET.parse(glob.glob(os.path.join(raw_dir, f'*matchinformation*{mid}.xml'))[0]).getroot()
    g = info.find('.//General')
    home_id, away_id = g.get('HomeTeamId'), g.get('GuestTeamId')
    out = dict(home=g.get('HomeTeamName'), away=g.get('GuestTeamName'), official_result=g.get('Result'))
    ev = ET.parse(glob.glob(os.path.join(raw_dir, f'*events_raw*{mid}.xml'))[0]).getroot()
    c = dict(shots=0, shots_all=0, shots_inside_set_piece_wrapper=0, fouls=0, corners=0, cautions=0, goals_home=0, goals_away=0, deleted_rows=0)
    for e in ev.iter('Event'):
        kids = list(e)
        if not kids:
            continue
        tag = kids[0].tag
        if tag == 'Delete':
            c['deleted_rows'] += 1; continue
        for sh in e.iter('ShotAtGoal'):                 # every shot, also those inside a Penalty / FreeKick wrapper
            c['shots_all'] += 1
            if sh.find('.//SuccessfulShot') is not None:
                c['goals_home' if sh.get('Team') == home_id else 'goals_away'] += 1
        if tag == 'ShotAtGoal':                         # the rows Codabench types as ShotAtGoal (Task 3 labels)
            c['shots'] += 1
        elif e.find('.//ShotAtGoal') is not None:
            c['shots_inside_set_piece_wrapper'] += 1
        if tag == 'Foul':
            c['fouls'] += 1
        elif tag == 'CornerKick':
            c['corners'] += 1
        elif tag == 'Caution':
            c['cautions'] += 1
    out.update(c)
    out['raw_result'] = f"{c['goals_home']}:{c['goals_away']}"
    return out


def rebuilt_counts(data_dir, mid):
    c = dict(shots=0, fouls=0, corners=0, live_seconds=0.0, frames=0, possession_label_frames_in_play=0, control_rows_sum_to_1=True,
             control_nan_frames=0, speed_masked_when_dead=True)
    for half in ('firstHalf', 'secondHalf'):
        z = np.load(os.path.join(data_dir, mid, half + '.npz'), allow_pickle=False)
        ty = z['event_type']
        c['shots'] += int(np.sum(ty == 'ShotAtGoal')); c['fouls'] += int(np.sum(ty == 'Foul')); c['corners'] += int(np.sum(ty == 'CornerKick'))
        act = z['active'].astype(bool); c['frames'] += len(act); c['live_seconds'] += float(act.sum() / 25)
        poss = z['possession']; c['possession_label_frames_in_play'] += int(np.isin(poss[act], (1, 2)).sum())
        ctrl = z['control']; ok = np.isfinite(ctrl).all(1); c['control_nan_frames'] += int((~ok).sum())
        c['control_rows_sum_to_1'] &= bool(np.allclose(ctrl[ok].sum(1), 1, atol=1e-9))
        sp = z['home_speed']; dead = ~act
        c['speed_masked_when_dead'] &= bool(np.isnan(sp[dead]).all())
    c['live_minutes'] = round(c['live_seconds'] / 60, 1)
    return c


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--raw', required=True); ap.add_argument('--data', required=True); ap.add_argument('--out', required=True)
    a = ap.parse_args()
    res = {}; ok_all = True
    for mid in sorted(TT2):
        r = raw_counts(a.raw, mid); b = rebuilt_counts(a.data, mid); t = TT2[mid]
        checks = {
            'result: raw goals = official result': r['raw_result'] == r['official_result'],
            'result = Team Tech 2': r['official_result'] == t[0],
            'all shots in raw XML = Team Tech 2': r['shots_all'] == t[2],
            'Codabench shot rows: raw = rebuilt': r['shots'] == b['shots'],
            'fouls: raw = rebuilt = Team Tech 2': r['fouls'] == b['fouls'] == t[3],
            'corners: raw = rebuilt = Team Tech 2': r['corners'] == b['corners'] == t[4],
            'ball in play within 1 min of Team Tech 2': abs(b['live_minutes'] - t[1]) <= 1.0,
            'possession labelled on every in-play frame': b['possession_label_frames_in_play'] == round(b['live_seconds'] * 25),
            'control rows sum to 1': b['control_rows_sum_to_1'],
            'speed is NaN whenever the ball is dead': b['speed_masked_when_dead'],
        }
        ok_all &= all(checks.values())
        res[mid] = dict(raw=r, rebuilt=b, team_tech_2=dict(result=t[0], live_minutes=t[1], shots=t[2], fouls=t[3], corners=t[4]),
                        checks={k: bool(v) for k, v in checks.items()}, all_pass=bool(all(checks.values())))
        print(f"{mid} {r['home']} {r['official_result']} {r['away']}: shots {r['shots_all']} (TT2 {t[2]}), Codabench rows {r['shots']}/{b['shots']} fouls {r['fouls']}/{b['fouls']}/{t[3]} "
              f"corners {r['corners']}/{b['corners']}/{t[4]} live {b['live_minutes']}/{t[1]} min -> {'PASS' if all(checks.values()) else [k for k, v in checks.items() if not v]}")
    tot = {k: sum(res[m]['raw'][k] for m in res) for k in ('shots_all', 'shots', 'shots_inside_set_piece_wrapper', 'fouls', 'corners', 'cautions')}
    tot['goals'] = sum(res[m]['raw']['goals_home'] + res[m]['raw']['goals_away'] for m in res)
    tot['live_minutes'] = float(round(sum(res[m]['rebuilt']['live_seconds'] for m in res) / 60, 1))
    res['totals'] = tot; res['all_pass'] = bool(ok_all)
    print('totals', tot, 'ALL PASS' if ok_all else 'SOME CHECKS FAILED')
    json.dump(res, open(a.out, 'w'), indent=1)


if __name__ == '__main__':
    main()
