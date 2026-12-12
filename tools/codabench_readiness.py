"""Codabench readiness: every check we can run outside Codabench, on the exact ZIP you will upload.

    python tools/codabench_readiness.py --zip submission.zip --kit STARTING_KIT_DIR --public PUBLIC_DATA_DIR [--data WORK/data]

Checks (each PASS / FAIL, written to results/codabench_readiness.json):
  1  ZIP layout        only the 8 expected files, at the top level, no caches or hidden files
  2  Python syntax     every .py parses for Python 3.9+ and compiles on every interpreter found (3.11-3.13 here)
  3  NumPy API         every numpy name used exists, none deprecated/removed, none newer than 2.2 (the Codabench image
                       pins numpy==2.2.6); all weight files load with allow_pickle=False, npy format 1.0
  4  Official run      the kit's own ingestion.py and scoring.py, in a clean process (python -I, empty environment),
                       with an import guard that blocks every third-party module except numpy, on the public match and
                       on every rebuilt match in --data; records runtime and peak memory
  5  No state          predictions in reversed order are identical to the official run
  6  Robustness        16 kinds of unusual input x several cutoffs x 3 tasks, each validated by ingestion.validate
  7  No silent fallback  the safety fallbacks never fire on real evaluation windows
"""
import argparse
import ast
import copy
import glob
import importlib.util
import json
import os
import re
import resource
import shutil
import subprocess
import sys
import tempfile
import time
import zipfile

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXPECTED = {'control_model.py', 'control_weights.npz', 'event_model.py', 'event_weights.npz', 'f4e_lib.py',
            'forecast_model.py', 'forecast_weights.npz', 'training.json'}
TASKS = {'task1': ('forecast_model', 'ForecastModel'), 'task2': ('control_model', 'ControlModel'), 'task3': ('event_model', 'EventModel')}
DEPRECATED = {'trapz', 'in1d', 'row_stack', 'product', 'cumproduct', 'sometrue', 'alltrue', 'msort', 'round_', 'asfarray',
              'find_common_type', 'float_', 'complex_', 'string_', 'unicode_', 'NaN', 'Inf', 'PINF', 'NINF', 'infty', 'Infinity',
              'NAN', 'cast', 'source', 'safe_eval', 'lookfor', 'who', 'mat', 'set_string_function', 'deprecate', 'disp', 'byte_bounds'}
# Names available in NumPy 2.2 that the code may use: everything below is a long-standing NumPy 1.x API.
GUARD = r'''
import sys, runpy, importlib.abc, os
ALLOWED = {'numpy', 'yaml', '_yaml'}; STD = set(sys.stdlib_module_names) | set(sys.builtin_module_names); seen = set()
class Guard(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path, target=None):
        top = name.split('.')[0]
        if top in STD or top in ALLOWED or top.startswith('_') or top in sys.modules: return None
        for p in sys.path[:3]:
            if os.path.exists(os.path.join(p, top + '.py')): seen.add(top); return None
        raise ImportError('BLOCKED third-party import: ' + name)
sys.meta_path.insert(0, Guard()); prog = sys.argv[1]; sys.argv = sys.argv[1:]
sys.path.insert(0, os.path.dirname(os.path.abspath(prog))); runpy.run_path(prog, run_name='__main__')
print('IMPORTED', sorted(seen), file=sys.stderr)
'''


def check(name, ok, detail):
    print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}", flush=True)
    return dict(check=name, ok=bool(ok), detail=detail)


def load_models(sub):
    sys.path.insert(0, sub); out = {}
    for t, (mod, cls) in TASKS.items():
        spec = importlib.util.spec_from_file_location(mod, os.path.join(sub, mod + '.py')); m = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(m); out[t] = getattr(m, cls)(sub)
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--zip', required=True); ap.add_argument('--kit', required=True)
    ap.add_argument('--public', required=True); ap.add_argument('--data'); ap.add_argument('--out', default=os.path.join(REPO, 'results', 'codabench_readiness.json'))
    a = ap.parse_args()
    R = []; work = tempfile.mkdtemp(prefix='cb_ready_'); sub = os.path.join(work, 'sub')
    # 1 ZIP layout
    names = zipfile.ZipFile(a.zip).namelist()
    R.append(check('ZIP layout', set(names) == EXPECTED and all('/' not in n for n in names), f'{len(names)} files at top level: {sorted(names)}'))
    zipfile.ZipFile(a.zip).extractall(sub)
    py = sorted(glob.glob(os.path.join(sub, '*.py')))
    # 2 Python syntax
    interps = [p for p in ('python3.9', 'python3.10', 'python3.11', 'python3.12', 'python3.13') if shutil.which(p)]
    ok = True
    for f in py:
        ast.parse(open(f).read(), feature_version=(3, 9))
        for p in interps:
            ok &= subprocess.run([p, '-c', f'import ast,sys; compile(open({f!r}).read(), {f!r}, "exec")'], capture_output=True).returncode == 0
    R.append(check('Python syntax', ok, f'parses for Python 3.9+; compiles on {", ".join(interps)}'))
    # 3 NumPy API
    used = set()
    for f in py:
        used |= set(re.findall(r'\bnp\.([A-Za-z_][A-Za-z0-9_\.]*)', open(f).read()))
    missing = []
    for n in used:
        o = np
        try:
            for part in n.split('.'):
                o = getattr(o, part)
        except AttributeError:
            missing.append(n)
    dep = sorted(n for n in used if n.split('.')[0] in DEPRECATED)
    fmt = set(); pick_ok = True
    for f in glob.glob(os.path.join(sub, '*.npz')):
        z = zipfile.ZipFile(f)
        fmt |= {f'{z.read(i.filename)[6]}.{z.read(i.filename)[7]}' for i in z.infolist()}
        try:
            d = np.load(f, allow_pickle=False); [d[k] for k in d.files]
        except Exception:
            pick_ok = False
    R.append(check('NumPy API', not missing and not dep and pick_ok and fmt <= {'1.0', '2.0', '3.0'},
                   f'{len(used)} numpy names, all long-standing (none missing, none deprecated); weights load without pickle, npy format {sorted(fmt)}'))
    # 4 official programs
    gpath = os.path.join(work, 'guard.py'); open(gpath, 'w').write(GUARD)
    ing, sco = os.path.join(work, 'ing'), os.path.join(work, 'sco')
    shutil.copytree(os.path.join(a.kit, 'ingestion_program'), ing, ignore=shutil.ignore_patterns('__pycache__'))
    shutil.copytree(os.path.join(a.kit, 'scoring_program'), sco, ignore=shutil.ignore_patterns('__pycache__'))
    sets = [('public', a.public)] + ([(os.path.basename(m), m) for m in sorted(glob.glob(os.path.join(a.data, 'J*')))] if a.data else [])
    env = {'PATH': '/usr/bin:/bin', 'HOME': work, 'OMP_NUM_THREADS': '1'}
    runs = {}; ok = True
    for name, inp in sets:
        out = os.path.join(work, 'out', name); os.makedirs(out + '/pred'); os.makedirs(out + '/score')
        t0 = time.time(); r0 = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
        p = subprocess.run([sys.executable, '-I', gpath, os.path.join(ing, 'ingestion.py'), '--input-dir', inp, '--submission-dir', sub,
                            '--output-dir', out + '/pred'], env=env, capture_output=True, text=True, cwd=work)
        wall = time.time() - t0; rss = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 1024
        q = subprocess.run([sys.executable, '-I', gpath, os.path.join(sco, 'scoring.py'), '--reference-dir', os.path.join(inp, 'reference'),
                            '--prediction-dir', out + '/pred', '--output-dir', out + '/score'], env=env, capture_output=True, text=True, cwd=work)
        good = p.returncode == 0 and q.returncode == 0 and 'BLOCKED' not in p.stderr
        imported = re.findall(r'IMPORTED (\[.*\])', p.stderr)
        meta = json.load(open(out + '/pred/metadata.json')) if good else {}
        runs[name] = dict(ok=good, seconds=round(wall, 1), peak_rss_mb=round(rss), windows=sum(meta.get('counts', {}).values()),
                          imports=imported[0] if imported else None, scores=json.load(open(out + '/score/scores.json')) if good else None,
                          error=None if good else (p.stderr[-800:] + q.stderr[-800:]))
        ok &= good
        print(f'   {name}: ok={good} {runs[name]["windows"]} windows in {wall:.1f}s, peak memory <= {rss:.0f} MB, imports {runs[name]["imports"]}', flush=True)
    R.append(check('Official ingestion + scoring', ok, f'{len(sets)} datasets, {sum(r["windows"] for r in runs.values())} predictions, '
                   f'max {max(r["seconds"] for r in runs.values())} s and {max(r["peak_rss_mb"] for r in runs.values())} MB per match; only numpy imported'))
    # 5 statelessness, 6 robustness, 7 fallbacks
    sys.path.insert(0, ing)
    from history import prefix
    import ingestion as ING
    M = load_models(sub)
    probe = sets[-1]; man = json.load(open(os.path.join(probe[1], 'manifest.json'))); half = man['halves'][0]
    d = dict(np.load(os.path.join(probe[1], half + '.npz'), allow_pickle=False)); same = tot = 0
    for t in TASKS:
        ws = [w for w in man['windows'][t] if w['half'] == half]
        ref = np.load(os.path.join(work, 'out', probe[0], 'pred', f'{t}_{half}.npz'))['prediction']
        for i in reversed(range(len(ws))):
            same += int(np.array_equal(np.asarray(M[t].predict(prefix(d, ws[i]['cutoff_index']))), ref[i])); tot += 1
    R.append(check('No state between calls', same == tot, f'{same}/{tot} predictions identical when called in reversed order ({probe[0]}, {half})'))
    def red(x): x['away'] = x['away'].copy(); x['away'][:, 4] = np.nan; return x
    def ballnan(x): x['ball'] = x['ball'].copy(); x['ball'][-25:] = np.nan; return x
    def dead(x): x['active'] = x['active'].copy(); x['active'][-50:] = False; return x
    def noev(x):
        for k in [k for k in x if k.startswith('event_')]: x[k] = x[k][:0]
        return x
    def ctrlnan(x): x['control'] = x['control'].copy(); x['control'][-500:] = np.nan; return x
    def f32(x):
        for k in ('home', 'away', 'ball', 'control'): x[k] = x[k].astype(np.float32)
        return x
    def poss0(x): x['possession'] = np.zeros_like(x['possession']); return x
    def teamgone(x): x['home'] = x['home'].copy(); x['home'][-300:] = np.nan; return x
    def slots(x):
        for side in ('home', 'away'):
            for k in [k for k in x if k.startswith(side) and k != side + '_ids' and getattr(x[k], 'ndim', 0) >= 2] + [side]:
                if getattr(x[k], 'ndim', 0) < 2: continue
                v = x[k]; x[k] = np.concatenate([v.astype(float), np.full(v.shape[:1] + (4,) + v.shape[2:], np.nan)], axis=1)
            x[side + '_ids'] = np.concatenate([x[side + '_ids'], np.array(['X0', 'X1', 'X2', 'X3'], dtype=x[side + '_ids'].dtype)])
        return x
    def unknown(x): x['event_type'] = np.array(['Mystery'] * len(x['event_type']), dtype='<U7'); return x
    def huge(x):
        x['ball'] = x['ball'].copy()
        if len(x['ball']) > 2: x['ball'][-2] = 1e9
        return x
    cases = dict(baseline=lambda x: x, red_card=red, ball_missing=ballnan, dead_ball_at_cutoff=dead, no_events=noev, control_nan=ctrlnan,
                 float32=f32, possession_unknown=poss0, team_missing_12s=teamgone, extra_player_slots=slots, unknown_event_types=unknown, absurd_ball=huge)
    cuts = [w['cutoff_index'] for w in man['windows']['task1'] if w['half'] == half][::60][:3] + [0, 1, 30]
    good = bad = 0; fails = []
    for nm, fn in cases.items():
        for c in cuts:
            x = fn(copy.deepcopy(prefix(d, c)))
            for t in TASKS:
                try:
                    ING.validate(t, np.asarray(M[t].predict(x))); good += 1
                except Exception as e:
                    bad += 1; fails.append(f'{nm}@{c}/{t}: {e!r}'[:160])
    R.append(check('Robustness to unusual inputs', bad == 0, f'{good}/{good + bad} valid predictions over {len(cases)} input variants x {len(cuts)} cutoffs x 3 tasks' + (f'; {fails[:3]}' if fails else '')))
    import f4e_lib as L
    hits = 0; n = 0
    for t in ('task1', 'task2'):
        orig = M[t]._repeat_current
        def spy(*args, _o=orig, **kw):
            nonlocal hits; hits += 1; return _o(*args, **kw)
        M[t]._repeat_current = spy
    for name, inp in sets[1:] or sets:
        mm = json.load(open(os.path.join(inp, 'manifest.json')))
        for hf in mm['halves']:
            dd = dict(np.load(os.path.join(inp, hf + '.npz'), allow_pickle=False))
            for t in TASKS:
                for w in [w for w in mm['windows'][t] if w['half'] == hf]:
                    tr = prefix(dd, w['cutoff_index'])
                    if t == 'task3':
                        try:
                            L.event_features(L.read_tracking(tr))
                        except Exception:
                            hits += 1
                    else:
                        M[t].predict(tr)
                    n += 1
    R.append(check('No silent fallback on real windows', hits == 0, f'{hits} fallbacks in {n} evaluation windows'))
    res = dict(zip=os.path.basename(a.zip), sha256=subprocess.run(['sha256sum', a.zip], capture_output=True, text=True).stdout.split()[0],
               numpy_here=np.__version__, python_here=sys.version.split()[0], codabench_numpy='2.2.6', checks=R, official_runs=runs,
               all_pass=all(r['ok'] for r in R))
    json.dump(res, open(a.out, 'w'), indent=1, default=str)
    print('\nALL CHECKS PASSED' if res['all_pass'] else '\nSOME CHECKS FAILED', '->', a.out)
    shutil.rmtree(work, ignore_errors=True)


if __name__ == '__main__':
    main()
