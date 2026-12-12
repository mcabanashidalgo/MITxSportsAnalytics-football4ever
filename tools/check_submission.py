"""Pre-upload check: package the submission, run it with the official Codabench programs, and stress-test its inputs.

    python tools/check_submission.py --submission submission --kit /path/to/starting_kit_v2 --data /path/to/public_data [--zip submission.zip]

1. Builds the ZIP exactly like the kit's `student.py package` (files at the top level, no __pycache__).
2. Unpacks it into an empty temporary folder and runs the kit's own ingestion_program/ingestion.py and
   scoring_program/scoring.py on the public data (the same programs Codabench runs), then prints the scores.
3. Calls the three models on unusual inputs (one frame of history, no events, missing players, Python lists,
   missing optional keys) and checks every output against the validation rules of ingestion.py.
"""
import argparse
import importlib.util
import json
import subprocess
import sys
import tempfile
import time
import zipfile
from pathlib import Path

import numpy as np


def package(sub, out):
    for name in ['forecast_model.py', 'control_model.py', 'event_model.py']:
        if not (sub / name).is_file():
            raise FileNotFoundError(name)
    with zipfile.ZipFile(out, 'w', zipfile.ZIP_DEFLATED) as z:
        for f in sorted(sub.rglob('*')):
            if f.is_file() and '__pycache__' not in f.parts:
                z.write(f, f.relative_to(sub))
    return out


def load_models(sub):
    models = {}
    for task, (mod, cls) in {'task1': ('forecast_model', 'ForecastModel'), 'task2': ('control_model', 'ControlModel'), 'task3': ('event_model', 'EventModel')}.items():
        spec = importlib.util.spec_from_file_location(mod, sub / (mod + '.py')); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
        models[task] = getattr(m, cls)(str(sub))
    return models


def validate(task, p):
    """The checks of ingestion_program/ingestion.py."""
    p = np.asarray(p)
    shape = {'task1': (1000,), 'task2': (1000, 2), 'task3': (2,)}[task]
    assert p.shape == shape and np.isfinite(p).all(), f'{task}: shape {p.shape}'
    if task == 'task1':
        assert p.dtype.kind in 'iu' and np.isin(p, [1, 2]).all()
    if task == 'task2':
        assert not (p < 0).any() and not (p > 1).any() and np.allclose(p.sum(axis=1), 1, atol=1e-6)
    if task == 'task3':
        assert p.dtype.kind in 'iu' and np.isin(p, [0, 1, 2]).all()


def stress(sub, kit, data):
    sys.path.insert(0, str(kit / 'ingestion_program'))
    from history import prefix
    models = load_models(sub)
    with np.load(data / 'firstHalf.npz', allow_pickle=False) as d:
        full = {k: d[k] for k in d.files}
    base = prefix(full, 20000)
    cases = {'normal (20,000 frames of history)': base,
             'one frame of history': prefix(full, 0),
             'no events': {**base, **{k: base[k][:0] for k in ('event_time', 'event_available_time', 'event_type', 'event_attributes', 'event_id')}},
             'two players missing': {**base, 'home': np.where(np.arange(base['home'].shape[1])[None, :, None] < 2, np.nan, base['home'])},
             'control with NaN at the cutoff': {**base, 'control': np.vstack([base['control'][:-1], [[np.nan, np.nan]]])},
             'Python lists instead of arrays': {k: (v.tolist() if isinstance(v, np.ndarray) and v.ndim <= 2 and v.size < 10 ** 6 else v) for k, v in base.items()},
             'no control / effort keys': {k: v for k, v in base.items() if k not in ('control', 'home_effort40', 'away_effort40', 'home_acceleration', 'away_acceleration')},
             'empty dictionary': {}}
    ok = True
    for name, tr in cases.items():
        try:
            for task, m in models.items():
                validate(task, m.predict(tr))
            print('  OK   ', name)
        except Exception as e:  # noqa: BLE001
            ok = False; print('  FAIL ', name, repr(e))
    t = time.perf_counter()
    for i in range(20):
        tr = prefix(full, 30000 + 25 * i)
        for m in models.values():
            m.predict(tr)
    print('  time per window (3 models, incl. history copy): %.3f s' % ((time.perf_counter() - t) / 20))
    return ok


def main(a):
    sub, kit, data = Path(a.submission).resolve(), Path(a.kit).resolve(), Path(a.data).resolve()
    zpath = Path(a.zip).resolve() if a.zip else Path(tempfile.gettempdir()) / 'f4e_submission.zip'
    package(sub, zpath)
    with zipfile.ZipFile(zpath) as z:
        names = z.namelist()
    print('1. Packaged %s (%d files, %.0f kB): %s' % (zpath.name, len(names), zpath.stat().st_size / 1024, ', '.join(names)))
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp); (tmp / 'sub').mkdir()
        with zipfile.ZipFile(zpath) as z:
            z.extractall(tmp / 'sub')
        print('2. Official ingestion + scoring on the public data, from a fresh folder:')
        t = time.perf_counter()
        subprocess.run([sys.executable, str(kit / 'ingestion_program' / 'ingestion.py'), '--input-dir', str(data), '--submission-dir', str(tmp / 'sub'),
                        '--output-dir', str(tmp / 'pred')], check=True)
        subprocess.run([sys.executable, str(kit / 'scoring_program' / 'scoring.py'), '--reference-dir', str(data / 'reference'),
                        '--prediction-dir', str(tmp / 'pred'), '--output-dir', str(tmp / 'scores')], check=True, stdout=subprocess.DEVNULL)
        scores = json.loads((tmp / 'scores' / 'scores.json').read_text())
        meta = json.loads((tmp / 'pred' / 'metadata.json').read_text())
        print('   scores:', json.dumps(scores))
        print('   ingestion runtime %.1f s for %s windows (wall %.1f s)' % (meta['runtime_seconds'], meta['counts'], time.perf_counter() - t))
        print('3. Stress tests on unusual inputs (fresh folder):')
        ok = stress(tmp / 'sub', kit, data)
    if a.scores_out:
        Path(a.scores_out).write_text(json.dumps(scores, indent=2))
    print('\nALL CHECKS PASSED' if ok else '\nSOME CHECKS FAILED')
    return 0 if ok else 1


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--submission', required=True); p.add_argument('--kit', required=True); p.add_argument('--data', required=True)
    p.add_argument('--zip'); p.add_argument('--scores-out')
    sys.exit(main(p.parse_args()))
