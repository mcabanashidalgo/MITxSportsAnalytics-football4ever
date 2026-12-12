"""Check that build_dataset.py reproduces the official Codabench public data (match J03WMX) key by key.
Usage: python verify_dataset.py OFFICIAL_PUBLIC_DIR OUR_MATCH_DIR"""
import json, sys
from pathlib import Path
import numpy as np

off, ours = Path(sys.argv[1]), Path(sys.argv[2])
bad = 0
for half in ['firstHalf', 'secondHalf']:
    a = np.load(off / f'{half}.npz'); b = np.load(ours / f'{half}.npz')
    for k in sorted(set(a.files) | set(b.files)):
        if k not in a.files or k not in b.files:
            print(half, k, 'MISSING in', 'ours' if k not in b.files else 'official'); bad += 1; continue
        x, y = a[k], b[k]
        if x.shape != y.shape:
            print(half, k, 'shape', x.shape, y.shape); bad += 1; continue
        if x.dtype.kind in 'fc':
            err = np.nanmax(np.abs(x - y)) if np.isfinite(x).any() else 0.0
            same_nan = np.array_equal(np.isnan(x), np.isnan(y))
            rel = err / max(1.0, float(np.nanmax(np.abs(x)))) if np.isfinite(x).any() else 0.0
            ok = same_nan and rel < 1e-6   # float round-off only (rolling sums over 70k frames)
            status = 'max abs diff %.1e (relative %.1e)' % (err, rel)
        else:
            ok = np.array_equal(x, y); status = 'identical' if ok else 'DIFFERENT'
        print('%-11s %-24s %-14s %s' % (half, k, str(x.shape), ('OK  ' if ok else 'FAIL ') + status))
        bad += not ok
for f in ['manifest.json']:
    ok = json.loads((off / f).read_text()) == json.loads((ours / f).read_text()); print('manifest.json', 'OK identical' if ok else 'FAIL'); bad += not ok
for task in ['task1', 'task2', 'task3']:
    for half in ['firstHalf', 'secondHalf']:
        a = np.load(off / 'reference' / f'{task}_{half}.npz'); b = np.load(ours / 'reference' / f'{task}_{half}.npz')
        ok = np.array_equal(a['sample_ids'], b['sample_ids']) and np.allclose(a['target'], b['target'], atol=1e-9) and a['target'].dtype == b['target'].dtype
        print('reference', task, half, 'OK' if ok else 'FAIL'); bad += not ok
print('\nALL CHECKS PASSED' if bad == 0 else f'\n{bad} CHECKS FAILED')
