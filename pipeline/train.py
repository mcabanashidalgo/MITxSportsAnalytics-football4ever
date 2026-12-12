"""Train the final models and write the weight files of the Codabench submission.

Usage:
    python train.py --features FEATURE_DIR --submission ../submission [--exclude MATCH ...]
    [--swap-features SWAP_FEATURE_DIR]
(--swap-features: the same matches with home and away exchanged, from extract_features.py --swap; these rows are
added to the control model's training data only. --exclude builds a copy that has never seen the given matches, e.g. to score it on the public match with the
official Codabench programs.)
"""
import argparse
import glob
import json
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import models as M  # noqa: E402
from export_hgb import export  # noqa: E402


def load_tables(feature_dir, exclude=()):
    tabs = {}
    for f in sorted(glob.glob(os.path.join(feature_dir, '*.npz'))):
        m = Path(f).stem
        if m in exclude:
            continue
        z = np.load(f); tabs[m] = {k: z[k] for k in z.files}
    names = [str(s) for s in next(iter(tabs.values()))['names']]
    return tabs, names


def rows(tabs, key, mask):
    return np.concatenate([t[key][t[mask]] for t in tabs.values()])


def control_rows(tabs, names, swap_dir=None):
    """Task 2 training rows: the windows of the given matches, plus (swap_dir) the same windows with home and
    away exchanged. The swapped copy's target is 1 - home share, so the change it learns flips sign."""
    X = rows(tabs, 'X', 't12').astype(np.float64); ctrl = rows(tabs, 'ctrl', 't12').astype(np.float64)
    if not swap_dir:
        return X, ctrl
    sw, sn = load_tables(swap_dir, exclude=[Path(m).stem for m in os.listdir(swap_dir) if Path(m).stem not in tabs])
    if sn != names or sorted(sw) != sorted(tabs):
        raise ValueError(f'swapped tables do not match: {sorted(sw)} vs {sorted(tabs)}')
    sw = {m: sw[m] for m in tabs}
    return (np.concatenate([X, rows(sw, 'X', 't12').astype(np.float64)]),
            np.concatenate([ctrl, rows(sw, 'ctrl', 't12').astype(np.float64)]))


def load_shrink(path, exclude=()):
    """Control shrink factors k and pulls a from evaluate_lomo.py: the all-match values, or, when one match is
    excluded, the values fitted without it, so a held-out check stays honest. Returns (k, a) or (None, None)."""
    try:
        cs = json.loads(Path(path).read_text())['control_shrink']
    except Exception:
        print('no control shrink found in', path, '- serving the unshrunk ensemble', flush=True)
        return None, None
    if exclude:
        if len(exclude) != 1:
            return None, None
        m = sorted(exclude)[0]
        return cs['nested_k'].get(m), cs.get('nested_a', {}).get(m)
    return cs['k'], cs.get('a')


def main(feature_dir, sub_dir, exclude=(), shrink_from=None, swap_dir=None):
    tabs, names = load_tables(feature_dir, exclude)
    X = rows(tabs, 'X', 't12').astype(np.float64)
    poss = rows(tabs, 'poss', 't12').astype(np.int64)
    ctrl = rows(tabs, 'ctrl', 't12').astype(np.float64)
    sub = Path(sub_dir); sub.mkdir(parents=True, exist_ok=True)

    same, count, fp = M.fit_possession(X, poss, names)
    prior = M.count_prior(tabs.values())
    np.savez_compressed(sub / 'forecast_weights.npz', **export(same, 'p_'), **export(count, 'n_'), horizons=M.HZ_P,
                        feat_names=np.array(fp), ramp=np.array(M.RAMP), count_prior=np.array(prior), count_shrink=np.array(M.COUNT_SHRINK))
    Xc, yc = control_rows(tabs, names, swap_dir)
    ctrl_models, fc = M.fit_control_ensemble(Xc, yc, names)
    trees = {}
    for m, pre in zip(ctrl_models, M.CTRL_PREFIXES):
        trees.update(export(m, pre))
    shrink, pull = load_shrink(shrink_from, exclude)
    extra = {'shrink': np.array(shrink), 'shrink_knots': np.array(M.SHRINK_KNOTS)} if shrink else {}
    if shrink and pull and any(pull):
        extra['pull'] = np.array(pull)
    np.savez_compressed(sub / 'control_weights.npz', **trees, horizons=M.HZ_C, feat_names=np.array(fc),
                        prefixes=np.array(M.CTRL_PREFIXES), **extra)
    info = {'matches': sorted(tabs), 'training_windows': int(len(X)), 'possession_features': len(fp), 'control_features': len(fc),
            'control_models': len(ctrl_models), 'control_training_rows': int(len(Xc)), 'control_team_swap': bool(swap_dir), 'control_shrink': shrink, 'control_pull': pull, 'ramp': M.RAMP, 'count_prior': prior, 'count_shrink': M.COUNT_SHRINK, 'event_rule': 'shot yes when calibrated p >= shot_yes_at, foul yes when p >= foul_yes_at (event_weights.npz, see event_model.py)'}
    (sub / 'training.json').write_text(json.dumps(info, indent=2))
    print('trained on', len(X), 'windows from', ', '.join(sorted(tabs)), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--features', required=True); p.add_argument('--submission', required=True); p.add_argument('--exclude', nargs='*', default=[])
    p.add_argument('--shrink-from', default=str(Path(__file__).resolve().parent.parent / 'results' / 'lomo_results.json'),
                   help='lomo_results.json holding the control shrink factors (written by evaluate_lomo.py)')
    p.add_argument('--swap-features', help='feature tables with home and away exchanged (extract_features.py --swap)')
    a = p.parse_args()
    main(a.features, a.submission, a.exclude, a.shrink_from, a.swap_features)
