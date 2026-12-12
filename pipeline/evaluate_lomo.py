"""Leave-one-match-out evaluation with the official metrics, on the official window rule.

For each of the six matches: train on the other five (models.py, the same code as train.py), export the trees,
then forecast every official evaluation window of the held-out match with the submission's own forecast rules
(f4e_lib.possession_from_features / control_from_features). Baselines are scored on the same windows:
  * "repeat the current state": current team for all 1,000 frames / current control share for all frames;
  * "median switch count": the training matches' median number of changes, for every window (switch-count metric);
  * "kit baseline": the starting kit's ridge model (features.py), also trained on the other five matches (--kit);
  * ablation: the control model without the effort features (does effort "buy" future space?).

Usage: python evaluate_lomo.py --features FEATURE_DIR --data DATA_DIR --out ../results [--kit STARTING_KIT_DIR] [--fast]
       [--swap-features SWAP_FEATURE_DIR]
--swap-features adds the training matches' windows with home and away exchanged to the control model's training
rows (train.control_rows); the held-out match is always scored as it is.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent / 'submission'))
import models as M  # noqa: E402
import f4e_lib as L  # noqa: E402
from export_hgb import export  # noqa: E402
from train import load_tables, rows, control_rows  # noqa: E402
from extract_features import prefix  # noqa: E402

EVENT_DROP = M.CTRL_EXCLUDE + ['c_all', 'c_m300']


def kit_features(data_dir, match, kit_dir):
    """Starting-kit feature vectors for the official windows of one match."""
    sys.path.insert(0, str(Path(kit_dir) / 'submission'))
    from features import feature_vector  # the kit's own baseline features
    man = json.loads((Path(data_dir) / match / 'manifest.json').read_text())
    out = []
    for half in ('firstHalf', 'secondHalf'):
        d = dict(np.load(Path(data_dir) / match / f'{half}.npz'))
        for w in man['windows']['task1']:
            if w['half'] == half:
                out.append(feature_vector(prefix(d, w['cutoff_index'])))
    return np.asarray(out)


def ridge_fit(x, y, alpha=10.0):
    mu = x.mean(0); sc = x.std(0); sc[sc < 1e-8] = 1
    xx = np.column_stack([np.ones(len(x)), (x - mu) / sc]); pen = np.eye(xx.shape[1]) * alpha; pen[0, 0] = 0
    return mu, sc, np.linalg.solve(xx.T @ xx + pen, xx.T @ y)


def ridge_pred(model, x):
    mu, sc, coef = model
    return np.column_stack([np.ones(len(x)), (x - mu) / sc]) @ coef


def shrink_control(P, res, order):
    """Nested choice of the control shrink factors: for each held-out match they are fitted on the other
    five matches' out-of-fold predictions only. Replaces p_ctrl (keeps the raw ensemble as p_ctrl_raw),
    updates the per-match control errors and stores the all-match factors used by train.py."""
    raw = P.get('p_ctrl_raw', P['p_ctrl'])
    n = [res['by_match'][m]['windows'] for m in order]
    idx = np.repeat(np.arange(len(order)), n)
    out, nested, nested_a = np.empty_like(raw), {}, {}
    for i, m in enumerate(order):
        ks, pulls = M.fit_shrink(P['y_ctrl'][idx != i], raw[idx != i], P['last_ctrl'][idx != i])
        out[idx == i] = M.apply_shrink(raw[idx == i], P['last_ctrl'][idx == i], ks, pulls)
        nested[m] = ks; nested_a[m] = pulls
        res['by_match'][m]['control_mae_unshrunk'] = M.control_mae(P['y_ctrl'][idx == i], raw[idx == i])
        res['by_match'][m]['control_mae'] = M.control_mae(P['y_ctrl'][idx == i], out[idx == i])
    P['p_ctrl_raw'], P['p_ctrl'] = raw, out
    ks, pulls = M.fit_shrink(P['y_ctrl'], raw, P['last_ctrl'])
    res['control_shrink'] = {'knots_frames': M.SHRINK_KNOTS, 'k': ks, 'a': pulls, 'nested_k': nested, 'nested_a': nested_a,
                             'control_mae_unshrunk': M.control_mae(P['y_ctrl'], raw), 'control_mae_nested': M.control_mae(P['y_ctrl'], out)}
    print('control shrink', json.dumps(res['control_shrink']), flush=True)


def main(a):
    tabs, names = load_tables(a.features)
    matches = sorted(tabs)
    res = {'by_match': {}, 'pooled': {}, 'control_team_swap': bool(a.swap_features)}
    pooled = {k: [] for k in ('y_poss', 'p_poss', 'last_poss', 'med_poss', 'y_ctrl', 'p_ctrl', 'last_ctrl', 'noeff_ctrl', 'kit_poss', 'kit_ctrl')}
    ev = {'shot': ([], []), 'foul': ([], [])}
    kitX = {m: kit_features(a.data, m, a.kit) for m in matches} if a.kit else {}
    for te in matches:
        t0 = time.time()
        train = {m: tabs[m] for m in matches if m != te}
        X = rows(train, 'X', 't12').astype(np.float64); poss = rows(train, 'poss', 't12').astype(np.int64); ctrl = rows(train, 'ctrl', 't12').astype(np.float64)
        T = tabs[te]; g = T['grid']
        Xte = T['X'][g].astype(np.float64); yp = T['poss'][g].astype(np.int64); yc = T['ctrl'][g].astype(np.float64)
        # Task 1
        same, count, fp = M.fit_possession(X, poss, names)
        fs, fn = L.Forest(export(same, 'p_'), 'p_'), L.Forest(export(count, 'n_'), 'n_')
        prior = M.count_prior(train.values())
        pp = np.stack([L.possession_from_features(x, names, fs, fn, M.HZ_P, M.RAMP, fp, prior, M.COUNT_SHRINK) for x in Xte]).astype(np.int64)
        cur = np.where(Xte[:, names.index('poss_home')] > 0.5, 1, 2)
        last = np.repeat(cur[:, None], 1000, 1)
        med = int(prior)
        medlab = np.stack([L.decode_possession(np.where(c == 1, 0.99, 0.01) * np.ones(1000), med) for c in cur])
        # Task 2
        Xc, yc_tr = control_rows(train, names, a.swap_features)
        cms, fc = M.fit_control_ensemble(Xc, yc_tr, names)
        fcf = [L.Forest(export(cm, pre), pre) for cm, pre in zip(cms, M.CTRL_PREFIXES)]
        pc = np.stack([L.control_from_features(x, names, fcf, M.HZ_C, fc) for x in Xte])
        lastc = np.repeat(Xte[:, names.index('c_now')][:, None], 1000, 1)
        row = {'windows': int(g.sum()),
               'macro_f1': M.macro_f1(yp, pp), 'switch_count_mae': M.switch_mae(yp, pp),
               'macro_f1_repeat': M.macro_f1(yp, last), 'switch_count_mae_repeat': M.switch_mae(yp, last),
               'switch_count_mae_median': M.switch_mae(yp, medlab),
               'control_mae': M.control_mae(yc, pc), 'control_mae_repeat': M.control_mae(yc, lastc)}
        if not a.fast:
            cns, fcn = M.fit_control_ensemble(Xc, yc_tr, names, drop=M.EFFORT)
            fcnf = [L.Forest(export(cn, pre), pre) for cn, pre in zip(cns, M.CTRL_PREFIXES)]
            pcn = np.stack([L.control_from_features(x, names, fcnf, M.HZ_C, fcn) for x in Xte])
            row['control_mae_no_effort'] = M.control_mae(yc, pcn); pooled['noeff_ctrl'].append(pcn)
        if a.kit:
            kx = np.concatenate([kitX[m] for m in train])
            ky1 = np.concatenate([(tabs[m]['poss'][tabs[m]['grid']].reshape(-1, 40, 25) == 1).mean(2) for m in train])
            ky2 = np.concatenate([tabs[m]['ctrl'][tabs[m]['grid']].reshape(-1, 40, 25).mean(2) for m in train])
            k1 = np.repeat(np.where(ridge_pred(ridge_fit(kx, ky1), kitX[te]) >= .5, 1, 2), 25, axis=1)
            k2 = np.repeat(np.clip(ridge_pred(ridge_fit(kx, ky2), kitX[te]), 0, 1), 25, axis=1)
            row.update({'macro_f1_kit': M.macro_f1(yp, k1), 'switch_count_mae_kit': M.switch_mae(yp, k1), 'control_mae_kit': M.control_mae(yc, k2)})
            pooled['kit_poss'].append(k1); pooled['kit_ctrl'].append(k2)
        # Task 3: can a classifier beat "no event"? (official Task 3 windows)
        fe = [n for n in names if n not in EVENT_DROP]; ie = [names.index(f) for f in fe]
        Xtr3 = rows(train, 'X', 't3')[:, ie]; Xte3 = T['X'][T['grid3']][:, ie]
        for e in ('shot', 'foul'):
            clf = HistGradientBoostingClassifier(max_iter=150, learning_rate=0.03, max_leaf_nodes=7, min_samples_leaf=300, l2_regularization=5, random_state=0)
            clf.fit(Xtr3, rows(train, e, 't3'))
            ev[e][0].append(clf.predict_proba(Xte3)[:, 1]); ev[e][1].append(T[e][T['grid3']])
        res['by_match'][te] = row
        for k, v in (('y_poss', yp), ('p_poss', pp), ('last_poss', last), ('med_poss', medlab), ('y_ctrl', yc), ('p_ctrl', pc), ('last_ctrl', lastc)):
            pooled[k].append(v)
        print(te, json.dumps({k: (np.round(v, 3).tolist() if isinstance(v, list) else round(v, 4)) for k, v in row.items()}), '%.0f s' % (time.time() - t0), flush=True)
    P = {k: np.concatenate(v) for k, v in pooled.items() if v}
    shrink_control(P, res, [m for m in matches if m in res['by_match']])
    pr = res['pooled']
    pr['windows'] = int(len(P['y_poss']))
    pr['ours'] = {'macro_f1': M.macro_f1(P['y_poss'], P['p_poss']), 'switch_count_mae': M.switch_mae(P['y_poss'], P['p_poss']),
                  'control_mae': M.control_mae(P['y_ctrl'], P['p_ctrl'])}
    pr['repeat_current'] = {'macro_f1': M.macro_f1(P['y_poss'], P['last_poss']), 'switch_count_mae': M.switch_mae(P['y_poss'], P['last_poss']),
                            'control_mae': M.control_mae(P['y_ctrl'], P['last_ctrl'])}
    pr['median_switch_count'] = {'switch_count_mae': M.switch_mae(P['y_poss'], P['med_poss'])}
    if 'noeff_ctrl' in P:
        pr['ours_without_effort'] = {'control_mae': M.control_mae(P['y_ctrl'], P['noeff_ctrl'])}
    if 'kit_poss' in P:
        pr['kit_baseline'] = {'macro_f1': M.macro_f1(P['y_poss'], P['kit_poss']), 'switch_count_mae': M.switch_mae(P['y_poss'], P['kit_poss']),
                              'control_mae': M.control_mae(P['y_ctrl'], P['kit_ctrl'])}
    t3 = {}
    for e, (ps, ys) in ev.items():
        p, y = np.concatenate(ps), np.concatenate(ys)
        t3[e] = {'windows': int(len(y)), 'rate': float(y.mean()), 'auc': float(roc_auc_score(y, p)), 'max_prob': float(p.max()),
                 'points_no_event': M.points(np.zeros(len(y), int), y), 'points_classifier_p>0.5': M.points((p > 0.5).astype(int), y)}
    pr['task3'] = t3
    # curves for the figures (per second ahead)
    acc = lambda y, p: (y == p).reshape(len(y), 40, 25).mean(axis=(0, 2))
    err = lambda y, p: (100 * np.abs(y - p)).reshape(len(y), 40, 25).mean(axis=(0, 2))
    curves = {'possession_accuracy_ours': acc(P['y_poss'], P['p_poss']), 'possession_accuracy_repeat': acc(P['y_poss'], P['last_poss']),
              'control_mae_ours': err(P['y_ctrl'], P['p_ctrl']), 'control_mae_repeat': err(P['y_ctrl'], P['last_ctrl'])}
    if 'kit_ctrl' in P:
        curves['control_mae_kit'] = err(P['y_ctrl'], P['kit_ctrl']); curves['possession_accuracy_kit'] = acc(P['y_poss'], P['kit_poss'])
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / 'lomo_curves.npz', **curves)
    np.savez_compressed(out / 'lomo_predictions.npz', **{k: (v.astype(np.float32) if v.dtype.kind == 'f' else v.astype(np.int8)) for k, v in P.items()})
    (out / 'lomo_results.json').write_text(json.dumps(res, indent=2))
    print(json.dumps(pr, indent=2))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--features', required=True); p.add_argument('--data', required=True); p.add_argument('--out', required=True)
    p.add_argument('--kit'); p.add_argument('--fast', action='store_true', help='skip the effort ablation')
    p.add_argument('--swap-features', help='feature tables with home and away exchanged (extract_features.py --swap)')
    main(p.parse_args())
