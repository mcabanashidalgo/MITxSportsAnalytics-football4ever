"""What the models learned, measured on matches they did not see (leave one match out, official windows).

  * possession: how well P(team on the ball keeps it) separates outcomes at each horizon (AUC), and calibration
    (predicted vs observed) at 5, 10 and 20 s;
  * grouped permutation importance: how much worse each held-out forecast gets when one family of features is
    shuffled (possession: log-loss of P(same team) averaged over horizons; control: MAE over the 40 s, in points).
Usage: python model_insights.py --features FEATURE_DIR --out ../results/model_insights.json
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score, log_loss

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent / 'submission'))
import models as M  # noqa: E402
from train import load_tables, rows  # noqa: E402

GROUPS = {
    'Control now and its trend': lambda n: n.startswith('c_') and not n.startswith('c_ext') or n in ('r_c', 'r_c_d1', 'r_c_d2', 'r_c_d5', 'r_c_m30', 'r_c_all'),
    'Players carried 1–4 s forward': lambda n: n.startswith('c_ext') or n.startswith('r_c_ext'),
    'Possession state and history': lambda n: n in ('poss_home', 'spell', 'possh_all', 'sw_rate_all') or n.startswith('sw') or n.startswith('possh') or n.startswith('r_poss'),
    'Ball position and speed': lambda n: n in ('bx', 'by', 'bvx', 'bspeed', 'bvx1', 'bx_att', 'bvx_att', 'bdist_goal_att', 'b_in_box_att', 'b_out', 'b_corner_zone', 'r_by'),
    'Pressure around the ball': lambda n: any(k in n for k in ('near_ball', '_in5', '_in10', 'near_diff', 'in10_diff')),
    'Team shape and movement': lambda n: any(n.endswith(k) for k in ('_cx', '_spread', '_vx', '_speed', '_line')) or n in ('h_n', 'a_n'),
    'Effort (load)': lambda n: n in M.EFFORT,
    'Events and set pieces': lambda n: n.startswith('ts_') or n.startswith('n_'),
    'Clock and ball-in-play': lambda n: n in ('time', 'hist_s', 'active', 'active5', 'active30', 'state_dur'),
}


def group_of(n):
    for g, f in GROUPS.items():
        if f(n):
            return g
    return 'other'


def main(a):
    tabs, names = load_tables(a.features)
    rng = np.random.default_rng(0)
    imp_p = {g: [] for g in GROUPS}; imp_c = {g: [] for g in GROUPS}
    P_all, S_all = [], []
    hidx = (M.HZ_P * 25).astype(int) - 1
    cidx = np.arange(1000)
    for te in sorted(tabs):
        train = {m: tabs[m] for m in tabs if m != te}
        X = rows(train, 'X', 't12').astype(float); poss = rows(train, 'poss', 't12').astype(int); ctrl = rows(train, 'ctrl', 't12').astype(float)
        T = tabs[te]; g = T['grid']; Xte = T['X'][g].astype(float); yp = T['poss'][g].astype(int); yc = T['ctrl'][g].astype(float)
        same, _, fp = M.fit_possession(X, poss, names); ip = [names.index(f) for f in fp]
        cm, fc = M.fit_control(X, ctrl, names); ic = [names.index(f) for f in fc]
        cur = np.where(Xte[:, names.index('poss_home')] > 0.5, 1, 2)
        S = (yp[:, hidx] == cur[:, None]).astype(int)

        def p_same(Xm):
            return same.predict_proba(M.stack(Xm[:, ip], M.HZ_P))[:, 1].reshape(len(Xm), len(M.HZ_P))

        def ctrl_pred(Xm):
            d = cm.predict(M.stack(Xm[:, ic], M.HZ_C)).reshape(len(Xm), len(M.HZ_C)); c0 = Xm[:, names.index('c_now')]
            return np.clip(np.stack([c + np.interp(M.T_FR, np.r_[0, M.HZ_C], np.r_[0, dd]) for c, dd in zip(c0, d)]), 0, 1)

        base_p = p_same(Xte); base_ll = log_loss(S.ravel(), base_p.ravel())
        base_c = 100 * np.abs(ctrl_pred(Xte) - yc).mean()
        P_all.append(base_p); S_all.append(S)
        for gname in GROUPS:
            cols = [names.index(n) for n in names if group_of(n) == gname]
            Xp = Xte.copy(); perm = rng.permutation(len(Xte)); Xp[:, cols] = Xte[perm][:, cols]
            imp_p[gname].append(log_loss(S.ravel(), p_same(Xp).ravel()) - base_ll)
            imp_c[gname].append(100 * np.abs(ctrl_pred(Xp) - yc).mean() - base_c)
        print(te, 'done', flush=True)
    P = np.concatenate(P_all); S = np.concatenate(S_all)
    auc = {f'{int(h)}': round(float(roc_auc_score(S[:, k], P[:, k])), 3) for k, h in enumerate(M.HZ_P)}
    calib = {}
    for h in (5, 10, 20):
        k = int(np.where(M.HZ_P == h)[0][0]) if h in M.HZ_P else int(np.argmin(np.abs(M.HZ_P - h)))
        bins = np.quantile(P[:, k], np.linspace(0, 1, 6)); idx = np.clip(np.digitize(P[:, k], bins[1:-1]), 0, 4)
        calib[str(h)] = [{'predicted': round(float(P[idx == b, k].mean()), 3), 'observed': round(float(S[idx == b, k].mean()), 3), 'n': int((idx == b).sum())} for b in range(5)]
    res = {'possession_auc_by_horizon_s': auc, 'possession_calibration_quintiles': calib,
           'permutation_importance': {
               'possession_logloss_increase': {g: round(float(np.mean(v)), 4) for g, v in imp_p.items()},
               'control_mae_increase_points': {g: round(float(np.mean(v)), 3) for g, v in imp_c.items()}},
           'group_sizes': {g: sum(group_of(n) == g for n in names) for g in GROUPS}}
    Path(a.out).write_text(json.dumps(res, indent=2)); print(json.dumps(res, indent=1))


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('--features', required=True); p.add_argument('--out', required=True)
    main(p.parse_args())
