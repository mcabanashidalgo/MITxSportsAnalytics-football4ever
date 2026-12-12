"""Football 4Ever - final project helper library (NumPy only).

Everything the three models need at prediction time:
  * read_tracking(): turns the Codabench tracking dictionary into plain arrays, tolerant of
    missing keys, NaN players, 0 = unassignable possession and either coordinate origin;
  * features(): one feature vector describing the game state at the cutoff, built only from
    frames and events available up to the cutoff (the same function builds the training data);
  * voronoi_home(): home share of the pitch (nearest-player cells, goalkeepers included);
  * Forest: prediction for gradient-boosted trees exported from scikit-learn into .npz arrays;
  * possession_from_features() / control_from_features(): the forecast rules, shared by the
    submitted models and by the leave-one-match-out evaluation, so both run identical code.
"""
import json
import warnings
import numpy as np

FPS = 25
PITCH_X, PITCH_Y = 105.0, 68.0

# --------------------------------------------------------------------------------------------
# reading the tracking dictionary
# --------------------------------------------------------------------------------------------

def _get(tr, *names, default=None):
    for n in names:
        if n in tr and tr[n] is not None:
            return tr[n]
    return default


def _xy(arr, T):
    """Return a (T, P, 2) float array (P may be 0)."""
    if arr is None:
        return np.zeros((T, 0, 2), np.float32)
    a = np.asarray(arr, dtype=np.float32)
    if a.ndim == 2 and a.shape[-1] == 2:          # a single player
        a = a[:, None, :]
    if a.ndim == 3 and a.shape[-1] != 2 and a.shape[1] == 2:   # (T, 2, P)
        a = np.transpose(a, (0, 2, 1))
    return a


def read_tracking(tr):
    """Plain arrays from the tracking dictionary. Coordinates are shifted so that the pitch centre is (0, 0)."""
    ball = np.asarray(_get(tr, 'ball', 'ball_xy'), dtype=np.float32)
    if ball.ndim == 1:
        ball = ball[None, :]
    ball = ball[:, :2]
    T = ball.shape[0]
    home = _xy(_get(tr, 'home', 'home_xy', 'home_positions'), T)
    away = _xy(_get(tr, 'away', 'away_xy', 'away_positions'), T)
    ha = _get(tr, 'home_away')
    if ha is not None and home.shape[1] == 0 and away.shape[1] == 0:
        ha = np.asarray(ha, dtype=np.float32)
        if ha.ndim == 4:                         # (T, 2, P, 2)
            home, away = ha[:, 0], ha[:, 1]
    pb = _get(tr, 'pitch_bounds')
    if pb is not None and len(np.ravel(pb)) >= 4:
        xmin, xmax, ymin, ymax = [float(v) for v in np.ravel(pb)[:4]]
    else:
        allx = np.concatenate([home[..., 0].ravel(), away[..., 0].ravel(), ball[:, 0]])
        xmin, xmax = (0.0, PITCH_X) if (not np.isfinite(allx).any() or np.nanmin(allx) > -5) else (-PITCH_X / 2, PITCH_X / 2)
        ymin, ymax = (0.0, PITCH_Y) if xmin == 0.0 else (-PITCH_Y / 2, PITCH_Y / 2)
    cx, cy = (xmin + xmax) / 2, (ymin + ymax) / 2
    shift = np.array([cx, cy], np.float32)
    home = home - shift; away = away - shift; ball = ball - shift
    lx, ly = (xmax - xmin) / 2, (ymax - ymin) / 2
    poss = _get(tr, 'possession', 'ball_possession')
    poss = np.zeros(T, np.int8) if poss is None else np.asarray(poss).astype(float).reshape(T, -1)[:, 0]
    poss = np.nan_to_num(poss, nan=0).astype(np.int8)
    act = _get(tr, 'active', 'ball_active', 'ball_status')
    act = np.ones(T, bool) if act is None else (np.nan_to_num(np.asarray(act, dtype=float).reshape(T, -1)[:, 0]) > 0)
    ctrl = _get(tr, 'control', 'voronoi')
    if ctrl is not None:
        c = np.asarray(ctrl, dtype=np.float64)
        ctrl = c[:, 0] if c.ndim == 2 else c.reshape(T)
        if np.isfinite(ctrl).any() and np.nanmax(ctrl) > 1.5:   # given in percent
            ctrl = ctrl / 100.0
    tm = _get(tr, 'time')
    tm = np.arange(T) / FPS if tm is None else np.asarray(tm, dtype=np.float64).reshape(T)
    fr = float(np.ravel(_get(tr, 'framerate', default=FPS))[0])
    cut = _get(tr, 'cutoff_time')
    cut = float(tm[-1]) if cut is None else float(np.ravel(cut)[0])
    ev_t = _get(tr, 'event_time')
    ev_av = _get(tr, 'event_available_time')
    ev_ty = _get(tr, 'event_type')
    ev_at = _get(tr, 'event_attributes')
    if ev_t is None or ev_ty is None:
        ev_t, ev_ty, ev_at = np.zeros(0), np.array([], dtype=object), np.array([], dtype=object)
    ev_t = np.asarray(ev_t, dtype=np.float64).ravel()
    ev_ty = np.array([str(x) for x in np.ravel(ev_ty)], dtype=object)
    ev_at = np.array([str(x) for x in np.ravel(ev_at)], dtype=object) if ev_at is not None else np.array([''] * len(ev_t), dtype=object)
    if ev_av is not None:
        ev_av = np.asarray(ev_av, dtype=np.float64).ravel()
        keep = np.isfinite(ev_av) & (ev_av <= cut + 1e-6)
    else:
        keep = ev_t <= cut + 1e-6
    keep &= np.isfinite(ev_t)
    kin = {}
    for side in ('home', 'away'):
        for key in ('effort40', 'acceleration', 'speed'):
            v = _get(tr, f'{side}_{key}')
            kin[f'{side}_{key}'] = None if v is None else np.asarray(v, dtype=np.float64)
    return dict(T=T, home=home, away=away, ball=ball, poss=poss, active=act, ctrl=ctrl, time=tm, fps=fr, kin=kin,
                cutoff=cut, lx=lx, ly=ly, home_ids=_get(tr, 'home_ids'), away_ids=_get(tr, 'away_ids'),
                ev_t=ev_t[keep], ev_type=ev_ty[keep], ev_attr=ev_at[keep] if len(ev_at) == len(keep) else ev_at[:0])


# --------------------------------------------------------------------------------------------
# geometry
# --------------------------------------------------------------------------------------------

_GRID = {}


def _grid(lx, ly, step):
    key = (round(lx, 2), round(ly, 2), step)
    if key not in _GRID:
        xs = -lx + step / 2 + np.arange(int(round(2 * lx / step))) * step
        ys = -ly + step / 2 + np.arange(int(round(2 * ly / step))) * step
        gx, gy = np.meshgrid(xs, ys)
        _GRID[key] = np.stack([gx.ravel(), gy.ravel()], 1).astype(np.float32)
    return _GRID[key]


def voronoi_home(home_xy, away_xy, lx=52.5, ly=34.0, step=1.0):
    """Home share of nearest-player cells on the pitch. home_xy (Ph, 2), away_xy (Pa, 2); NaN players ignored."""
    h = home_xy[np.isfinite(home_xy).all(1)]
    a = away_xy[np.isfinite(away_xy).all(1)]
    if len(h) == 0 or len(a) == 0:
        return np.nan
    g = _grid(lx, ly, step)
    dh = ((g[:, None, :] - h[None]) ** 2).sum(-1).min(1)
    da = ((g[:, None, :] - a[None]) ** 2).sum(-1).min(1)
    return float(np.mean(dh < da) + 0.5 * np.mean(dh == da))


def home_direction(R):
    """+1 if the home team attacks towards +x in this half, -1 otherwise (from goalkeeper-like positions)."""
    def defended_side(P):
        if P.shape[1] == 0:
            return 0.0
        with np.errstate(all='ignore'), warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)   # players absent for the whole window give all-NaN columns
            med = np.nanmedian(P[..., 0], axis=0)          # per-player median x
        med = med[np.isfinite(med)]
        if len(med) == 0:
            return 0.0
        k = np.argmax(np.abs(med))
        return np.sign(med[k]) if abs(med[k]) > 25 else 0.0
    T = R['T']; sl = slice(max(0, T - 30 * FPS), T)       # last 30 s
    sh = defended_side(R['home'][sl]); sa = defended_side(R['away'][sl])
    if sh != 0 and sh != sa:
        return -sh
    if sa != 0 and sh == 0:
        return sa
    with np.errstate(all='ignore'):
        dx = np.nanmean(R['home'][sl, :, 0]) - np.nanmean(R['away'][sl, :, 0])
    return -1.0 if dx > 0 else 1.0


# --------------------------------------------------------------------------------------------
# features
# --------------------------------------------------------------------------------------------

EV_KINDS = ['shot', 'foul', 'corner', 'freekick', 'throwin', 'goalkick', 'kickoff', 'penalty', 'offside', 'card', 'tackl', 'play']


def _ev_kind(t):
    t = t.lower()
    if 'shot' in t: return 'shot'
    if 'foul' in t: return 'foul'
    if 'corner' in t: return 'corner'
    if 'freekick' in t or 'free_kick' in t or 'free kick' in t: return 'freekick'
    if 'throw' in t: return 'throwin'
    if 'goalkick' in t or 'goal_kick' in t or 'goal kick' in t: return 'goalkick'
    if 'kickoff' in t or 'kick_off' in t: return 'kickoff'
    if 'penalty' in t and 'not' not in t: return 'penalty'
    if 'offside' in t: return 'offside'
    if 'caution' in t or 'sendingoff' in t or 'card' in t: return 'card'
    if 'tackl' in t: return 'tackl'
    if t == 'play' or 'pass' in t or 'cross' in t: return 'play'
    return 'other'


def _fill_poss(p):
    """Carry the last known team (1/2) over 0 = unassignable frames."""
    p = p.astype(np.int8).copy()
    idx = np.where(p > 0, np.arange(len(p)), -1)
    np.maximum.accumulate(idx, out=idx)
    ok = idx >= 0
    p[ok] = p[idx[ok]]
    if not ok.all():
        first = p[ok][0] if ok.any() else 1
        p[~ok] = first
    return p


def _vel(P, k, lag):
    """Displacement-based velocity (m/s) at frame k over `lag` frames for (T, P, 2) arrays."""
    j = max(0, k - lag)
    if j == k:
        return np.zeros(P.shape[1:], np.float32)
    return (P[k] - P[j]) / ((k - j) / FPS)


def features(R, ctrl_hist=None):
    """Feature vector at the last frame of R (dict from read_tracking). Returns (names, values)."""
    T = R['T']; k = T - 1; d = home_direction(R)
    lx, ly = R['lx'], R['ly']
    home, away, ball = R['home'], R['away'], R['ball']
    act = R['active']; poss = _fill_poss(R['poss'])
    f = {}
    f['time'] = R['cutoff']
    f['hist_s'] = T / FPS
    f['active'] = float(act[k])
    f['active5'] = float(act[max(0, T - 5 * FPS):].mean())
    f['active30'] = float(act[max(0, T - 30 * FPS):].mean())
    chg = np.where(act[1:] != act[:-1])[0]
    f['state_dur'] = min(120.0, (k - (chg[-1] + 1)) / FPS) if len(chg) else min(120.0, T / FPS)
    # possession (home = 1)
    ph = (poss == 1).astype(np.float32)
    f['poss_home'] = float(ph[k])
    sw = np.where(poss[1:] != poss[:-1])[0]
    f['spell'] = min(120.0, (k - (sw[-1] + 1)) / FPS) if len(sw) else min(120.0, T / FPS)
    for s in (5, 10, 30, 60, 120):
        f[f'sw{s}'] = float(np.sum(sw >= T - s * FPS - 1))
    f['possh30'] = float(ph[max(0, T - 30 * FPS):].mean())
    f['possh120'] = float(ph[max(0, T - 120 * FPS):].mean())
    f['possh_all'] = float(ph.mean())
    f['sw_rate_all'] = len(sw) / max(T / FPS / 60, 1.0)      # changes per minute so far
    # ball, in the home attacking frame (+x = towards the goal home attacks)
    b = ball[k] * np.array([d, 1.0], np.float32)
    bv = _vel(ball, k, 5) * np.array([d, 1.0], np.float32)
    bv1 = _vel(ball, k, 25) * np.array([d, 1.0], np.float32)
    f['bx'] = float(b[0]); f['by'] = float(abs(b[1]))
    f['bvx'] = float(bv[0]); f['bspeed'] = float(np.hypot(*bv)); f['bvx1'] = float(bv1[0])
    sgn = 1.0 if ph[k] == 1 else -1.0                         # attacking frame of the team in possession
    f['bx_att'] = float(b[0] * sgn); f['bvx_att'] = float(bv[0] * sgn)
    f['bdist_goal_att'] = float(np.hypot(lx - b[0] * sgn, b[1]))
    f['b_in_box_att'] = float((b[0] * sgn > lx - 16.5) and abs(b[1]) < 20.16)
    f['b_out'] = float(abs(ball[k, 0]) > lx + 0.5 or abs(ball[k, 1]) > ly + 0.5)
    f['b_corner_zone'] = float((abs(b[0]) > lx - 3) and abs(b[1]) > ly - 3)
    # players
    H = home[k] * np.array([d, 1.0], np.float32); A = away[k] * np.array([d, 1.0], np.float32)
    Hv = _vel(home, k, 10) * np.array([d, 1.0], np.float32); Av = _vel(away, k, 10) * np.array([d, 1.0], np.float32)
    with np.errstate(all='ignore'):
        for nm, P, V in (('h', H, Hv), ('a', A, Av)):
            ok = np.isfinite(P).all(1)
            Pp = P[ok]; Vp = V[ok & np.isfinite(V).all(1)]
            f[f'{nm}_n'] = float(ok.sum())
            f[f'{nm}_cx'] = float(np.mean(Pp[:, 0])) if len(Pp) else 0.0
            f[f'{nm}_spread'] = float(np.std(Pp[:, 0]) + np.std(Pp[:, 1])) if len(Pp) else 0.0
            f[f'{nm}_vx'] = float(np.mean(Vp[:, 0])) if len(Vp) else 0.0
            f[f'{nm}_speed'] = float(np.mean(np.hypot(Vp[:, 0], Vp[:, 1]))) if len(Vp) else 0.0
            dist = np.hypot(Pp[:, 0] - b[0], Pp[:, 1] - b[1]) if len(Pp) else np.array([99.0])
            f[f'{nm}_near_ball'] = float(np.min(dist))
            f[f'{nm}_in10'] = float(np.sum(dist < 10)); f[f'{nm}_in5'] = float(np.sum(dist < 5))
            xs = np.sort(Pp[:, 0]) if len(Pp) else np.array([0.0, 0.0])
            # second-deepest player towards own goal (home defends -x, away defends +x in this frame)
            f[f'{nm}_line'] = float(xs[1] if nm == 'h' and len(xs) > 1 else (xs[-2] if len(xs) > 1 else 0.0))
    f['near_diff'] = f['h_near_ball'] - f['a_near_ball']
    f['in10_diff'] = f['h_in10'] - f['a_in10']
    # control history (home Voronoi share)
    c = R['ctrl'] if R['ctrl'] is not None else ctrl_hist
    if c is None:
        c = np.full(T, np.nan)
        for j in range(max(0, T - 30 * FPS), T, 5):
            c[j] = voronoi_home(home[j], away[j], lx, ly, 2.0)
    c = np.asarray(c, dtype=np.float64)
    def cm(s):
        w = c[max(0, T - s * FPS):]
        w = w[np.isfinite(w)]
        return float(w.mean()) if len(w) else np.nan
    cnow = c[k] if np.isfinite(c[k]) else cm(2)
    f['c_now'] = cnow
    for s in (1, 5, 15, 30, 60, 120, 300):
        f[f'c_m{s}'] = cm(s)
    ca = c[np.isfinite(c)]
    f['c_all'] = float(ca.mean()) if len(ca) else np.nan
    f['c_sd60'] = float(np.nanstd(c[max(0, T - 60 * FPS):])) if np.isfinite(c[max(0, T - 60 * FPS):]).any() else np.nan
    for s in (1, 2, 5, 10):
        j = max(0, T - 1 - s * FPS)
        f[f'c_d{s}'] = cnow - c[j] if np.isfinite(c[j]) else 0.0
    # extrapolated Voronoi: players move on with their current velocity for tau seconds
    hv = _vel(home, k, 10); av = _vel(away, k, 10)
    for tau in (1.0, 2.0, 4.0):
        hp = home[k] + np.nan_to_num(hv) * tau; ap = away[k] + np.nan_to_num(av) * tau
        hp = np.clip(hp, [-lx, -ly], [lx, ly]); ap = np.clip(ap, [-lx, -ly], [lx, ly])
        hp[~np.isfinite(home[k]).all(1)] = np.nan; ap[~np.isfinite(away[k]).all(1)] = np.nan
        f[f'c_ext{int(tau)}'] = voronoi_home(hp, ap, lx, ly, 1.0)
        f[f'c_ext{int(tau)}_d'] = f[f'c_ext{int(tau)}'] - voronoi_home(home[k], away[k], lx, ly, 1.0)
    # the same state seen from the team in possession (+x = the way it attacks)
    hp_ = ph[k] == 1
    f['r_c'] = cnow if hp_ else 1 - cnow
    for nm in ('c_d1', 'c_d2', 'c_d5', 'c_ext1_d', 'c_ext2_d', 'c_ext4_d'):
        f['r_' + nm] = f[nm] * sgn
    f['r_c_m30'] = f['c_m30'] if hp_ else 1 - f['c_m30']
    own, opp = ('h', 'a') if hp_ else ('a', 'h')
    for nm in ('near_ball', 'in5', 'in10', 'speed', 'spread'):
        f['r_own_' + nm] = f[f'{own}_{nm}']; f['r_opp_' + nm] = f[f'{opp}_{nm}']
    for nm in ('cx', 'vx', 'line'):
        f['r_own_' + nm] = f[f'{own}_{nm}'] * sgn; f['r_opp_' + nm] = f[f'{opp}_{nm}'] * sgn
    f['r_near_diff'] = f['r_own_near_ball'] - f['r_opp_near_ball']
    f['r_poss30'] = f['possh30'] if hp_ else 1 - f['possh30']
    f['r_poss120'] = f['possh120'] if hp_ else 1 - f['possh120']
    f['r_by'] = f['by']
    f['r_poss_all'] = f['possh_all'] if hp_ else 1 - f['possh_all']
    f['r_c_all'] = f['c_all'] if hp_ else 1 - f['c_all']
    # physical effort (acceleration-based load) supplied with the tracking: team means at the cutoff
    kin = R.get('kin', {})
    with np.errstate(all='ignore'):
        for side, nm in (('home', 'h'), ('away', 'a')):
            e40 = kin.get(f'{side}_effort40'); acc = kin.get(f'{side}_acceleration'); spd = kin.get(f'{side}_speed')
            f[f'{nm}_eff40'] = float(np.nanmean(e40[-1])) if e40 is not None and e40.ndim == 2 and np.isfinite(e40[-1]).any() else np.nan
            if acc is not None and acc.ndim == 2:
                w = np.abs(acc[-10 * FPS:]); f[f'{nm}_acc10'] = float(np.nanmean(w)) if np.isfinite(w).any() else np.nan
            else:
                f[f'{nm}_acc10'] = np.nan
            if spd is not None and spd.ndim == 2:
                w = spd[-5 * FPS:]; f[f'{nm}_spd5'] = float(np.nanmean(w)) if np.isfinite(w).any() else np.nan
            else:
                f[f'{nm}_spd5'] = np.nan
    f['eff40_diff'] = f['h_eff40'] - f['a_eff40']; f['acc10_diff'] = f['h_acc10'] - f['a_acc10']
    f['r_eff40_diff'] = f['eff40_diff'] * (1 if hp_ else -1); f['r_acc10_diff'] = f['acc10_diff'] * (1 if hp_ else -1)
    # events available up to the cutoff
    cut = R['cutoff']; kinds = np.array([_ev_kind(t) for t in R['ev_type']], dtype=object)
    et = R['ev_t']
    for kd in ('shot', 'foul', 'corner', 'freekick', 'throwin', 'goalkick', 'kickoff', 'penalty', 'offside', 'card'):
        m = kinds == kd
        f[f'ts_{kd}'] = min(600.0, cut - et[m].max()) if m.any() else 600.0
    m_any = np.isin(kinds, ['shot', 'foul', 'corner', 'freekick', 'throwin', 'goalkick', 'kickoff', 'penalty', 'offside', 'card', 'tackl', 'play'])
    f['ts_any'] = min(600.0, cut - et[m_any].max()) if m_any.any() else 600.0
    for kd in ('shot', 'foul', 'corner'):
        m = kinds == kd
        f[f'n_{kd}_300'] = float(np.sum(m & (et > cut - 300)))
        f[f'n_{kd}_all'] = float(np.sum(m)) / max(cut / 600.0, 1.0)
    f['n_tackl_60'] = float(np.sum((kinds == 'tackl') & (et > cut - 60)))
    f['n_ev_30'] = float(np.sum(m_any & (et > cut - 30)))
    names = list(f.keys())
    return names, np.array([f[n] for n in names], dtype=np.float64)


# --------------------------------------------------------------------------------------------
# gradient-boosted trees exported from scikit-learn
# --------------------------------------------------------------------------------------------

class Forest:
    """Sum of regression trees stored as flat arrays (exported from HistGradientBoosting)."""

    def __init__(self, z, prefix):
        self.feat = z[prefix + 'feat']; self.thr = z[prefix + 'thr']; self.left = z[prefix + 'left']
        self.right = z[prefix + 'right']; self.leaf = z[prefix + 'leaf']; self.val = z[prefix + 'val']
        self.mleft = z[prefix + 'mleft']; self.root = z[prefix + 'root']; self.base = float(z[prefix + 'base'])
        self.depth = int(z[prefix + 'depth'])

    def raw(self, X):
        X = np.asarray(X, dtype=np.float64)
        n = X.shape[0]; out = np.full(n, self.base)
        node = np.repeat(self.root[None, :], n, 0)          # (n, trees)
        rows = np.arange(n)[:, None]
        for _ in range(self.depth + 1):
            lf = self.leaf[node]
            if lf.all():
                break
            fv = X[rows, self.feat[node]]
            go_left = np.where(np.isnan(fv), self.mleft[node], fv <= self.thr[node])
            nxt = np.where(go_left, self.left[node], self.right[node])
            node = np.where(lf, node, nxt)
        return out + self.val[node].sum(1)


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))


# --------------------------------------------------------------------------------------------
# possession decoding: frame labels with a chosen number of switches
# --------------------------------------------------------------------------------------------

def decode_possession(p_home, n_target):
    """Labels (1 home / 2 away) for the forecast frames with exactly n_target label changes.

    Start from the most likely team in each frame. Too many changes: merge the shortest inner run (two changes
    fewer), and with a single change left keep the first team throughout; this falls back on "the team on the
    ball keeps it" where the called changes are least certain. Too few: add one change
    at an end of the window if the count must become odd, then one-frame blips (two changes each) where the
    other team is most likely. A blip costs at most one frame out of 1,000, so the change count can follow
    its own model at almost no cost in F1."""
    p_home = np.asarray(p_home, dtype=float)
    lab = np.where(p_home >= 0.5, 1, 2).astype(np.int64)
    n = len(lab)
    n_target = int(max(0, min(n_target, n - 1)))

    def change_points(l):
        return np.where(l[1:] != l[:-1])[0] + 1

    ch = change_points(lab)
    while len(ch) > n_target:
        bounds = np.r_[0, ch, n]
        if len(ch) >= 2:                                     # merge the shortest inner run (two changes fewer)
            k = int(np.argmin(np.diff(bounds)[1:-1])) + 1
            lab[bounds[k]:bounds[k + 1]] = 3 - lab[bounds[k]]
        else:                                                # a single change left: keep the first team throughout
            lab[bounds[1]:] = lab[0]
        ch = change_points(lab)
    need = n_target - len(ch)
    if need > 0:
        used = np.zeros(n, bool)
        if need % 2 == 1:                                    # one change at an end of the window
            if lab[-1] == lab[-2]:
                lab[-1] = 3 - lab[-1]; used[-2:] = True; need -= 1
            elif lab[0] == lab[1]:
                lab[0] = 3 - lab[0]; used[:2] = True; need -= 1
            else:                                            # both end runs are one frame long: merge one
                lab[-1] = lab[-2]; need += 1                 # (one change fewer), then add blips
        other = np.where(lab == 1, 1 - p_home, p_home)
        for j in np.argsort(-other[1:-1], kind='stable') + 1:   # interior frames, other team most likely first
            if need <= 0:
                break
            if used[j - 1] or used[j] or used[j + 1] or lab[j - 1] != lab[j] or lab[j + 1] != lab[j]:
                continue
            lab[j] = 3 - lab[j]; used[j - 1:j + 2] = True; need -= 2
    return lab


# --------------------------------------------------------------------------------------------
# forecast rules (used by the submitted models and by pipeline/evaluate_lomo.py)
# --------------------------------------------------------------------------------------------

T_FR = np.arange(1, 1001) / FPS


def possession_from_features(x, names, same_forest, count_forest, horizons, ramp, feat_names, count_prior=2.0, count_shrink=0.25):
    """Labels (1000,) from one feature vector. P(team on the ball keeps it) is predicted at each horizon,
    interpolated per frame and biased towards "same team" by ramp * t / 40 (the long-range signal is weak);
    the number of label changes is then set to the predicted median number of possession changes, shrunk a
    quarter of the way towards the typical count of the training windows (the change rate differs between matches)."""
    xf = np.array([x[names.index(n)] if n in names else np.nan for n in feat_names])
    cur = 1 if x[names.index('poss_home')] > 0.5 else 2
    X = np.column_stack([np.repeat(xf[None], len(horizons), 0), horizons])
    p_same = sigmoid(same_forest.raw(X))
    ps = np.clip(np.interp(T_FR, np.r_[0.0, horizons], np.r_[1.0, p_same]) + ramp * T_FR / 40.0, 0.0, 1.0)
    p_home = ps if cur == 1 else 1.0 - ps
    n_model = float(count_forest.raw(xf[None])[0])
    n_target = int(max(0, np.round((1 - count_shrink) * n_model + count_shrink * count_prior)))
    return decode_possession(p_home, n_target)


def control_from_features(x, names, forest, horizons, feat_names, shrink=None, shrink_knots=None, pull=None):
    """Home share (1000,) from one feature vector: current share plus the predicted change at each horizon.
    forest may be one Forest or a list of them, whose predicted changes are averaged. If shrink is given,
    the change at frame f is multiplied by np.interp(f, shrink_knots, shrink); if pull is given, the forecast is
    then moved a fraction np.interp(f, shrink_knots, pull) towards an even split (both fitted leave-one-match-out)."""
    xf = np.array([x[names.index(n)] if n in names else np.nan for n in feat_names])
    c0 = x[names.index('c_now')]
    X = np.column_stack([np.repeat(xf[None], len(horizons), 0), horizons])
    forests = forest if isinstance(forest, (list, tuple)) else [forest]
    d = np.mean([f.raw(X) for f in forests], axis=0)
    delta = np.interp(T_FR, np.r_[0.0, horizons], np.r_[0.0, d])
    f = np.arange(len(T_FR))
    if shrink is not None:
        delta = delta * np.interp(f, shrink_knots, shrink)
    c = c0 + delta
    if pull is not None:
        a = np.interp(f, shrink_knots, pull)
        c = (1.0 - a) * c + a * 0.5
    return np.clip(c, 0.0, 1.0)


# --------------------------------------------------------------------------------------------
# Task 3: game-state probabilities for a shot / a foul in the next 30 s
# --------------------------------------------------------------------------------------------

BOX_X, BOX_Y = 36.0, 20.16          # penalty area: 16.5 m deep (52.5 - 16.5), 40.32 m wide


def event_decision(p, yes_above=0.5):
    """Points-optimal call for one event: +3 right, -1 wrong, 0 abstain. "yes" earns 4p - 1 on average,
    "no" 3 - 4p and abstaining 0, so "yes" iff p > 0.5, otherwise "no" (abstaining is never best)."""
    return 1 if p > yes_above else 0


# --------------------------------------------------------------------------------------------
# Event forecasts (shot / foul / corner): ball + space features in the spirit of Team Tech 2
# --------------------------------------------------------------------------------------------

EVENT_FEATURES = [
    'ball_x_att', 'ball_y_abs', 'ball_dist_goal', 'goal_angle', 'ball_speed', 'ball_vx_att', 'ball_in_box',
    'att_in_box', 'def_in_box', 'att_final_third', 'def_goal_side', 'opp_nearest', 'opp_5m', 'own_10m',
    'space_final_third', 'space_box', 'def_line_x_att', 'att_spread', 'carrier_vx_att', 'front_runner_vx_att',
    'spell_s', 'poss_spell_s', 'since_corner', 'since_shot', 'tackle_2s', 'braking', 'mean_speed']
_GX, _GY = np.meshgrid(np.arange(18.75, 52.5, 2.5), np.arange(-32.75, 34.0, 2.5))
_FT_GRID = np.c_[_GX.ravel(), _GY.ravel()]                                    # attacking final third, 2.5 m grid
_FT_IN_BOX = (_FT_GRID[:, 0] > BOX_X) & (np.abs(_FT_GRID[:, 1]) < BOX_Y)


def _upto(R, c):
    """The history a model would be given at frame c (views, no copies): frames 0..c, events available by then."""
    t = float(R['time'][c])
    av = R.get('ev_av', R['ev_t'])
    keep = av <= t + 1e-6
    return dict(T=c + 1, home=R['home'][:c + 1], away=R['away'][:c + 1], ball=R['ball'][:c + 1], poss=R['poss'][:c + 1],
                active=R['active'][:c + 1], time=R['time'][:c + 1], cutoff=t, ev_t=R['ev_t'][keep], ev_type=R['ev_type'][keep])


def event_features(R, c=None):
    """27 ball + space features at frame c (default: the cutoff), from the team on the ball's point of view (it attacks +x).

    Uses only frames up to c and events available by then, so training on a full half and serving on the Codabench
    prefix give identical numbers (tested)."""
    c = R['T'] - 1 if c is None else int(c)
    H = _upto(R, c)
    poss = _fill_poss(H['poss']); p = int(poss[-1]) if poss[-1] in (1, 2) else 1
    s = home_direction(H) * (1.0 if p == 1 else -1.0)
    flip = np.array([s, s], np.float64)
    own = (H['home'] if p == 1 else H['away']).astype(np.float64) * flip
    opp = (H['away'] if p == 1 else H['home']).astype(np.float64) * flip
    ball = H['ball'].astype(np.float64) * flip
    b = ball[-1]
    f = {}
    f['ball_x_att'], f['ball_y_abs'] = b[0], abs(b[1])
    f['ball_dist_goal'] = float(np.hypot(52.5 - b[0], b[1]))
    a1 = np.arctan2(3.66 - b[1], 52.5 - b[0]); a2 = np.arctan2(-3.66 - b[1], 52.5 - b[0])
    f['goal_angle'] = float(abs(a1 - a2))
    k5 = max(0, len(ball) - 6)
    v = (b - ball[k5]) / max((len(ball) - 1 - k5) / FPS, 1e-6)
    f['ball_speed'], f['ball_vx_att'] = float(np.hypot(*v)), float(v[0])
    f['ball_in_box'] = float(b[0] > BOX_X and abs(b[1]) < BOX_Y)
    o, q = own[-1], opp[-1]
    with np.errstate(invalid='ignore'):
        inbox = lambda P: int(np.nansum((P[:, 0] > BOX_X) & (np.abs(P[:, 1]) < BOX_Y)))
        f['att_in_box'], f['def_in_box'] = inbox(o), inbox(q)
        f['att_final_third'] = int(np.nansum(o[:, 0] > 52.5 / 3))
        f['def_goal_side'] = int(np.nansum(q[:, 0] > b[0]))
        dq = np.hypot(*(q - b).T); do = np.hypot(*(o - b).T)
        f['opp_nearest'] = float(np.nanmin(dq)) if np.isfinite(dq).any() else 30.0
        f['opp_5m'] = int(np.nansum(dq < 5)); f['own_10m'] = int(np.nansum(do < 10))
    po, pq = o[np.isfinite(o).all(1)], q[np.isfinite(q).all(1)]
    if len(po) and len(pq):
        d_own = np.min(np.hypot(_FT_GRID[:, None, 0] - po[None, :, 0], _FT_GRID[:, None, 1] - po[None, :, 1]), 1)
        d_opp = np.min(np.hypot(_FT_GRID[:, None, 0] - pq[None, :, 0], _FT_GRID[:, None, 1] - pq[None, :, 1]), 1)
        mine = d_own < d_opp
        f['space_final_third'] = float(mine.mean()); f['space_box'] = float(mine[_FT_IN_BOX].mean())
        out_q = pq[pq[:, 0] < np.max(pq[:, 0])] if len(pq) > 1 else pq          # drop the goalkeeper (deepest)
        f['def_line_x_att'] = float(np.max(out_q[:, 0]))
        f['att_spread'] = float(np.mean(np.hypot(*(po - po.mean(0)).T)))
    else:
        f['space_final_third'], f['space_box'], f['def_line_x_att'], f['att_spread'] = 0.3, 0.3, 35.0, 15.0
    k25 = max(0, len(own) - 26)
    dt = max((len(own) - 1 - k25) / FPS, 1e-6)
    with np.errstate(invalid='ignore'), warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        vel = (own[-1] - own[k25]) / dt
        ci = int(np.nanargmin(do)) if np.isfinite(do).any() else 0
        f['carrier_vx_att'] = float(np.nan_to_num(vel[ci, 0]))
        fi = int(np.nanargmax(o[:, 0])) if np.isfinite(o[:, 0]).any() else 0
        f['front_runner_vx_att'] = float(np.nan_to_num(vel[fi, 0]))
    act = H['active'].astype(bool); tm = H['time']
    dead = np.where(~act)[0]
    f['spell_s'] = min(float(tm[-1] - (tm[dead[-1]] if len(dead) else tm[0])), 300.0)
    ch = np.where(poss != p)[0]
    f['poss_spell_s'] = min(float(tm[-1] - (tm[ch[-1]] if len(ch) else tm[0])), 300.0)
    for key, typ in (('since_corner', 'CornerKick'), ('since_shot', 'ShotAtGoal')):
        e = H['ev_t'][H['ev_type'] == typ]
        f[key] = min(H['cutoff'] - float(e.max()), 60.0) if len(e) else 60.0
    tk = H['ev_t'][H['ev_type'] == 'TacklingGame']
    f['tackle_2s'] = float(len(tk) > 0 and H['cutoff'] - tk.max() < 2.0)
    allp = np.concatenate([H['home'], H['away']], axis=1).astype(np.float64)
    with np.errstate(invalid='ignore'), warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        now = np.nanmean(np.hypot(*(allp[-1] - allp[max(0, len(allp) - 6)]).T)) / 0.2
        before = np.nanmean(np.hypot(*(allp[max(0, len(allp) - 26)] - allp[max(0, len(allp) - 31)]).T)) / 0.2
    f['braking'] = float(np.isfinite(now) and np.isfinite(before) and before - now > 1.0)
    f['mean_speed'] = float(np.nan_to_num(now))
    return np.array([f[k] for k in EVENT_FEATURES], dtype=np.float64), p


def logistic_proba(x, w):
    """Penalised logistic regression stored as arrays: standardise, linear score, sigmoid."""
    z = (np.nan_to_num(x) - w['mean']) / w['scale']
    return float(1.0 / (1.0 + np.exp(-(z @ w['coef'] + w['intercept']))))
