from style import *

FI = R('football_insights.json'); EA = R('event_analysis.json')
SHOW = dict(match='J03WR9', half='firstHalf', idx=55519, win=1654, clock='37:01', home='Düsseldorf', away='Kaiserslautern')


def hero(w=3.3, h=2.25, name='hero.png', label=True):
    D = K.load(SHOW['match'], SHOW['half']); i = SHOW['idx']
    fig = plt.figure(figsize=(w, h)); ax = fig.add_axes([0.01, 0.01, 0.98, 0.98]); pitch(ax, fill=None)
    for poly, t in K.cells(D['home'][i], D['away'][i]):
        ax.add_patch(Polygon(poly, closed=True, fc=HOMECELL if t == 1 else AWAYCELL, ec=PANEL, lw=0.8, zorder=0.5))
    pitch(ax, fill=None, z=2)
    for arr, col in ((D['home'][i], HOME), (D['away'][i], AWAY)):
        a = arr[np.isfinite(arr).all(1)]
        ax.scatter(a[:, 0], a[:, 1], s=34, c=col, ec=PANEL, lw=0.8, zorder=4)
    b = D['ball'][i]; ax.scatter([b[0]], [b[1]], s=26, c='white', ec=PANEL, lw=0.8, zorder=5)
    save(fig, name)
    return float(D['control'][i, 0])


def turnover(w=5.0, h=1.85, name='turnover.png'):
    z = FI['turnover_within_5s_pct']; zones = ['own third', 'middle third', 'final third']; v = [z['by_zone'][k] for k in zones]
    fig = plt.figure(figsize=(w, h))
    ax = fig.add_axes([0.0, 0.08, 0.58, 0.84]); pitch(ax, fill=None, lw=0.9)
    xs = [-52.5, -17.5, 17.5, 52.5]
    for k in range(3):
        a = 0.18 + 0.75 * (v[k] - 15) / 40
        ax.add_patch(Rectangle((xs[k], -34), 35, 68, fc=HOME, alpha=a, ec='none', zorder=0))
        ax.text((xs[k] + xs[k + 1]) / 2, 4, f'{v[k]:.0f}%', ha='center', va='center', fontsize=17, fontfamily=HEAD, color=PT, zorder=6)
        ax.text((xs[k] + xs[k + 1]) / 2, -9, ['Own third', 'Middle', 'Final third'][k], ha='center', va='center', fontsize=8, color=PT, zorder=6)
    ax.annotate('', xy=(46, -29), xytext=(-46, -29), arrowprops=dict(arrowstyle='-|>', color=PS, lw=1), zorder=6)
    ax.text(0, -26.3, 'attack', ha='center', fontsize=7, color=PS, zorder=6)
    pitch(ax, fill=None, lw=0.9, z=3)
    # pressure
    bx = fig.add_axes([0.63, 0.1, 0.36, 0.8]); bx.set_xlim(0, 3); bx.set_ylim(0, 1); bx.axis('off')
    bx.text(0, 0.97, 'Opponents within 5 m', fontsize=8, color=PS, va='top')
    pv = z['by_opponents_within_5m']
    for k, (lab, val) in enumerate(zip(['0', '1', '2+'], [pv['0'], pv['1'], pv['2+']])):
        x = 0.5 + k
        bx.scatter([x], [0.64], s=150, c=AWAY, ec='none', zorder=3)
        for j in range(k):
            dx = (j - (k - 1) / 2) * 0.32
            bx.scatter([x + dx], [0.82], s=70, c=HOME, ec='none', zorder=3)
        bx.text(x, 0.3, f'{val:.0f}%', ha='center', fontsize=16, fontfamily=HEAD, color=PT)
        bx.text(x, 0.12, lab, ha='center', fontsize=8, color=PS)
    save(fig, name)


def regain(w=2.5, h=1.85, name='regain.png'):
    T = FI['transition']; s, v = np.array(T['seconds']), np.array(T['share_of_winning_team_pct'])
    fig = plt.figure(figsize=(w, h)); ax = fig.add_axes([0.17, 0.2, 0.74, 0.66]); clean(ax)
    ax.axhline(50, color=PM, lw=0.8, ls=(0, (3, 3))); ax.axvline(0, color=PLINE, lw=0.8)
    ax.plot(s, v, color=MODEL, lw=2.2)
    m = int(np.argmin(v)); ax.scatter([s[m]], [v[m]], s=22, c=MODEL, zorder=5)
    ax.text(s[m] + 0.6, v[m] - 1.2, f'{v[m]:.0f}%', color=PT, fontsize=9, fontweight='bold', va='top')
    c50 = s[np.where((v >= 50) & (s > 0))[0][0]]
    ax.text(14.6, 49.2, f'level again\nat +{c50:.0f} s', color=PS, fontsize=7.5, ha='right', va='top')
    ax.set_xlim(-5, 15); ax.set_ylim(38, 56); ax.set_xticks([-5, 0, 5, 10, 15]); ax.set_xticklabels(['−5', 'win\nit', '+5', '+10', '+15 s'])
    ax.set_yticks([40, 50]); ax.set_yticklabels(['40%', '50%'])
    fig.text(0.04, 0.95, 'Space after winning the ball', fontsize=8.5, color=PT, fontweight='bold', va='top')
    save(fig, name)


def danger(w=5.0, h=1.85, name='danger.png'):
    S = EA['states']
    rows = [('All moments', S['all moments']['shot_rate'], 'shot'), ('Ball in final third', S['ball in the final third']['shot_rate'], 'shot'),
            ('Ball in the box', S['ball in the box']['shot_rate'], 'shot'), ('4+ attackers in box', S['4+ attackers in the box']['shot_rate'], 'shot'),
            ('Tackle in last 2 s', S['tackle in the last 2 s']['foul_rate'], 'foul'), ('Players braking', S['players braking (speed drop > 1 m/s)']['foul_rate'], 'foul')]
    fig = plt.figure(figsize=(w, h)); ax = fig.add_axes([0.29, 0.04, 0.62, 0.78]); clean(ax, grid=False)
    y = np.arange(len(rows))[::-1]
    for yy, (lab, r, kind) in zip(y, rows):
        ax.barh(yy, 100, color=PANEL2, height=0.62)
        ax.barh(yy, 100 * r, color=HILITE if kind == 'shot' else HOME, height=0.62)
        ax.text(100 * r + 1.5, yy, f'{100 * r:.0f}%', va='center', fontsize=8.5, color=PT, fontweight='bold')
        fig.text(0.27, 0.04 + 0.78 * (yy + 0.8) / (len(rows) + 0.3), lab, ha='right', va='center', fontsize=8, color=PT)
    ax.axvline(50, color=PT, lw=1.2, ls=(0, (2, 2))); ax.text(50, len(rows) - 0.35, '“yes” pays above 50%', fontsize=7.5, color=PT, ha='center', va='bottom')
    ax.set_xlim(0, 100); ax.set_ylim(-0.5, len(rows) - 0.3); ax.set_yticks([]); ax.set_xticks([])
    for k, (col, lab) in enumerate(((HILITE, 'shot in the next 30 s'), (HOME, 'foul in the next 30 s'))):
        fig.add_artist(Rectangle((0.03 + k * 0.3, 0.925), 0.018, 0.045, transform=fig.transFigure, fc=col, ec='none'))
        fig.text(0.055 + k * 0.3, 0.948, lab, color=PS, fontsize=7.5, va='center')
    save(fig, name)


if __name__ == '__main__':
    print('home share at moment', hero()); turnover(); regain(); danger(); print('ok')


def lomo():
    import numpy as np
    return np.load(f'{RES}/lomo_predictions.npz')


def ctrl_bands(w=2.5, h=1.85, name='ctrl_bands.png'):
    L = R('lomo_results.json')['pooled']; o, r = L['ours']['control_mae'], L['repeat_current']['control_mae']
    fig = plt.figure(figsize=(w, h)); ax = fig.add_axes([0.08, 0.17, 0.88, 0.58]); clean(ax)
    x = np.arange(4)
    ax.bar(x - 0.19, r, 0.36, color=GUESS); ax.bar(x + 0.19, o, 0.36, color=MODEL)
    for i in range(4):
        ax.text(x[i] + 0.19, o[i] + 0.3, f'{o[i]:.1f}', ha='center', fontsize=7, color=PT, fontweight='bold')
    ax.set_xticks(x); ax.set_xticklabels(['0–10 s', '10–20', '20–30', '30–40']); ax.set_yticks([]); ax.set_ylim(0, 15.5)
    fig.text(0.04, 0.96, 'Average miss, % of the pitch', fontsize=8.5, color=PT, fontweight='bold', va='top')
    fig.add_artist(Rectangle((0.06, 0.8), 0.04, 0.045, transform=fig.transFigure, fc=MODEL)); fig.text(0.12, 0.822, 'our forecast', fontsize=7, color=PS, va='center')
    fig.add_artist(Rectangle((0.5, 0.8), 0.04, 0.045, transform=fig.transFigure, fc=GUESS)); fig.text(0.56, 0.822, '“nothing changes”', fontsize=7, color=PS, va='center')
    save(fig, name)


def moment_strip(w=5.0, h=1.6, name='moment_strip.png', big=False):
    P = lomo(); i = SHOW['win']
    rows = (('What happened', P['y_poss'][i], PT), ('Our forecast', P['p_poss'][i], MODEL), ('“Same team keeps it”', P['last_poss'][i], PS))
    fig = plt.figure(figsize=(w, h)); a = fig.add_axes([0.31, 0.16, 0.66, 0.72]); a.axis('off')
    for k, (nm, lab, col) in enumerate(rows):
        yy = 2 - k
        seg = np.r_[0, np.where(lab[1:] != lab[:-1])[0] + 1, 1000]
        for s0, s1 in zip(seg[:-1], seg[1:]):
            a.add_patch(Rectangle((s0 / 25, yy), (s1 - s0) / 25, 0.6, fc=HOME if lab[s0] == 1 else AWAY, ec='none'))
        fig.text(0.29, 0.16 + 0.72 * (yy + 0.3) / 3.0, nm, color=col, fontsize=8.5, fontweight='bold', ha='right', va='center')
    acc = 100 * (P['p_poss'][i] == P['y_poss'][i]).mean(); accl = 100 * (P['last_poss'][i] == P['y_poss'][i]).mean()
    for t, lab in ((0, 'now'), (10, '+10 s'), (20, '+20 s'), (30, '+30 s'), (40, '+40 s')):
        a.text(t, -0.12, lab, color=PS, fontsize=7, ha='center', va='top')
    a.set_xlim(0, 40); a.set_ylim(-0.5, 2.7)
    save(fig, name)
    return acc, accl


def effort_fig(w=6.0, h=3.3, name='effort.png'):
    E = R('effort_analysis.json')['metrics']
    short = {'mb_effort40': 'Mortensen–Bornn effort', 'acc_load10': 'Acceleration load, 10 s', 'distance40': 'Distance covered',
             'hi_distance40': 'High-intensity running', 'hard_accels40': 'Hard accelerations', 'effort_off_ball': 'Effort without the ball'}
    fig = plt.figure(figsize=(w, h)); ax = fig.add_axes([0.36, 0.17, 0.6, 0.72]); clean(ax, grid=False)
    ks = list(short); y = np.arange(len(ks))[::-1]
    ax.axvspan(-1.3, 1.3, color=MODEL, alpha=0.12, lw=0); ax.axvline(0, color=PS, lw=1)
    for yy, k in zip(y, ks):
        v = E[k]['40s']; lo, hi = v['ci95']
        ax.plot([lo, hi], [yy, yy], color=PM, lw=2.2, solid_capstyle='round'); ax.scatter([v['points_per_sd']], [yy], s=46, c=MODEL, zorder=4, ec=PANEL)
        fig.text(0.34, 0.17 + 0.72 * (yy + 0.5) / len(ks), short[k], ha='right', va='center', fontsize=10, color=PT)
    ax.set_ylim(-0.5, len(ks) - 0.5); ax.set_yticks([]); ax.set_xlim(-9, 11)
    ax.set_xticks([-8, -4, 0, 4, 8]); ax.set_xticklabels(['−8', '−4', '0', '+4', '+8'], fontsize=9)
    ax.set_xlabel('points of the pitch 40 s later, per extra SD of effort', fontsize=9, color=PS)
    ax.text(1.5, -0.45, '±1.3 band', color=MODEL, fontsize=8.5, ha='left', va='bottom', fontweight='bold')
    fig.text(0.36, 0.96, 'dot = effect across all matches · line = 95% range over matches', fontsize=8.5, color=PS, va='top')
    save(fig, name)


def decision(w=5.2, h=3.0, name='decision.png'):
    z = np.load('../../../submission/event_weights.npz'); pmax = max(z['shot_any_30_cal_y'].max(), z['foul_any_30_cal_y'].max())
    p = np.linspace(0, 1, 101)
    fig = plt.figure(figsize=(w, h)); ax = fig.add_axes([0.13, 0.17, 0.82, 0.72]); clean(ax)
    ax.axvspan(0, pmax, color=MODEL, alpha=0.12, lw=0)
    ax.plot(p, 4 * p - 1, color=HILITE, lw=2.4); ax.plot(p, 3 - 4 * p, color=AWAY, lw=2.4); ax.plot(p, 0 * p, color=PM, lw=1.6, ls=(0, (4, 3)))
    ax.text(0.74, 2.55, 'say “yes”', color=HILITE, fontsize=10, ha='left', fontweight='bold'); ax.text(0.30, 2.62, 'say “no”', color=AWAY, fontsize=10, fontweight='bold')
    ax.text(0.97, 0.12, 'abstain', color=PM, fontsize=9, ha='right')
    ax.text(pmax / 2, 0.75, f'all our forecasts:\n0–{100 * pmax:.0f}%', color=MODEL, fontsize=9, ha='center', fontweight='bold')
    ax.axvline(0.5, color=PS, lw=0.8, ls=':')
    ax.set_xlim(0, 1); ax.set_ylim(-1.1, 3.1); ax.set_xticks([0, 0.25, 0.5, 0.75, 1]); ax.set_xticklabels(['0', '25%', '50%', '75%', '100%'])
    ax.set_yticks([-1, 0, 1, 2, 3]); ax.set_xlabel('chance of the event in the next 30 s', fontsize=9, color=PS)
    fig.text(0.02, 0.96, 'Expected points per call', fontsize=10, color=PT, fontweight='bold', va='top')
    save(fig, name)


def ctrl_moment(w=6.0, h=3.0, name='ctrl_moment.png'):
    P = lomo(); i = SHOW['win']; s = np.arange(1, 1001) / 25
    y, p, l = 100 * P['y_ctrl'][i], 100 * P['p_ctrl'][i], 100 * P['last_ctrl'][i]
    fig = plt.figure(figsize=(w, h)); ax = fig.add_axes([0.1, 0.17, 0.72, 0.72]); clean(ax)
    ax.axhline(50, color=PLINE, lw=0.8)
    ax.plot(s, l, color=GUESS, lw=1.6, ls=(0, (4, 3))); ax.plot(s, y, color=PT, lw=1.8); ax.plot(s, p, color=MODEL, lw=2.8)
    for v, lab, col in ((p[-1], 'our forecast', MODEL), (y[-1], 'what happened', PT), (l[-1], '“nothing changes”', GUESS)):
        ax.text(40.8, v, lab, color=col, fontsize=9, va='center', fontweight='bold')
    ax.set_xlim(0, 40); ax.set_ylim(20, 90); ax.set_xticks([0, 10, 20, 30, 40]); ax.set_xticklabels(['now', '+10 s', '+20 s', '+30 s', '+40 s'])
    ax.set_yticks([25, 50, 75]); ax.set_yticklabels(['25%', '50%', '75%'])
    fig.text(0.02, 0.96, f'{SHOW["home"]}’s share of the pitch', fontsize=10, color=PT, fontweight='bold', va='top')
    save(fig, name)
    return float(np.abs(p - y).mean()), float(np.abs(l - y).mean())
