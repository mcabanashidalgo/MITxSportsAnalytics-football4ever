"""Public video renderer - one encoded file per scene (1920x1080, 30 fps)."""
import os, sys, subprocess, json
import numpy as np
sys.path.insert(0, '../figures'); sys.path.insert(0, '.')
from style import *          # palette, K (Voronoi helper), R (results)
import vscript as S
from matplotlib.patches import FancyBboxPatch

OUTD = 'out'
FI, EA, EF = R('football_insights.json'), R('event_analysis.json'), R('effort_analysis.json')
SHOW = dict(match='J03WR9', half='firstHalf', idx=55519, win=1654)
D = K.load(SHOW['match'], SHOW['half'])
LP = np.load(f'{RES}/lomo_predictions.npz')
BG = '#0D1014'
plt.rcParams['font.family'] = 'Fira Sans'
CLOCK0 = float(D['time'][SHOW['idx']])


def ease(x):
    x = np.clip(x, 0, 1); return x * x * (3 - 2 * x)


def fade(t, a, b):
    return float(ease((t - a) / max(b - a, 1e-6)))


def new():
    fig = plt.figure(figsize=(19.2, 10.8), dpi=100, facecolor=BG)
    ov = fig.add_axes([0, 0, 1, 1], zorder=10); ov.set_xlim(0, 1920); ov.set_ylim(1080, 0); ov.axis('off'); ov.patch.set_alpha(0)
    return fig, ov


def rgb(fig):
    fig.canvas.draw(); a = np.asarray(fig.canvas.buffer_rgba())[..., :3].copy(); plt.close(fig); return a


def pitch_ax(fig, x, y, w):
    """Pitch axes at pixel x, y (top-left) with width w; height keeps 105:68."""
    h = w * 71 / 108
    ax = fig.add_axes([x / 1920, 1 - (y + h) / 1080, w / 1920, h / 1080]); pitch(ax, fill='#151A20', lw=1.4)
    return ax


def players(ax, k, trail=0, size=150):
    for arr, col in ((D['home'], HOME), (D['away'], AWAY)):
        p = arr[k]; ok = np.isfinite(p).all(1)
        if trail:
            for j in np.where(ok)[0]:
                tr = arr[max(k - trail, 0):k + 1, j]; ax.plot(tr[:, 0], tr[:, 1], color=col, lw=2, alpha=0.35, zorder=3)
        ax.scatter(p[ok, 0], p[ok, 1], s=size, c=col, ec=BG, lw=1.5, zorder=4)
    b = D['ball'][k]
    if np.isfinite(b).all():
        ax.scatter([b[0]], [b[1]], s=size * 0.55, c='white', ec=BG, lw=1.2, zorder=5)


def cells(ax, k, alpha=1.0):
    for poly, t in K.cells(D['home'][k], D['away'][k]):
        ax.add_patch(Polygon(poly, closed=True, fc=HOMECELL if t == 1 else AWAYCELL, ec='#0D1014', lw=1.2, alpha=alpha, zorder=0.5))


def speaker_at(i, t):
    for a, b, sp, _ in S.timeline(i):
        if a <= t < b + 0.3:
            return sp
    return S.timeline(i)[-1][2] if t > 1 else S.timeline(i)[0][2]


def chrome(ov, i, t, cam=True):
    d, key, kick, _ = S.SCENES[i]
    ov.text(90, 92, kick, fontsize=17, color=MODEL, fontweight='semibold', va='center', alpha=fade(t, 0, 0.6))
    ov.text(90, 1020, 'FOOTBALL 4EVER', fontsize=13, color=PM, fontweight='bold', va='center')
    for j in range(len(S.SCENES)):                      # progress pips
        ov.add_patch(Rectangle((1480 + j * 40, 1014), 30, 6, fc=MODEL if j < i else (PT if j == i else '#2A3139'), ec='none'))
    if cam:
        sp = speaker_at(i, t)
        if sp in S.TEAM:
            nm, role, col = S.TEAM[sp]
            ov.add_patch(FancyBboxPatch((1490, 60), 340, 190, boxstyle='round,pad=0,rounding_size=14', fc='#151A20', ec=col, lw=2.5))
            ov.text(1660, 145, 'camera', fontsize=14, color='#39424C', ha='center', va='center')
            ov.add_patch(FancyBboxPatch((1500, 212), 180, 30, boxstyle='round,pad=0,rounding_size=8', fc=col, ec='none'))
            ov.text(1510, 227, nm.split()[0].upper(), fontsize=12, color=BG, fontweight='bold', va='center')


# ---------------------------------------------------------------------------- scenes
def s_cold(i, t):
    fig, ov = new(); k = SHOW['idx'] - 1500 + int(t * 25)
    ax = pitch_ax(fig, 310, 150, 1300); players(ax, k, trail=12)
    ck = float(D['time'][k]); ov.text(1610, 140, f'{int(ck // 60):02d}:{int(ck % 60):02d}', fontsize=30, color=PT, ha='right', va='bottom', fontfamily=HEAD)
    a = fade(t, 5.5, 6.6)
    if a:
        ov.add_patch(Rectangle((0, 380), 1920, 300, fc=BG, alpha=0.78 * a, ec='none', zorder=8))
        ov.text(960, 500, 'WHAT HAPPENS IN THE', fontsize=56, color=PT, ha='center', va='center', fontfamily=HEAD, alpha=a, zorder=9)
        ov.text(960, 590, 'NEXT 40 SECONDS?', fontsize=82, color=MODEL, ha='center', va='center', fontfamily=HEAD, alpha=a, zorder=9)
    chrome(ov, i, t, cam=False)
    return rgb(fig)


def s_squad(i, t):
    fig, ov = new(); chrome(ov, i, t, cam=False)
    tl = S.timeline(i)
    for j, (sp, x) in enumerate((('Slav', 150), ('Santosh', 720), ('Marc', 1290))):
        a = fade(t, tl[j][0] - 0.2, tl[j][0] + 0.5)
        if not a:
            continue
        nm, role, col = S.TEAM[sp]; dy = 40 * (1 - a)
        on = tl[j][0] <= t < tl[j][1] + 0.3
        ov.add_patch(FancyBboxPatch((x, 190 + dy), 480, 480, boxstyle='round,pad=0,rounding_size=20', fc='#151A20', ec=col if on else '#2A3139', lw=4 if on else 1.5, alpha=a))
        ov.text(x + 240, 430 + dy, 'camera', fontsize=18, color='#39424C', ha='center', va='center', alpha=a)
        ov.add_patch(Rectangle((x, 700 + dy), 70, 6, fc=col, ec='none', alpha=a))
        ov.text(x, 750 + dy, nm.upper(), fontsize=34, color=PT, fontfamily=HEAD, va='center', alpha=a)
        ov.text(x, 800 + dy, role, fontsize=19, color=PS, va='center', alpha=a)
    # journey
    j0 = tl[2][0] + 3.5
    for j, (tag, q) in enumerate((('TEAM TECH 1', 'Does effort buy space?'), ('TEAM TECH 2', 'Can we predict it?'), ('FINAL', 'The next 40 seconds'))):
        a = fade(t, j0 + j * 1.6, j0 + j * 1.6 + 0.6)
        if a:
            x = 150 + j * 570
            ov.text(x, 880, tag, fontsize=15, color=[PM, AWAY, MODEL][j], fontweight='bold', va='center', alpha=a)
            ov.text(x, 920, q, fontsize=24, color=PT, va='center', alpha=a, fontweight='semibold')
            if j < 2:
                ov.annotate('', xy=(x + 520, 900), xytext=(x + 420, 900), arrowprops=dict(arrowstyle='-|>', color=PM, lw=2), alpha=a)
    return rgb(fig)


def s_feed(i, t):
    fig, ov = new(); chrome(ov, i, t); k = SHOW['idx'] - 1100 + int(t * 25)
    ax = pitch_ax(fig, 90, 180, 1130); players(ax, k, trail=25, size=110)
    stats = [(6, '{:.0f}', 'league matches'), (323, '{:.0f}', 'minutes of ball in play'), (25, '{:.0f}', 'snapshots every second'), (11.1, '{:.1f}M', 'player and ball positions')]
    for j, (v, fmt, lab) in enumerate(stats):
        a = fade(t, 1.5 + j * 2.6, 2.3 + j * 2.6)
        if a:
            y = 330 + j * 165
            ov.text(1300, y, fmt.format(v * ease((t - 1.5 - j * 2.6) / 1.6)), fontsize=64, color=PT if j < 3 else MODEL, fontfamily=HEAD, va='center', alpha=a)
            ov.text(1300, y + 58, lab, fontsize=20, color=PS, va='center', alpha=a)
    return rgb(fig)


def s_space(i, t):
    fig, ov = new(); chrome(ov, i, t); k = SHOW['idx'] - 900 + int(t * 25)
    ax = pitch_ax(fig, 300, 290, 1130)
    a = fade(t, 1.5, 3.5)
    if a:
        cells(ax, k, a)
    players(ax, k)
    if a:
        c = float(D['control'][k, 0])
        x0, w = 300, 1130
        ov.add_patch(Rectangle((x0, 230), w * c, 26, fc=HOME, ec='none', alpha=a)); ov.add_patch(Rectangle((x0 + w * c, 230), w * (1 - c), 26, fc=AWAY, ec='none', alpha=a))
        ov.text(x0, 205, f'DÜSSELDORF {100 * c:.0f}%', fontsize=20, color=HOME, fontweight='bold', alpha=a, va='center')
        ov.text(x0 + w, 205, f'{100 * (1 - c):.0f}% KAISERSLAUTERN', fontsize=20, color=AWAY, fontweight='bold', ha='right', alpha=a, va='center')
    return rgb(fig)


def s_turnovers(i, t):
    fig, ov = new(); chrome(ov, i, t)
    ax = pitch_ax(fig, 90, 220, 1050)
    z = FI['turnover_within_5s_pct']; v = [z['by_zone'][k] for k in ('own third', 'middle third', 'final third')]
    xs = [-52.5, -17.5, 17.5]
    for j in range(3):
        a = fade(t, 2 + j * 1.6, 2.8 + j * 1.6)
        if a:
            ax.add_patch(Rectangle((xs[j], -34), 35, 68, fc=HOME, alpha=(0.15 + 0.7 * (v[j] - 15) / 40) * a, ec='none', zorder=0.6))
            ax.text(xs[j] + 17.5, 3, f'{v[j]:.0f}%', fontsize=60, color=PT, fontfamily=HEAD, ha='center', va='center', alpha=a, zorder=6)
            ax.text(xs[j] + 17.5, -9, ['own third', 'middle', 'final third'][j], fontsize=19, color=PT, ha='center', alpha=a, zorder=6)
    ax.annotate('', xy=(45, -29), xytext=(-45, -29), arrowprops=dict(arrowstyle='-|>', color=PS, lw=2), zorder=6)
    ax.text(0, -26, 'attack', fontsize=15, color=PS, ha='center', zorder=6)
    ov.text(90, 190, 'Ball lost within 5 seconds', fontsize=24, color=PT, fontweight='semibold', va='center', alpha=fade(t, 1, 2))
    pv = z['by_opponents_within_5m']
    a0 = fade(t, 8.5, 9.5)
    if a0:
        ov.text(1260, 300, 'Opponents within 5 m', fontsize=24, color=PT, fontweight='semibold', va='center', alpha=a0)
    for j, (lab, val) in enumerate((('0', pv['0']), ('1', pv['1']), ('2+', pv['2+']))):
        a = fade(t, 9.5 + j * 1.5, 10.3 + j * 1.5)
        if a:
            x = 1330 + j * 170
            ov.add_patch(Circle((x, 470), 26, fc=AWAY, ec='none', alpha=a))
            for q in range(j):
                ov.add_patch(Circle((x - 22 + q * 44 if j == 2 else x, 400), 17, fc=HOME, ec='none', alpha=a))
            ov.text(x, 590, f'{val:.0f}%', fontsize=58, color=PT if j < 2 else HOME, fontfamily=HEAD, ha='center', va='center', alpha=a)
            ov.text(x, 655, lab, fontsize=20, color=PS, ha='center', va='center', alpha=a)
    return rgb(fig)


def s_forecast(i, t):
    fig, ov = new(); chrome(ov, i, t)
    c0 = SHOW['idx']; w = SHOW['win']
    yP, pP, lP = LP['y_poss'][w], LP['p_poss'][w], LP['last_poss'][w]
    yC, pC, lC = 100 * LP['y_ctrl'][w], 100 * LP['p_ctrl'][w], 100 * LP['last_ctrl'][w]
    if t < 6:
        k = c0 - 150 + int(t * 25); prog = 0
    elif t < 12:
        k = c0; prog = 0
    elif t < 28:
        prog = min((t - 12) / 16, 1); k = c0 + int(prog * 999)
    else:
        prog = 1; k = c0 + 999
    ax = pitch_ax(fig, 90, 170, 900); cells(ax, k, 0.9); players(ax, k, size=95)
    ck = float(D['time'][k]); ov.text(990, 150, f'{int(ck // 60):02d}:{int(ck % 60):02d}', fontsize=28, color=PT, ha='right', va='bottom', fontfamily=HEAD)
    if 6 <= t < 12:
        a = fade(t, 6, 6.6)
        ov.add_patch(FancyBboxPatch((110, 190), 420, 60, boxstyle='round,pad=0,rounding_size=10', fc=MODEL, ec='none', alpha=a))
        ov.text(130, 220, 'FROZEN · ALL THE MODEL SEES', fontsize=18, color=BG, fontweight='bold', va='center', alpha=a)
    # right panel: forecasts
    X0, X1 = 1090, 1780; tx = lambda s: X0 + (X1 - X0) * s / 40
    showF = fade(t, 7, 8.5); nF = int(1000 * ease((t - 7.5) / 3))
    ov.text(X0, 300, 'WHO HAS THE BALL?', fontsize=17, color=PS, fontweight='bold', va='center')
    rows = [('What happened', yP, PT, int(prog * 1000)), ('Our forecast', pP, MODEL, nF), ('“Same team keeps it”', lP, PS, nF)]
    for r, (nm, lab, col, n) in enumerate(rows):
        y = 340 + r * 62
        ov.text(X0, y + 2, nm, fontsize=14, color=col, fontweight='bold', va='top')
        ov.add_patch(Rectangle((X0, y + 26), X1 - X0, 22, fc='#1D232A', ec='none'))
        if n > 0:
            seg = np.r_[0, np.where(lab[1:n] != lab[:n - 1])[0] + 1, n]
            for s0, s1 in zip(seg[:-1], seg[1:]):
                ov.add_patch(Rectangle((tx(s0 / 25), y + 26), tx(s1 / 25) - tx(s0 / 25), 22, fc=HOME if lab[s0] == 1 else AWAY, ec='none'))
    ov.text(X0, 560, 'DÜSSELDORF’S SHARE OF THE PITCH', fontsize=17, color=PS, fontweight='bold', va='center')
    cy = lambda v: 900 - (v - 40) / 50 * 300
    ov.plot([X0, X1], [cy(50), cy(50)], color='#2A3139', lw=1.5)
    for v in (50, 75):
        ov.text(X0 - 12, cy(v), f'{v}%', fontsize=12, color=PM, ha='right', va='center')
    sec = np.arange(1, 1001) / 25
    if nF > 1:
        ov.plot(tx(sec[:nF]), cy(lC[:nF]), color=GUESS, lw=2, ls=(0, (5, 4))); ov.plot(tx(sec[:nF]), cy(pC[:nF]), color=MODEL, lw=4)
    n = int(prog * 1000)
    if n > 1:
        ov.plot(tx(sec[:n]), cy(yC[:n]), color=PT, lw=2.5)
    if nF > 990:
        ov.text(X1 + 10, cy(pC[-1]) + 14, 'forecast', fontsize=13, color=MODEL, fontweight='bold', va='center')
        ov.text(X1 + 10, cy(lC[-1]), 'nothing\nchanges', fontsize=12, color=GUESS, va='center')
    if n > 990:
        ov.text(X1 + 10, cy(yC[-1]) + 10, 'actual', fontsize=13, color=PT, fontweight='bold', va='center')
    for s_, lab in ((0, 'now'), (20, '+20 s'), (40, '+40 s')):
        ov.text(tx(s_), 925, lab, fontsize=12, color=PM, ha='center', va='top')
    a = fade(t, 28, 29)
    if a:
        acc, accl = 100 * (pP == yP).mean(), 100 * (lP == yP).mean()
        e, el = np.abs(pC - yC).mean(), np.abs(lC - yC).mean()
        ov.add_patch(FancyBboxPatch((90, 820), 940, 150, boxstyle='round,pad=0,rounding_size=14', fc='#151A20', ec=MODEL, lw=2, alpha=a))
        ov.text(130, 870, f'{acc:.0f}%', fontsize=50, color=MODEL, fontfamily=HEAD, va='center', alpha=a)
        ov.text(295, 870, f'of frames right\nvs {accl:.1f}% for “same team keeps it”', fontsize=15, color=PT, va='center', alpha=a)
        ov.text(610, 870, f'{e:.1f}', fontsize=50, color=MODEL, fontfamily=HEAD, va='center', alpha=a)
        ov.text(720, 870, f'points of space missed\nvs {el:.1f} for “nothing changes”', fontsize=15, color=PT, va='center', alpha=a)
        ov.text(130, 940, 'Held-out match: the model never saw Düsseldorf v Kaiserslautern.', fontsize=14, color=PS, va='center', alpha=a)
    return rgb(fig)


def s_regain(i, t):
    fig, ov = new(); chrome(ov, i, t)
    T = FI['transition']; s, v = np.array(T['seconds'], float), np.array(T['share_of_winning_team_pct'])
    ax = fig.add_axes([0.08, 0.2, 0.52, 0.55]); clean(ax)
    ax.axhline(50, color=PM, lw=1.2, ls=(0, (4, 4))); ax.axvline(0, color='#2A3139', lw=1.5)
    ss = np.linspace(-5, 15, 400); vv = np.interp(ss, s, v); n = int(400 * ease((t - 1) / 7))
    if n > 1:
        ax.plot(ss[:n], vv[:n], color=MODEL, lw=5)
    m = int(np.argmin(v))
    if t > 4.5:
        a = fade(t, 4.5, 5.2); ax.scatter([s[m]], [v[m]], s=140, c=MODEL, zorder=5, alpha=a)
        ax.text(s[m] + 0.7, v[m] - 0.9, f'{v[m]:.0f}% of the pitch', fontsize=19, color=PT, fontweight='bold', va='top', alpha=a)
    if t > 8:
        a = fade(t, 8, 8.7); ax.text(14.8, 49.3, 'level again\nafter ~9 s', fontsize=17, color=PS, ha='right', va='top', alpha=a)
    ax.set_xlim(-5, 15); ax.set_ylim(39, 55); ax.set_xticks([-5, 0, 5, 10, 15]); ax.set_xticklabels(['−5 s', 'ball won', '+5 s', '+10 s', '+15 s'], fontsize=15)
    ax.set_yticks([40, 45, 50, 55]); ax.set_yticklabels(['40%', '45%', '50%', '55%'], fontsize=15)
    ov.text(150, 200, 'Space of the team that just won the ball', fontsize=24, color=PT, fontweight='semibold', va='center')
    a = fade(t, 10, 11)
    if a:
        ov.add_patch(FancyBboxPatch((1250, 330), 560, 420, boxstyle='round,pad=0,rounding_size=16', fc='#151A20', ec='#2A3139', lw=1.5, alpha=a))
        ov.text(1290, 385, 'FROM OUR TEAM TECH 1', fontsize=15, color=MODEL, fontweight='bold', va='center', alpha=a)
        ov.text(1290, 480, '47%', fontsize=72, color=PT, fontfamily=HEAD, va='center', alpha=a)
        ov.text(1290, 545, 'of lost balls are won back within 5 s', fontsize=18, color=PS, va='center', alpha=a)
        ov.text(1290, 640, '× 1.5', fontsize=60, color=PT, fontfamily=HEAD, va='center', alpha=a)
        ov.text(1290, 700, 'odds for every extra teammate close by', fontsize=18, color=PS, va='center', alpha=a)
    return rgb(fig)


def s_danger(i, t):
    fig, ov = new(); chrome(ov, i, t)
    St = EA['states']
    rows = [('All moments', St['all moments']['shot_rate']), ('Ball in the final third', St['ball in the final third']['shot_rate']),
            ('Ball in the box', St['ball in the box']['shot_rate']), ('4+ attackers in the box', St['4+ attackers in the box']['shot_rate'])]
    if t < 10.5:
        ov.text(150, 200, 'Chance of a shot in the next 30 seconds', fontsize=24, color=PT, fontweight='semibold', va='center')
        X0, Wd = 620, 1100
        for j, (lab, r) in enumerate(rows):
            y = 300 + j * 140; a = fade(t, 0.8 + j * 1.2, 1.6 + j * 1.2)
            ov.text(X0 - 30, y + 35, lab, fontsize=22, color=PT, ha='right', va='center', alpha=max(a, 0.001))
            ov.add_patch(Rectangle((X0, y), Wd, 70, fc='#1D232A', ec='none'))
            if a:
                ov.add_patch(Rectangle((X0, y), Wd * r * a, 70, fc=HILITE, ec='none'))
                ov.text(X0 + Wd * r * a + 18, y + 35, f'{100 * r * a:.0f}%', fontsize=34, color=PT, fontfamily=HEAD, va='center')
        a = fade(t, 6, 6.8)
        if a:
            ov.plot([X0 + Wd / 2] * 2, [270, 870], color=PT, lw=2.5, ls=(0, (4, 4)), alpha=a)
            ov.text(X0 + Wd / 2, 900, 'more likely than not', fontsize=18, color=PT, ha='center', va='center', alpha=a)
    else:
        E = EF['metrics']; short = ['Mortensen–Bornn effort', 'Acceleration load', 'Distance covered', 'High-intensity running', 'Hard accelerations', 'Effort without the ball']
        ov.text(150, 200, 'Does running harder buy space 40 s later?', fontsize=24, color=PT, fontweight='semibold', va='center')
        X0, X1 = 760, 1700; tx = lambda v: X0 + (X1 - X0) * (v + 9) / 20
        ov.add_patch(Rectangle((tx(-1.3), 280), tx(1.3) - tx(-1.3), 620, fc=MODEL, alpha=0.13, ec='none'))
        ov.plot([tx(0)] * 2, [280, 900], color=PS, lw=1.5)
        for j, (key, lab) in enumerate(zip(E, short)):
            a = fade(t, 11 + j * 0.6, 11.5 + j * 0.6); y = 320 + j * 100
            if not a:
                continue
            v = E[key]['40s']; lo, hi = v['ci95']
            ov.text(X0 - 30, y, lab, fontsize=21, color=PT, ha='right', va='center', alpha=a)
            ov.plot([tx(lo), tx(hi)], [y, y], color=PM, lw=4, alpha=a, solid_capstyle='round'); ov.add_patch(Circle((tx(v['points_per_sd']), y), 13, fc=MODEL, ec=BG, lw=2, alpha=a))
        for v in (-8, -4, 0, 4, 8):
            ov.text(tx(v), 930, f'{v:+d}' if v else '0', fontsize=15, color=PM, ha='center', va='center')
        ov.text((X0 + X1) / 2, 970, 'change in share of the pitch (points), per standard deviation of extra effort · shaded: ±1.3', fontsize=15, color=PS, ha='center', va='center')
        a = fade(t, 15.5, 16.3)
        if a:
            ov.add_patch(FancyBboxPatch((880, 150), 520, 90, boxstyle='round,pad=0,rounding_size=12', fc=MODEL, ec='none', alpha=a))
            ov.text(1140, 195, 'NO EXTRA SPACE', fontsize=40, color=BG, fontfamily=HEAD, ha='center', va='center', alpha=a)
    return rgb(fig)


def s_talk(i, t):
    fig, ov = new(); chrome(ov, i, t, cam=False); tl = S.timeline(i)
    tips = [('Slav', 'PRESS TOGETHER, AND FAST', 'The fight for the ball is decided in 5 seconds.'),
            ('Santosh', 'WATCH THE SECONDS AFTER A REGAIN', 'That is when a team owns the least space.'),
            ('Marc', 'TRAIN POSITION, NOT JUST RUNNING', 'Effort bought no extra space in our data.')]
    if t < tl[3][0] - 0.3:
        for j, (sp, h, sub) in enumerate(tips):
            a = fade(t, tl[j][0] - 0.2, tl[j][0] + 0.5)
            if not a:
                continue
            nm, role, col = S.TEAM[sp]; y = 200 + j * 250; on = tl[j][0] <= t < tl[j][1] + 0.3
            ov.add_patch(FancyBboxPatch((150, y), 330, 200, boxstyle='round,pad=0,rounding_size=14', fc='#151A20', ec=col if on else '#2A3139', lw=3 if on else 1.5, alpha=a))
            ov.text(315, y + 100, 'camera', fontsize=14, color='#39424C', ha='center', va='center', alpha=a)
            ov.add_patch(FancyBboxPatch((160, y + 160), 150, 30, boxstyle='round,pad=0,rounding_size=8', fc=col, ec='none', alpha=a))
            ov.text(170, y + 175, nm.split()[0].upper(), fontsize=12, color=BG, fontweight='bold', va='center', alpha=a)
            ov.text(540, y + 75, h, fontsize=46, color=PT, fontfamily=HEAD, va='center', alpha=a)
            ov.text(540, y + 140, sub, fontsize=22, color=PS, va='center', alpha=a)
    else:
        a = fade(t, tl[3][0] - 0.3, tl[3][0] + 0.4)
        ov.text(960, 400, 'FOOTBALL 4EVER', fontsize=110, color=PT, fontfamily=HEAD, ha='center', va='center', alpha=a)
        ov.text(960, 520, 'Slav Stefanov  ·  Santosh Singh  ·  Marc Cabañas', fontsize=28, color=PS, ha='center', va='center', alpha=a)
        for j, sp in enumerate(('Slav', 'Santosh', 'Marc')):
            x = 560 + j * 280
            ov.add_patch(FancyBboxPatch((x, 600), 240, 150, boxstyle='round,pad=0,rounding_size=12', fc='#151A20', ec=S.TEAM[sp][2], lw=2.5, alpha=a))
            ov.text(x + 120, 675, 'camera', fontsize=13, color='#39424C', ha='center', va='center', alpha=a)
        ov.text(960, 830, 'Sports analytics final project · official DFL tracking data, 2022/23', fontsize=18, color=PM, ha='center', va='center', alpha=a)
    return rgb(fig)


SCN = {'cold': s_cold, 'squad': s_squad, 'feed': s_feed, 'space': s_space, 'turnovers': s_turnovers, 'forecast': s_forecast,
       'regain': s_regain, 'danger': s_danger, 'talk': s_talk}


def frame(i, t):
    return SCN[S.SCENES[i][1]](i, t)


def render(i):
    d = S.SCENES[i][0]; n = d * S.FPS; tmp = f'{OUTD}/scene{i + 1:02d}.tmp.mp4'
    p = subprocess.Popen(['ffmpeg', '-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', '1920x1080', '-r', str(S.FPS), '-i', '-',
                          '-vf', f'fade=in:0:8,fade=out:{n - 8}:8', '-c:v', 'libx264', '-preset', 'veryfast', '-crf', '18', '-pix_fmt', 'yuv420p', tmp], stdin=subprocess.PIPE)
    for f in range(n):
        p.stdin.write(frame(i, f / S.FPS).tobytes())
    p.stdin.close(); p.wait()
    if p.returncode == 0:
        os.replace(tmp, f'{OUTD}/scene{i + 1:02d}.mp4')
    print('scene', i + 1, 'done', flush=True)


def ass_time(x):
    h = int(x // 3600); m = int(x % 3600 // 60); s = x % 60
    return f'{h}:{m:02d}:{s:05.2f}'


def subtitles():
    srt, ass = [], ['[Script Info]', 'ScriptType: v4.00+', 'PlayResX: 1920', 'PlayResY: 1080', '', '[V4+ Styles]',
                    'Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding',
                    'Style: Cap,Fira Sans,40,&H00F3F0ED,&H00F3F0ED,&H00141010,&H99141010,0,0,0,0,100,100,0,0,3,14,0,2,200,200,92,1', '', '[Events]',
                    'Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text']
    n = 1
    for i in range(len(S.SCENES)):
        for a, b, sp, line in S.timeline(i):
            words = line.split(); chunks = []; cur = []
            for w in words:
                cur.append(w)
                if len(' '.join(cur)) > 52:
                    chunks.append(' '.join(cur)); cur = []
            if cur:
                chunks.append(' '.join(cur))
            dt = (b - a) / len(chunks)
            for c_i, c in enumerate(chunks):
                t0 = S.STARTS[i] + a + c_i * dt; t1 = t0 + dt
                col = {'Slav': 'E63B60', 'Santosh': '2EC4F1', 'Marc': 'B6F24A', 'All': 'FFFFFF'}[sp]
                bgr = col[4:6] + col[2:4] + col[0:2]
                ass.append(f'Dialogue: 0,{ass_time(t0)},{ass_time(t1)},Cap,,0,0,0,,{{\\c&H{bgr}&\\b1}}{sp.upper()}{{\\c&H00F3F0ED&\\b0}}  {c}')
                fs = lambda x: f'{int(x // 3600):02d}:{int(x % 3600 // 60):02d}:{int(x % 60):02d},{int(round((x % 1) * 1000)):03d}'
                srt.append(f'{n}\n{fs(t0)} --> {fs(t1)}\n{sp}: {c}\n'); n += 1
    open(f'{OUTD}/Football4Ever_public_video.ass', 'w').write('\n'.join(ass) + '\n')
    open(f'{OUTD}/Football4Ever_public_video.srt', 'w').write('\n'.join(srt))


def join():
    lst = f'{OUTD}/list.txt'; open(lst, 'w').write(''.join(f"file 'scene{i + 1:02d}.mp4'\n" for i in range(len(S.SCENES))))
    subprocess.run(['ffmpeg', '-v', 'error', '-y', '-f', 'concat', '-safe', '0', '-i', lst, '-f', 'lavfi', '-t', str(S.TOTAL), '-i', 'anullsrc=r=48000:cl=stereo',
                    '-c:v', 'copy', '-c:a', 'aac', '-shortest', f'{OUTD}/Football4Ever_public_video.mp4'], check=True)
    subtitles()
    subprocess.run(['ffmpeg', '-v', 'error', '-y', '-i', f'{OUTD}/Football4Ever_public_video.mp4', '-vf', f'subtitles={OUTD}/Football4Ever_public_video.ass',
                    '-c:v', 'libx264', '-preset', 'veryfast', '-crf', '18', '-pix_fmt', 'yuv420p', '-c:a', 'copy', f'{OUTD}/Football4Ever_public_video_captioned.mp4'], check=True)


if __name__ == '__main__':
    cmd = sys.argv[1]
    if cmd == 'frames':
        from PIL import Image
        for i, t in [(0, 8), (1, 15), (2, 12), (3, 12), (4, 15), (5, 3), (5, 9), (5, 20), (5, 31), (6, 14), (7, 8), (7, 18), (8, 10), (8, 22)]:
            Image.fromarray(frame(i, t)).save(f'{OUTD}/key_{i + 1}_{t}.png')
    elif cmd == 'render':
        for i in map(int, sys.argv[2:]):
            render(i - 1)
    elif cmd == 'join':
        join()
