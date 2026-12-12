"""Public video: 9 scenes drawn from real tracking data and held-out forecasts. 1920x1080, 30 fps.

python scenes.py frames          -> key frames as PNG for review
python scenes.py render I [J..]  -> encode scene files scene_I.mp4
python scenes.py join            -> concat into Football4Ever_public_video.mp4
"""
import os
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
import json
import os
import sys

import numpy as np
from matplotlib.patches import FancyBboxPatch, Rectangle, Circle, Polygon, FancyArrow
from matplotlib.collections import PolyCollection

import kit as K
from kit import NIGHT, NIGHT2, NIGHT3, GRASS, LIME, GOLD, HOME, AWAY, INK, SOFT, MUTE, LINE
import script as S

OUT = os.path.join(REPO, 'media', 'video'); os.makedirs(OUT, exist_ok=True)
FPS = 30
MATCH, HALF, CUT, WIN = 'J03WMX', 'firstHalf', 43333, 266
WIN_P, CLOCK_P = 207, '18:31'   # possession scene: the window at 18:31 of the same held-out match
D = K.load(MATCH, HALF)
P = np.load(os.path.join(REPO, 'results', 'lomo_predictions.npz'))
FI = json.load(open(os.path.join(REPO, 'results', 'football_insights.json')))
MI = json.load(open(os.path.join(REPO, 'results', 'model_insights.json')))
EA = json.load(open(os.path.join(REPO, 'results', 'event_analysis.json')))
HN, AN = K.TEAMS[MATCH]
_cells = {}
SI = 0              # index of the scene being drawn (set in frame)
CAPTIONS = False    # burn the narration in as captions
CAPS = S.captions()


def cells(k):
    if k not in _cells:
        _cells[k] = K.cells(D['home'][k], D['away'][k])
    return _cells[k]


# ------------------------------------------------------------------ chrome
def overlay(fig):
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, K.W); ax.set_ylim(K.H, 0); ax.axis('off'); ax.set_zorder(10)
    ax.patch.set_alpha(0)
    return ax


def px_axes(fig, x, y, w, h, z=1):
    ax = fig.add_axes([x / K.W, 1 - (y + h) / K.H, w / K.W, h / K.H]); ax.set_zorder(z); ax.patch.set_alpha(0)
    return ax


def active_speaker(si, t):
    dur, _, _, _, lines = S.SCENES[si]
    tot = sum(S.words(l) for _, l in lines); acc = 0.3
    for sp, l in lines:
        d = (dur - 0.6) * S.words(l) / tot
        if t < acc + d:
            return sp
        acc += d
    return lines[-1][0]


def chrome(fig, ov, si, t, headline=True):
    dur, speakers, eyebrow, head, _ = S.SCENES[si]
    if headline:
        ov.text(80, 62, eyebrow, color=LIME, fontsize=15, fontweight='bold', va='center')
        ov.text(80, 112, head, color=INK, fontsize=38, fontweight='bold', va='center', fontfamily='Inter Display')
    act = active_speaker(si, t)
    if len(speakers) == 1:
        boxes = [(speakers[0], 1490, 190, 350, 400)]
    else:
        boxes = [(sp, 1490, 180 + i * 272, 350, 196) for i, sp in enumerate(speakers)]
    for sp, x, y, w, h in boxes:
        on = act in (sp, 'All')
        ov.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0,rounding_size=18', fc='#0F2822', ec=LIME if on else LINE, lw=3 if on else 1.5))
        ov.text(x + w / 2, y + h / 2, 'camera', color='#36574E', fontsize=13, ha='center', va='center')
        name, role = S.TEAM[sp].split(' · ')
        ov.text(x + 4, y + h + 26, name, color=INK, fontsize=19, fontweight='bold', va='center')
        ov.text(x + 4, y + h + 52, role, color=MUTE, fontsize=13.5, va='center')
        if on:
            ov.add_patch(Circle((x + w - 22, y + 22), 7, fc=LIME, ec='none'))
    # chapter bar
    x0, x1, y = 80, 1840, 1046; tot = S.TOTAL; xx = x0
    for j, (d, *_r) in enumerate(S.SCENES):
        wseg = (x1 - x0 - 8 * 8) * d / tot
        ov.add_patch(Rectangle((xx, y), wseg, 6, fc=LINE, ec='none'))
        frac = 1 if j < si else (min(1, t / d) if j == si else 0)
        if frac > 0:
            ov.add_patch(Rectangle((xx, y), wseg * frac, 6, fc=LIME if j == si else '#2F6F55', ec='none'))
        xx += wseg + 8


def draw_players(ax, k, alpha=1.0, ball_trail=True, size=240):
    h, a, b = D['home'][k], D['away'][k], D['ball'][k]
    ax.scatter(h[:, 0], h[:, 1], s=size, c=HOME, edgecolors='white', linewidths=1.6, zorder=6, alpha=alpha)
    ax.scatter(a[:, 0], a[:, 1], s=size, c=AWAY, edgecolors='white', linewidths=1.6, zorder=6, alpha=alpha)
    if ball_trail:
        tr = D['ball'][max(0, k - 12):k + 1]
        ax.plot(tr[:, 0], tr[:, 1], color='white', lw=2, alpha=0.35 * alpha, zorder=7)
    ax.scatter([b[0]], [b[1]], s=95, c='white', edgecolors=NIGHT, linewidths=1.5, zorder=8, alpha=alpha)


def draw_cells(ax, k, alpha=0.55):
    polys = cells(k)
    pc = PolyCollection([p for p, _ in polys], facecolors=[HOME if t == 1 else AWAY for _, t in polys],
                        edgecolors=NIGHT, linewidths=1.2, alpha=alpha, zorder=2)
    ax.add_collection(pc)


def clock(k):
    s = D['time'][k]; return f'{int(s // 60):02d}:{int(s % 60):02d}'


def poss_name(k):
    p = int(D['possession'][k]); return HN if p == 1 else (AN if p == 2 else '–')


def share_bar(ov, x, y, w, share, label=True):
    ov.add_patch(Rectangle((x, y), w * share, 16, fc=HOME, ec='none'))
    ov.add_patch(Rectangle((x + w * share, y), w * (1 - share), 16, fc=AWAY, ec='none'))
    ov.plot([x + w / 2] * 2, [y - 5, y + 21], color=INK, lw=1.2, alpha=0.5)
    if label:
        ov.text(x, y + 40, f'{HN}  {100 * share:.0f}%', color=HOME, fontsize=18, fontweight='bold', va='center')
        ov.text(x + w, y + 40, f'{100 * (1 - share):.0f}%  {AN}', color=AWAY, fontsize=18, fontweight='bold', va='center', ha='right')


def pill(ov, x, y, text, fc=NIGHT2, color=INK, fs=15, ha='left'):
    ov.text(x, y, text, color=color, fontsize=fs, fontweight='bold', va='center', ha=ha,
            bbox=dict(boxstyle='round,pad=0.45,rounding_size=0.8', fc=fc, ec='none'))


def fade(t, a, b):
    return float(K.ease((t - a) / max(b - a, 1e-6)))


# ------------------------------------------------------------------ scenes
def s1(fig, t):
    ax = px_axes(fig, 120, 160, 1300, 858); K.pitch(ax, line='#24443B')
    k = CUT - 1000 + int(t * 12)
    draw_players(ax, k, alpha=0.32, size=200)
    ov = overlay(fig); chrome(fig, ov, SI, t, headline=False)
    a = fade(t, 0.2, 1.4)
    ov.text(110, 330, 'FOOTBALL 4EVER  ·  MIT SPORTS ANALYTICS', color=LIME, fontsize=19, fontweight='bold', alpha=a)
    ov.text(106, 455, 'Can a computer see', color=INK, fontsize=74, fontweight='bold', fontfamily='Inter Display', alpha=a)
    ov.text(106, 555, 'the next 40 seconds', color=INK, fontsize=74, fontweight='bold', fontfamily='Inter Display', alpha=a)
    ov.text(106, 655, 'of football?', color=LIME, fontsize=74, fontweight='bold', fontfamily='Inter Display', alpha=a)
    b = fade(t, 2.0, 3.2)
    ov.text(110, 760, 'Possession · space on the pitch · shots and fouls, forecast from tracking data', color=SOFT, fontsize=22, alpha=b)


def s_challenge(fig, t):
    ax = px_axes(fig, 120, 200, 1300, 858 * 0.95); K.pitch(ax, line='#1E3C34')
    draw_cells(ax, CUT, 0.12); draw_players(ax, CUT, alpha=0.25, size=160)
    ov = overlay(fig); chrome(fig, ov, SI, t)
    cards = [('1', 'Who will have the ball?', 'possession, every frame', 'task'), ('2', 'Who will control the space?', 'pitch control, every frame', 'task'),
             ('3', 'Will there be a shot or a foul?', 'in the next 30 seconds', 'task'), ('?', 'Does running harder buy more space?', 'the question behind task 2', 'q')]
    starts = [3.4, 5.6, 7.8, 10.6]
    for i, (n, q, sub, kind) in enumerate(cards):
        a = fade(t, starts[i], starts[i] + 0.7)
        if a <= 0:
            continue
        x = 110 + (i % 2) * 680; y = 230 + (i // 2) * 370
        ov.add_patch(FancyBboxPatch((x, y), 640, 330, boxstyle='round,pad=0,rounding_size=22', fc=NIGHT2, ec=LIME if kind == 'q' else LINE, lw=2 if kind == 'q' else 1.2, alpha=0.96 * a))
        ov.add_patch(Circle((x + 64, y + 66), 34, fc=LIME if kind == 'task' else GOLD, ec='none', alpha=a))
        ov.text(x + 64, y + 66, n, color=NIGHT, fontsize=26, fontweight='bold', ha='center', va='center', alpha=a)
        ov.text(x + 40, y + 150, q, color=INK, fontsize=25 if len(q) > 30 else 29, fontweight='bold', alpha=a, fontfamily='Inter Display')
        ov.text(x + 40, y + 200, sub, color=SOFT, fontsize=18, alpha=a)
        # tiny illustration
        if i == 0:
            for j, (w_, c) in enumerate(((180, HOME), (240, AWAY), (140, HOME))):
                ov.add_patch(Rectangle((x + 40 + sum((180, 240, 140)[:j]), y + 250), w_, 34, fc=c, ec='none', alpha=a))
        elif i == 1:
            ov.add_patch(Rectangle((x + 40, y + 250), 560 * 0.43, 34, fc=HOME, ec='none', alpha=a)); ov.add_patch(Rectangle((x + 40 + 560 * 0.43, y + 250), 560 * 0.57, 34, fc=AWAY, ec='none', alpha=a))
            ov.text(x + 50, y + 267, '43%', color=INK, fontsize=15, fontweight='bold', va='center', alpha=a); ov.text(x + 590, y + 267, '57%', color=INK, fontsize=15, fontweight='bold', va='center', ha='right', alpha=a)
        elif i == 2:
            pill(ov, x + 40, y + 267, '  shot: yes / no  ', fc='#0F2822', color=LIME, fs=16); pill(ov, x + 300, y + 267, '  foul: yes / no  ', fc='#0F2822', color=LIME, fs=16)
        else:
            for j, h_ in enumerate((40, 70, 100)):
                ov.add_patch(Rectangle((x + 40 + j * 70, y + 290 - h_ * 0.6), 50, h_ * 0.6, fc=GOLD, ec='none', alpha=a * 0.8))
            ov.text(x + 270, y + 262, '→  more space?', color=GOLD, fontsize=20, fontweight='bold', va='center', alpha=a)


def s2(fig, t):
    ax = px_axes(fig, 120, 190, 1300, 858 * 0.955); K.pitch(ax, fill='#0E2620')
    k = min(CUT - 1, CUT - 1000 + int(round(t * 25)))
    draw_players(ax, k)
    ov = overlay(fig); chrome(fig, ov, SI, t)
    pill(ov, 140, 182, f'{HN}', fc=HOME, fs=15); pill(ov, 240, 182, f'{AN}', fc=AWAY, fs=15)
    pill(ov, 1400, 182, f'Ball: {poss_name(k)}   ·   {clock(k)}', ha='right')
    if t > 4:
        pill(ov, 770, 1000, '25 snapshots per second  ·  22 players + the ball', fc='#0F2822', color=SOFT, fs=15, ha='center')


def s3(fig, t):
    ax = px_axes(fig, 120, 215, 1300, 820 * 0.955); K.pitch(ax)
    played = int(round(S.SCENES[SI - 1][0] * 25)); k = CUT - (1000 - played) + int(round(t * (1000 - played) / S.SCENES[SI][0]))
    draw_cells(ax, k, alpha=0.62 * fade(t, 0, 1.5))
    draw_players(ax, k)
    ov = overlay(fig); chrome(fig, ov, SI, t)
    share_bar(ov, 140, 165, 1260, float(D['control'][k, 0]))
    pill(ov, 1400, 1018, f'Ball: {poss_name(k)}   ·   {clock(k)}', ha='right')


def s4(fig, t):
    dur = S.SCENES[SI][0]; T0, T1 = 3.5, dur - 2.5
    tau = 0 if t < T0 else min(1000 - 1, int((t - T0) / (T1 - T0) * 999))
    k = CUT + tau
    ax = px_axes(fig, 70, 235, 840, 555); K.pitch(ax)
    draw_cells(ax, k, 0.62); draw_players(ax, k, size=150)
    ov = overlay(fig); chrome(fig, ov, SI, t)
    if t < T0:
        ov.add_patch(FancyBboxPatch((300, 470), 390, 70, boxstyle='round,pad=0,rounding_size=14', fc=GOLD, ec='none', alpha=0.95))
        ov.text(495, 505, 'PAUSED: what happens next?', color=NIGHT, fontsize=19, fontweight='bold', ha='center', va='center')
    else:
        pill(ov, 900, 812, f'+{tau / 25:4.1f} s   ·   ×1.8 speed', ha='right', fc='#0F2822', color=SOFT)
    share_bar(ov, 70, 190, 840, float(D['control'][k, 0]), label=False)
    ov.text(70, 860, f'{HN} {100 * D["control"][k, 0]:.0f}%', color=HOME, fontsize=19, fontweight='bold')
    ov.text(910, 860, f'{100 * D["control"][k, 1]:.0f}% {AN}', color=AWAY, fontsize=19, fontweight='bold', ha='right')
    # chart
    c = px_axes(fig, 1010, 230, 420, 560, z=2)
    sec = np.arange(1, 1001) / 25
    y, p, r = 100 * P['y_ctrl'][WIN], 100 * P['p_ctrl'][WIN], 100 * P['last_ctrl'][WIN]
    c.set_xlim(0, 40); c.set_ylim(15, 70)
    for v in (20, 30, 40, 50, 60, 70):
        c.axhline(v, color=LINE, lw=0.8, zorder=0)
    c.tick_params(colors=MUTE, labelsize=13, length=0)
    c.set_xticks([0, 10, 20, 30, 40]); c.set_xticklabels(['now', '+10 s', '+20 s', '+30 s', '+40 s'])
    c.set_yticks([20, 30, 40, 50, 60, 70]); c.set_yticklabels([f'{v}%' for v in (20, 30, 40, 50, 60, 70)])
    for sp in c.spines.values():
        sp.set_visible(False)
    c.plot(sec, r, color=MUTE, lw=2, ls=(0, (5, 4)))
    nf = int(1000 * fade(t, 0.4, 3.2))
    c.plot(sec[:max(nf, 1)], p[:max(nf, 1)], color=LIME, lw=4)
    if t >= T0:
        c.plot(sec[:tau + 1], y[:tau + 1], color='white', lw=3)
        c.axvline(sec[tau], color=SOFT, lw=1, alpha=0.5)
        c.scatter([sec[tau]], [y[tau]], s=60, c='white', zorder=5)
    ov.text(1010, 205, f'{HN}’s share of the pitch', color=INK, fontsize=17, fontweight='bold')
    for (x, y, col, ls, lab, bold) in ((1010, 850, LIME, '-', 'our forecast', True), (1200, 850, INK, '-', 'what happened', True), (1010, 884, MUTE, (0, (4, 3)), '“nothing changes”', False)):
        ov.plot([x, x + 30], [y, y], color=col, lw=3.5, ls=ls)
        ov.text(x + 40, y, lab, color=col, fontsize=15, fontweight='bold' if bold else 'normal', va='center')
    if t > T1:
        a = fade(t, T1, T1 + 0.8)
        ov.add_patch(FancyBboxPatch((70, 920), 1360, 82, boxstyle='round,pad=0,rounding_size=16', fc=NIGHT2, ec='none', alpha=a))
        ov.text(100, 961, 'Over six matches it had never seen: about 1/5 fewer mistakes than “nothing changes”', color=INK, fontsize=21, fontweight='bold', va='center', alpha=a)


def timeline(ov, x, y, w, h, lab, cols, reveal, label, marks=(), mark_col=INK):
    ov.text(x - 24, y + h / 2, label, color=INK, fontsize=19, fontweight='bold', ha='right', va='center')
    ov.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0,rounding_size=8', fc=NIGHT2, ec='none'))
    n = int(1000 * reveal)
    if n <= 0:
        return
    seg = np.r_[0, np.where(lab[1:n] != lab[:n - 1])[0] + 1, n]
    for a, b in zip(seg[:-1], seg[1:]):
        ov.add_patch(Rectangle((x + w * a / 1000, y), w * (b - a) / 1000, h, fc=HOME if lab[a] == 1 else AWAY, ec='none'))
    for f, txt in marks:
        if f < n:
            ov.plot([x + w * f / 1000] * 2, [y - 8, y + h + 8], color=mark_col, lw=2.5)
            ov.text(x + w * f / 1000, y - 18, txt, color=mark_col, fontsize=14, fontweight='bold', ha='center')


def s5(fig, t):
    ov = overlay(fig); chrome(fig, ov, SI, t)
    x, w = 420, 1000
    rv = fade(t, 0.5, 9.0)
    ov.text(x, 205, f'Who has the ball over the next 40 seconds  ·  {CLOCK_P}', color=SOFT, fontsize=17)
    ov.text(x + 620, 205, f'■ {HN}', color=HOME, fontsize=17, fontweight='bold'); ov.text(x + 730, 205, f'■ {AN}', color=AWAY, fontsize=17, fontweight='bold')
    y, p, l = P['y_poss'][WIN_P], P['p_poss'][WIN_P], P['last_poss'][WIN_P]
    timeline(ov, x, 270, w, 54, None, None, 0, '')
    timeline(ov, x, 270, w, 54, y, None, rv, 'What happened', [(8, '+0.3 s')])
    timeline(ov, x, 375, w, 54, p, None, rv, 'Our forecast', [(104, '+4.1 s')], mark_col=LIME)
    timeline(ov, x, 480, w, 54, l, None, rv, '“Same team keeps it”')
    for i, s_ in enumerate(['now', '+10 s', '+20 s', '+30 s', '+40 s']):
        ov.text(x + w * i / 4, 560, s_, color=MUTE, fontsize=13, ha='center')
    if t > 8.5:
        pill(ov, x, 610, f'Turnover called within 4 seconds  ·  frames right {100 * (p == y).mean():.0f}% vs {100 * (l == y).mean():.0f}%', fc=LIME, color=NIGHT, fs=17)
    # how sure
    a = fade(t, 10.5, 11.5)
    if a > 0:
        yy, pp = P['y_poss'], P['p_poss']
        bands = [('0–10 s', 'the next touch'), ('10–20 s', 'the attack'), ('20–30 s', 'football’s rhythm'), ('30–40 s', 'football’s rhythm')]
        ov.text(80, 705, 'Our forecast, second by second: frames called right on six unseen matches', color=INK, fontsize=21, fontweight='bold', alpha=a)
        for i, (lab, wd) in enumerate(bands):
            xx = 80 + i * 342; v = float((pp[:, 250 * i:250 * (i + 1)] == yy[:, 250 * i:250 * (i + 1)]).mean())
            g = fade(t, 11 + 0.6 * i, 12.4 + 0.6 * i)
            ov.add_patch(FancyBboxPatch((xx, 750), 318, 150, boxstyle='round,pad=0,rounding_size=14', fc=NIGHT2, ec='none', alpha=a))
            ov.text(xx + 22, 780, lab, color=SOFT, fontsize=16, fontweight='bold', va='center', alpha=a)
            ov.text(xx + 22, 824, f'{100 * v * g:.0f}%', color=INK, fontsize=34, fontweight='bold', va='center', alpha=a, fontfamily='Inter Display')
            ov.text(xx + 140, 826, wd, color=LIME, fontsize=15, fontweight='bold', va='center', alpha=a * g)
            ov.add_patch(Rectangle((xx + 22, 868), 274 * v * g, 10, fc=LIME, ec='none', alpha=a))
            ov.add_patch(Rectangle((xx + 22 + 274 * v * g, 868), 274 * (1 - v * g), 10, fc=LINE, ec='none', alpha=a))


def s6(fig, t):
    ax = px_axes(fig, 100, 205, 1330, 879 * 0.95); K.pitch(ax)
    z = FI['turnover_within_5s_pct']['by_zone']
    thirds = [(-52.5, z['own third'], '1 in 5', 'own third'), (-17.5, z['middle third'], '1 in 3', 'middle third'), (17.5, z['final third'], '1 in 2', 'final third')]
    phase2 = fade(t, 10.0, 11.0)
    for i, (x0, v, big, name) in enumerate(thirds):
        a = fade(t, 1 + 2.2 * i, 2.2 + 2.2 * i) * (1 - 0.7 * phase2)
        ax.add_patch(Rectangle((x0, -34), 35, 68, fc=HOME, ec='none', alpha=0.08 + 0.55 * a * v / z['final third'], zorder=1))
        ax.text(x0 + 17.5, 6, big, color=INK, fontsize=56, fontweight='bold', ha='center', va='center', alpha=a, zorder=5, fontfamily='Inter Display')
        ax.text(x0 + 17.5, -6, f'{v:.0f}% lost within 5 s', color=SOFT, fontsize=18, ha='center', va='center', alpha=a, zorder=5)
        ax.text(x0 + 17.5, -28, name, color=MUTE, fontsize=16, ha='center', va='center', alpha=a, zorder=5)
    ax.add_patch(FancyArrow(-12, 30.5, 24, 0, width=0.6, head_width=2.6, head_length=3, color=LIME, alpha=1 - phase2, zorder=5))
    ax.text(0, 26.5, 'attacking direction', color=LIME, fontsize=14, ha='center', alpha=1 - phase2, zorder=5)
    ov = overlay(fig); chrome(fig, ov, SI, t)
    if phase2 > 0:
        o = FI['turnover_within_5s_pct']['by_opponents_within_5m']
        cards = [('no opponent', 'within 5 m', o['0'], '1 in 5', 0), ('one opponent', 'within 5 m', o['1'], '2 in 5', 1), ('two or more', 'within 5 m', o['2+'], '1 in 2', 2)]
        for i, (a1, a2, v, big, n) in enumerate(cards):
            g = fade(t, 10.5 + 1.6 * i, 11.5 + 1.6 * i)
            x = 150 + i * 430
            ov.add_patch(FancyBboxPatch((x, 380), 390, 400, boxstyle='round,pad=0,rounding_size=20', fc=NIGHT2, ec=LINE, lw=1.5, alpha=g))
            # mini illustration
            cx, cy = x + 195, 500
            ov.add_patch(Circle((cx, cy), 14, fc='white', ec='none', alpha=g))
            ov.add_patch(Circle((cx, cy), 70, fc='none', ec=MUTE, lw=1.2, ls='--', alpha=g))
            for j in range(n):
                ang = np.pi * (0.25 + 0.5 * j)
                ov.add_patch(Circle((cx + 48 * np.cos(ang), cy - 48 * np.sin(ang)), 16, fc=AWAY, ec='white', lw=1.5, alpha=g))
            ov.add_patch(Circle((cx - 40, cy + 30), 16, fc=HOME, ec='white', lw=1.5, alpha=g))
            ov.text(cx, 630, big, color=INK, fontsize=38, fontweight='bold', ha='center', va='center', alpha=g, fontfamily='Inter Display')
            ov.text(cx, 685, f'{a1} {a2}', color=SOFT, fontsize=17, ha='center', va='center', alpha=g)
            ov.text(cx, 722, f'{v:.0f}% lost within 5 s', color=MUTE, fontsize=15, ha='center', va='center', alpha=g)


def s7(fig, t):
    tr = FI['transition']; xs = np.array(tr['seconds'], float); ys = np.array(tr['share_of_winning_team_pct'])
    xf = np.linspace(-5, 15, 400); yf = np.interp(xf, xs, ys)
    c = px_axes(fig, 170, 220, 1220, 690, z=2)
    c.set_xlim(-5, 15.5); c.set_ylim(39, 55)
    for v in (40, 45, 50, 55):
        c.axhline(v, color=LINE, lw=0.8, zorder=0)
    c.axhline(50, color=MUTE, lw=1.3, ls=(0, (5, 4)))
    c.axvline(0, color=GOLD, lw=2.5)
    c.tick_params(colors=MUTE, labelsize=15, length=0)
    c.set_xticks([-5, 0, 5, 10, 15]); c.set_xticklabels(['−5 s', 'ball won', '+5 s', '+10 s', '+15 s'])
    c.set_yticks([40, 45, 50, 55]); c.set_yticklabels(['40%', '45%', '50%', '55%'])
    for sp in c.spines.values():
        sp.set_visible(False)
    n = max(2, int(400 * fade(t, 0.5, 9.5)))
    c.plot(xf[:n], yf[:n], color=LIME, lw=5)
    c.scatter([xf[n - 1]], [yf[n - 1]], s=120, c=LIME, zorder=5)
    c.text(14.9, 50.4, 'half the pitch', color=MUTE, fontsize=14, ha='right')
    ov = overlay(fig); chrome(fig, ov, SI, t)
    ov.text(170, 200, 'Share of the pitch owned by the team that just won the ball (average of 427 turnovers)', color=SOFT, fontsize=17)
    im = int(np.argmin(ys))
    if xf[n - 1] > xs[im] + 0.3:
        a = fade(t, 4.0, 5.0)
        c.annotate(f'lowest: {ys[im]:.0f}%\n1 s after winning it', (xs[im], ys[im]), (xs[im] + 1.6, 40.2), color=INK, fontsize=17, fontweight='bold',
                   arrowprops=dict(arrowstyle='-', color=SOFT, lw=1.2), alpha=a)
    cross = xf[(xf > 1) & (yf >= 50)]
    if len(cross) and xf[n - 1] > cross[0] + 0.3:
        a = fade(t, 7.5, 8.5)
        c.annotate('back to half\nafter ~8 seconds', (cross[0], 50), (cross[0] + 1.8, 45.5), color=INK, fontsize=17, fontweight='bold',
                   arrowprops=dict(arrowstyle='-', color=SOFT, lw=1.2), alpha=a)


def s8(fig, t):
    ov = overlay(fig); chrome(fig, ov, SI, t)
    st = EA['states']
    rows = [('All moments', 'all moments'), ('Ball in the final third', 'ball in the final third'), ('Ball in the box', 'ball in the box'),
            ('3+ attackers in the box', '3+ attackers in the box'), ('4+ attackers in the box', '4+ attackers in the box')]
    x0, y0, wmax = 80, 250, 520
    ov.text(x0, 205, 'Chance of a shot in the next 30 seconds', color=INK, fontsize=21, fontweight='bold')
    g = fade(t, 0.5, 4.5)
    for i, (lab, key) in enumerate(rows):
        v = 100 * st[key]['shot_rate']; y = y0 + i * 92
        ov.text(x0, y + 12, lab, color=SOFT, fontsize=16, va='center')
        ov.add_patch(Rectangle((x0, y + 32), wmax, 30, fc=NIGHT2, ec='none'))
        ov.add_patch(Rectangle((x0, y + 32), wmax * v / 60 * g, 30, fc=LIME if i == 4 else GRASS, ec='none'))
        ov.text(x0 + wmax * v / 60 * g + 12, y + 47, f'{v * g:.0f}%', color=INK, fontsize=18, fontweight='bold', va='center')
    xl = x0 + wmax * 50 / 60
    ov.plot([xl, xl], [y0 + 20, y0 + 5 * 92 + 10], color=HOME, lw=2.5, ls=(0, (5, 4)))
    ov.text(xl, y0 + 5 * 92 + 40, 'needed to call “yes”: 50%', color=HOME, fontsize=16, fontweight='bold', ha='center')
    a = fade(t, 8.5, 9.5)
    if a > 0:
        x = 800
        ov.add_patch(FancyBboxPatch((x, 190), 630, 700, boxstyle='round,pad=0,rounding_size=22', fc=NIGHT2, ec='none', alpha=a))
        ov.text(x + 40, 250, 'Does running harder buy space?', color=INK, fontsize=24, fontweight='bold', alpha=a)
        ov.text(x + 40, 420, 'No.', color=LIME, fontsize=120, fontweight='bold', alpha=fade(t, 9.5, 10.5), fontfamily='Inter Display')
        lines = [('Team Tech 1', 'more work without the ball came with less space'), ('Team Tech 2', 'running data improved 0 of 16 forecasts'),
                 ('Final project', 'under 1.3 points of space per extra SD of effort, sign flips by match')]
        for i, (h, d) in enumerate(lines):
            g2 = fade(t, 10.5 + 1.2 * i, 11.5 + 1.2 * i)
            ov.text(x + 40, 580 + i * 95, h, color=LIME, fontsize=17, fontweight='bold', alpha=g2)
            ov.text(x + 40, 616 + i * 95, d, color=INK, fontsize=17.5, alpha=g2)


def s9(fig, t):
    ax = px_axes(fig, 120, 160, 1300, 858); K.pitch(ax, line='#1E3C34')
    draw_cells(ax, CUT + 999, 0.18)
    ov = overlay(fig); chrome(fig, ov, SI, t)
    rows = [('1', 'Space: forecast 40 seconds ahead.'), ('2', 'The ball: the next touch, then the rhythm.'), ('3', 'Position beats running harder.')]
    for i, (n, txt) in enumerate(rows):
        a = fade(t, 0.4 + 1.3 * i, 1.4 + 1.3 * i)
        y = 300 + i * 140
        ov.add_patch(Circle((130, y), 36, fc=LIME, ec='none', alpha=a))
        ov.text(130, y, n, color=NIGHT, fontsize=30, fontweight='bold', ha='center', va='center', alpha=a)
        ov.text(195, y, txt, color=INK, fontsize=42, fontweight='bold', va='center', alpha=a, fontfamily='Inter Display')
    a = fade(t, 5.0, 6.0)
    ov.text(80, 790, 'FOOTBALL 4EVER', color=LIME, fontsize=56, fontweight='bold', alpha=a, fontfamily='Inter Display')
    ov.text(84, 862, 'Slav Stefanov  ·  Santosh Singh  ·  Marc Cabañas', color=INK, fontsize=24, alpha=a)
    ov.text(84, 910, 'MIT Sports Analytics  ·  data: official German league tracking (DFL)', color=MUTE, fontsize=18, alpha=a)


SCN = [s1, s_challenge, s2, s3, s4, s5, s6, s7, s8, s9]


def caption(fig, tt):
    for a, b, sp, txt in CAPS:
        if a <= tt <= b:
            ov = fig.axes[-1] if fig.axes else overlay(fig)
            ov = overlay(fig)
            label = '' if sp == 'All' else sp.upper() + '   '
            ov.text(760, 1000, label + txt, color=INK, fontsize=24, fontweight='bold', ha='center', va='center', zorder=20,
                    bbox=dict(boxstyle='round,pad=0.5,rounding_size=0.6', fc='#061410', ec='none', alpha=0.88))
            return


def frame(i, t):
    global SI
    SI = i
    fig = K.new_fig(); SCN[i](fig, t)
    if CAPTIONS:
        caption(fig, S.STARTS[i] + t)
    # gentle fade from/to black at the very start and end
    rgb = K.fig_rgb(fig); K.plt.close(fig)
    tot0 = S.STARTS[i] + t
    f = min(1.0, tot0 / 0.6, (S.TOTAL - tot0) / 0.8)
    return (rgb * max(0.0, f)).astype(np.uint8) if f < 1 else rgb


def render(i):
    dur = S.SCENES[i][0]; enc = K.Encoder(f'{OUT}/scene_{i + 1}{"_cc" if CAPTIONS else ""}.mp4', FPS)
    for n in range(int(dur * FPS)):
        enc.write(frame(i, n / FPS))
    enc.close(); print('scene', i + 1, 'done', flush=True)


if __name__ == '__main__':
    cmd = sys.argv[1]
    if cmd == 'frames':
        from PIL import Image
        CAPTIONS = '--cc' in sys.argv
        picks = [(0, 4), (1, 13), (2, 10), (3, 12), (4, 1.5), (4, 18), (5, 9.5), (5, 17), (6, 7), (6, 16), (7, 12), (8, 6), (8, 15), (9, 9)]
        for i, t in picks:
            Image.fromarray(frame(i, t)).save(f'{OUT}/key_{i + 1}_{t}.png')
        print('frames done')
    elif cmd in ('render', 'render_cc'):
        CAPTIONS = cmd == 'render_cc'
        for a in sys.argv[2:]:
            render(int(a) - 1)
    elif cmd == 'join':
        for suf, name in (('', 'Football4Ever_public_video.mp4'), ('_cc', 'Football4Ever_public_video_captioned.mp4')):
            with open(f'{OUT}/list{suf}.txt', 'w') as f:
                for i in range(len(SCN)):
                    f.write(f"file 'scene_{i + 1}{suf}.mp4'\n")
            os.system(f'cd {OUT} && ffmpeg -y -loglevel error -f concat -safe 0 -i list{suf}.txt -c copy {name}')
        S.srt(f'{OUT}/Football4Ever_public_video.srt')
        print('joined')
