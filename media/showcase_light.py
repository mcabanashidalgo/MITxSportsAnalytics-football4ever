"""Light-theme showcase (the deck's look): one held-out moment, forecast against reality for all three tasks.
python media/showcase_light.py  ->  media/figures/showcase_light.png"""
import os
import numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.collections import PolyCollection
import kit as K

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(REPO, 'media', 'figures'); os.makedirs(OUT, exist_ok=True)
MATCH, HALF, CUT, WIN, CLOCK = 'J03WMX', 'firstHalf', 27790, 207, '18:31'
SHOT, FOUL = 0.10, 0.17          # held-out EventModel.forecast at this cutoff (shot_any_30, foul_any_30); neither happened
INK, SOFT, LINE, BLUE, ORANGE, NAVY = '#1F2933', '#4B5563', '#CFD4DA', '#1F6FB5', '#E8812C', '#0B3A66'
HC, AC = ORANGE, BLUE            # Köln orange, Bayern blue (as in the deck)
D = K.load(MATCH, HALF); P = np.load(os.path.join(REPO, 'results', 'lomo_predictions.npz'))
HN, AN = K.TEAMS[MATCH]
plt.rcParams['font.family'] = 'DejaVu Sans'


def main():
    y, p, l = P['y_poss'][WIN], P['p_poss'][WIN], P['last_poss'][WIN]
    onball = 1 if l[0] == 1 else 2
    home, away, ball = D['home'][CUT].copy(), D['away'][CUT].copy(), D['ball'][CUT].copy()
    gk = home[np.isfinite(home).all(1)]; flip = gk[np.argmax(np.abs(gk[:, 0])), 0] < 0   # Köln keeper on the left -> Köln attacks right
    team_att_right = flip if onball == 1 else not flip
    s = 1 if team_att_right else -1                                      # rotate so the team on the ball attacks to the right
    home[:, :2] *= s; away[:, :2] *= s; ball[:2] *= s
    fig = plt.figure(figsize=(24, 8.5), dpi=100, facecolor='white')
    ax = fig.add_axes([0.015, 0.2, 0.33, 0.62]); ax.set_xlim(-53.5, 53.5); ax.set_ylim(-35, 35); ax.set_aspect('equal'); ax.axis('off')
    polys = K.cells(home, away)
    ax.add_collection(PolyCollection([q for q, _ in polys], facecolors=['#F5C49A' if t == 1 else '#B3D1EA' for _, t in polys], edgecolors='white', linewidths=1.2, zorder=1))
    K.pitch(ax, line='#7A8691', lw=1.4)
    for arr, c in ((home, HC), (away, AC)):
        ax.scatter(arr[:, 0], arr[:, 1], s=170, c=c, edgecolors='white', linewidths=1.4, zorder=6)
    ax.scatter([ball[0]], [ball[1]], s=60, c=INK, edgecolors='white', zorder=7)
    team = HN if onball == 1 else AN
    fig.text(0.017, 0.9, f'At the cutoff: {team} on the ball, {HN} owns {100 * D["control"][CUT, 0]:.0f}% of the pitch', color=SOFT, fontsize=15)
    fig.text(0.017, 0.155, f'→   {team} attacking', color=BLUE if onball == 2 else ORANGE, fontsize=15, fontweight='bold')
    fig.text(0.02, 0.05, f'Each cell is the space a player reaches first (Voronoi).\nOrange = {HN}, blue = {AN}.', color=SOFT, fontsize=13, linespacing=1.6)
    # Task 1
    a = fig.add_axes([0.45, 0.42, 0.22, 0.4]); a.axis('off')
    def bars(yy, lab, name, marks):
        seg = np.r_[0, np.where(lab[1:] != lab[:-1])[0] + 1, 1000]
        for s0, s1 in zip(seg[:-1], seg[1:]):
            a.add_patch(Rectangle((s0 / 25, yy), (s1 - s0) / 25, 0.62, fc=HC if lab[s0] == 1 else AC, ec='none'))
        a.text(-1, yy + 0.31, name, color=INK, fontsize=15, fontweight='bold', ha='right', va='center')
        for f, txt in marks:
            a.plot([f / 25] * 2, [yy - 0.08, yy + 0.7], color=INK, lw=2.2)
            a.text(f / 25, yy + 0.8, txt, color=INK, fontsize=12.5, fontweight='bold', ha='center')
    ch = lambda v: list(np.where(np.diff(v) != 0)[0] + 1)
    bars(2.4, y, 'What happened', [(f, f'+{f / 25:.1f} s') for f in ch(y) if f < 990])
    bars(1.2, p, 'Our forecast', [(f, f'+{f / 25:.1f} s') for f in ch(p) if f < 990])
    bars(0.0, l, 'Same team keeps it', [])
    for i, t in enumerate(['now', '+10 s', '+20 s', '+30 s', '+40 s']):
        a.text(10 * i, -0.45, t, color=SOFT, fontsize=13, ha='center', va='top')
    a.set_xlim(0, 40); a.set_ylim(-0.9, 3.4)
    fig.text(0.37, 0.93, 'TASK 1 · WHO HAS THE BALL', color=NAVY, fontsize=15, fontweight='bold')
    fig.text(0.37, 0.25, f'Turnover called within 4 s.  Frames right: {100 * (p == y).mean():.0f}% vs {100 * (l == y).mean():.0f}% for “same team keeps it”', color=INK, fontsize=15)
    fig.text(0.37, 0.205, f'■ {HN}', color=HC, fontsize=15, fontweight='bold'); fig.text(0.41, 0.205, f'■ {AN}', color=AC, fontsize=15, fontweight='bold')
    # Task 2
    c = fig.add_axes([0.74, 0.3, 0.245, 0.55])
    for sp in c.spines.values():
        sp.set_visible(False)
    c.tick_params(colors=SOFT, labelsize=13, length=0)
    sec = np.arange(1, 1001) / 25
    yc, pc, lc = 100 * P['y_ctrl'][WIN], 100 * P['p_ctrl'][WIN], 100 * P['last_ctrl'][WIN]
    for v in (10, 20, 30, 40, 50):
        c.axhline(v, color=LINE, lw=0.9, zorder=0)
    c.plot(sec, lc, color='#8A949E', lw=2, ls=(0, (5, 4)), label='“nothing changes”')
    c.plot(sec, yc, color=INK, lw=2.4, label='what happened')
    c.plot(sec, pc, color=NAVY, lw=3.6, label='our forecast')
    c.set_xlim(0, 40); c.set_ylim(5, 55); c.set_xticks([0, 10, 20, 30, 40]); c.set_xticklabels(['now', '+10 s', '+20 s', '+30 s', '+40 s'])
    c.set_yticks([10, 20, 30, 40, 50]); c.set_yticklabels([f'{v}%' for v in (10, 20, 30, 40, 50)])
    c.legend(loc='upper left', frameon=False, fontsize=13, labelcolor=INK)
    fig.text(0.715, 0.93, f'TASK 2 · {HN.upper()}’S SHARE OF THE PITCH', color=NAVY, fontsize=15, fontweight='bold')
    fig.text(0.715, 0.205, f'Average error {np.abs(pc - yc).mean():.1f} points vs {np.abs(lc - yc).mean():.1f} for “nothing changes”', color=INK, fontsize=15)
    # Task 3
    fig.text(0.385, 0.115, 'TASK 3 · SHOT OR FOUL IN THE NEXT 30 S', color=NAVY, fontsize=15, fontweight='bold')
    fig.text(0.385, 0.05, f'P(shot) {100 * SHOT:.0f}%  →  “no”      P(foul) {100 * FOUL:.0f}%  →  “no”      What happened: neither   ✓ ✓   (+6 points)', color=INK, fontsize=19, fontweight='bold')
    fig.savefig(os.path.join(OUT, 'showcase_light.png'), facecolor='white'); plt.close(fig)
    print('saved')


if __name__ == '__main__':
    main()
