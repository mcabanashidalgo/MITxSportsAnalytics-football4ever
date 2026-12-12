"""README charts (Datawrapper look). Run from the repository root: python pipeline/readme_figures.py"""
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Circle

B, O, G, R, D = '#1F6FB5', '#E8812C', '#6B7280', '#CFD4DA', '#191919'
plt.rcParams.update({'font.family': ['Helvetica', 'Arial', 'Liberation Sans', 'DejaVu Sans'], 'font.size': 11})
c = np.load('results/lomo_curves.npz')
res = json.load(open('results/lomo_results.json'))
t = np.arange(1, 41)


def base(title, sub, size=(8, 4.6), top=0.83, left=0.07):
    fig, ax = plt.subplots(figsize=size)
    fig.subplots_adjust(left=left, right=0.96, top=top, bottom=0.14)
    fig.text(0.02, 0.965, title, fontsize=14.5, fontweight='bold', va='top', color=D)
    fig.text(0.02, 0.895, sub, fontsize=10.5, va='top', color=G)
    for s in ('top', 'right', 'left'):
        ax.spines[s].set_visible(False)
    ax.spines['bottom'].set_color(D)
    ax.tick_params(length=0, colors=G)
    ax.yaxis.grid(True, color=R, lw=0.6)
    ax.set_axisbelow(True)
    return fig, ax


def save(fig, name):
    fig.savefig(f'figures/readme/{name}.png', dpi=220, facecolor='white')
    plt.close(fig)


def seconds(ax):
    ax.set_xticks([1, 10, 20, 30, 40], ['1s', '10s', '20s', '30s', '40s'])
    ax.set_xlabel('Seconds ahead', color=G)


ours, rep = c['control_mae_ours'], c['control_mae_repeat']
fig, ax = base('Our pitch control forecast beats "nothing changes"', 'Average error in points of pitch share. Lower is better')
ax.plot(t, rep, color=G, lw=1.8, ls='--')
ax.plot(t, ours, color=B, lw=2.6)
for y, col, lab, off in ((rep, G, 'Nothing changes', 9), (ours, B, 'Our forecast', -17)):
    ax.plot(40, y[-1], 'o', color=col, ms=5)
    ax.annotate(f'{y[-1]:.1f}', (40, y[-1]), xytext=(0, off), textcoords='offset points', ha='center', color=col, fontweight='bold')
    ax.annotate(lab, (28, y[27]), xytext=(0, 12 if col == G else -20), textcoords='offset points', ha='center', color=col, fontweight='bold')
ax.set_xlim(1, 42); ax.set_ylim(0, rep.max() * 1.15); seconds(ax)
save(fig, 'control_error')

a, r = 100 * c['possession_accuracy_ours'], 100 * c['possession_accuracy_repeat']
fig, ax = base('Who will have the ball gets hard to call quickly', 'Share of frames with the right team')
ax.plot(t, r, color=G, lw=1.8, ls='--')
ax.plot(t, a, color=B, lw=2.6)
ax.annotate('Our forecast', (6, a[5]), xytext=(30, 22), textcoords='offset points', color=B, fontweight='bold', arrowprops=dict(arrowstyle='-', color=B))
ax.annotate('Same team keeps it', (8, r[7]), xytext=(-45, -40), textcoords='offset points', color=G, fontweight='bold', arrowprops=dict(arrowstyle='-', color=G))
for s in (1, 10, 40):
    ax.plot(s, a[s - 1], 'o', color=B, ms=5)
    ax.annotate(f'{a[s-1]:.0f}%', (s, a[s - 1]), xytext=(3, 7), textcoords='offset points', color=B, fontweight='bold')
ax.set_xlim(1, 42); ax.set_ylim(50, 102); ax.set_yticks(range(50, 101, 10), [f'{v}%' for v in range(50, 101, 10)]); seconds(ax)
save(fig, 'possession_accuracy')

names = {'J03WMX': 'Köln v Bayern', 'J03WOH': 'Düsseldorf v Regensburg', 'J03WOY': 'Düsseldorf v Rostock',
         'J03WPY': 'Düsseldorf v Nürnberg', 'J03WQQ': 'Düsseldorf v St. Pauli', 'J03WR9': 'Düsseldorf v Kaiserslautern'}
bm = res['by_match']
o = [np.mean(bm[m]['control_mae']) for m in names]
n = [np.mean(bm[m]['control_mae_repeat']) for m in names]
fig, ax = base('Error is lower in all six unseen matches', 'Pitch control error, average of the four 10s bands, in points of pitch share', left=0.27)
y = np.arange(6)
ax.yaxis.grid(False); ax.spines['bottom'].set_visible(False); ax.set_xticks([])
ax.barh(y - 0.19, o, 0.36, color=B); ax.barh(y + 0.19, n, 0.36, color=R)
for i in range(6):
    ax.text(o[i] + 0.12, i - 0.19, f'{o[i]:.1f}', va='center', color=B, fontweight='bold', fontsize=10)
    ax.text(n[i] + 0.12, i + 0.19, f'{n[i]:.1f}  nothing changes' if i == 0 else f'{n[i]:.1f}', va='center', color=G, fontsize=10)
ax.text(o[0] + 0.9, -0.19, 'our forecast', va='center', color=B, fontsize=10, fontweight='bold')
ax.set_yticks(y, list(names.values())); ax.invert_yaxis(); ax.set_xlim(0, max(n) * 1.3)
save(fig, 'control_by_match')

p = 'public_data/firstHalf.npz'
d = np.load(p, allow_pickle=False)
k = int(np.argmin(np.abs(d['time'] - 600)))
while not (d['active'][k] and np.ravel(d['possession'][k])[0] in (1, 2)):
    k += 25
H, A, ball = d['home'][k], d['away'][k], d['ball'][k][:2]
H, A = H[np.isfinite(H).all(1)], A[np.isfinite(A).all(1)]
x0, x1, y0, y1 = np.ravel(d['pitch_bounds'])[:4]
shift = np.array([(x0 + x1) / 2, (y0 + y1) / 2]); H, A, ball = H - shift, A - shift, ball - shift
home_has = np.ravel(d['possession'][k])[0] == 1
P, Q = (H, A) if home_has else (A, H)
# team on the ball attacks to the right
if Q[np.argmax(np.abs(Q[:, 0])), 0] < 0:
    P, Q, ball = -P, -Q, -ball
gx, gy = np.meshgrid(np.linspace(-52.5, 52.5, 1051), np.linspace(-34, 34, 681))
g = np.stack([gx, gy], -1)
dp = ((g[:, :, None] - P) ** 2).sum(-1).min(-1); dq = ((g[:, :, None] - Q) ** 2).sum(-1).min(-1)
mine = dp < dq
share = 100 * mine.mean()
teams = ('Köln', 'Bayern') if home_has else ('Bayern', 'Köln')
fig = plt.figure(figsize=(8, 5.9)); ax = fig.add_axes([0.02, 0.02, 0.96, 0.8])
fig.text(0.02, 0.97, 'Pitch control: who reaches each spot first', fontsize=14.5, fontweight='bold', va='top')
fig.text(0.02, 0.915, f'{teams[0]} (on the ball, {share:.0f}%)', color=B, fontweight='bold', va='top')
fig.text(0.38, 0.915, f'{teams[1]} ({100-share:.0f}%)', color=O, fontweight='bold', va='top')
fig.text(0.98, 0.915, f'{teams[0]} attacks  →', color=G, va='top', ha='right')
ax.set_facecolor('#F2F3F5')
ax.imshow(np.where(mine[..., None], matplotlib.colors.to_rgba('#A9CBE8'), matplotlib.colors.to_rgba('#FCE7D3')), extent=(-52.5, 52.5, -34, 34), origin='lower')
kw = dict(fill=False, ec='#8A9099', lw=1)
for patch in [Rectangle((-52.5, -34), 105, 68, **kw), Circle((0, 0), 9.15, **kw), Rectangle((-52.5, -20.16), 16.5, 40.32, **kw), Rectangle((36, -20.16), 16.5, 40.32, **kw)]:
    ax.add_patch(patch)
ax.plot([0, 0], [-34, 34], color='#8A9099', lw=1)
ax.scatter(*P.T, s=75, c=B, ec='white', zorder=3); ax.scatter(*Q.T, s=75, c=O, ec='white', zorder=3)
ax.scatter(*ball, s=30, c=D, ec='white', zorder=4)
ax.set_xlim(-53.5, 53.5); ax.set_ylim(-35, 35); ax.set_aspect('equal'); ax.axis('off')
save(fig, 'pitch_control')
print(share, teams, d['time'][k])
