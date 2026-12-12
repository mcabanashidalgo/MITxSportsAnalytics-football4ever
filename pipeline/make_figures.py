"""Figures for the README, slides and executive summary (from results/ written by evaluate_lomo.py).
Usage: python make_figures.py --results ../results --data DATA_DIR --out ../figures"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Polygon, Rectangle, Circle, Arc  # noqa: E402
from scipy.spatial import Voronoi  # noqa: E402
import sys  # noqa: E402
sys.path.insert(0, str(Path(__file__).resolve().parent))
from voronoi_exact import _clip  # noqa: E402

# validated palette (dataviz reference instance): dark steps on #191919, light steps on white
DARK = dict(bg='#191919', text='#efefef', muted='#9c9c9c', grid='#383838', ours='#338ced', repeat='#e76624', kit='#00a888')
LIGHT = dict(bg='#ffffff', text='#191919', muted='#666666', grid='#e6e6e6', ours='#257de0', repeat='#f47230', kit='#00b894')
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 11, 'axes.titleweight': 'bold'})


def style(ax, P):
    ax.set_facecolor(P['bg'])
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    for s in ('left', 'bottom'):
        ax.spines[s].set_color(P['grid'])
    ax.tick_params(colors=P['muted'], length=0)
    ax.yaxis.grid(True, color=P['grid'], lw=0.8); ax.set_axisbelow(True)
    ax.xaxis.label.set_color(P['muted']); ax.yaxis.label.set_color(P['muted'])


def label_end(ax, x, y, text, color, P, dy=0.0):
    ax.plot([x], [y], 'o', ms=6, color=color, mec=P['bg'], mew=2)
    ax.text(x + 0.8, y + dy, text, color=P['text'], va='center', fontsize=10.5)


def control_curve(res, curves, out, P, name, size=(8.6, 4.6), titles=True):
    t = np.arange(1, 41)
    fig, ax = plt.subplots(figsize=size, facecolor=P['bg']); style(ax, P)
    series = [('control_mae_repeat', P['repeat'], 'Assume nothing changes'), ('control_mae_kit', P['kit'], 'Course baseline'),
              ('control_mae_ours', P['ours'], 'Our forecast')]
    for key, col, lab in series:
        if key in curves:
            ax.plot(t, curves[key], color=col, lw=2.4 if key.endswith('ours') else 2, solid_capstyle='round')
    for key, col, lab in series[::-1]:
        if key in curves:
            ax.plot([], [], color=col, lw=2.4, label=lab)
    ax.legend(loc='upper left', frameon=False, labelcolor=P['text'], fontsize=10.5, handlelength=1.6)
    band = res['pooled']
    gain = 1 - band['ours']['control_mae'][0] / band['repeat_current']['control_mae'][0]
    ax.annotate('%.0f%% lower error over\nthe first 10 s' % (100 * gain), (6, curves['control_mae_ours'][5]),
                xytext=(14, 2.2), color=P['text'], fontsize=10, arrowprops=dict(arrowstyle='-', color=P['muted'], lw=1))
    ax.set_xlim(0, 41); ax.set_ylim(0, max(curves['control_mae_repeat'].max(), curves.get('control_mae_kit', np.zeros(1)).max()) * 1.12)
    ax.set_xticks([0, 10, 20, 30, 40]); ax.set_xlabel('Seconds ahead')
    ax.set_ylabel('Average error (points of pitch share)' if titles else 'Error (points of pitch share)', fontsize=11 if titles else 10)
    if titles:
        ax.text(0, 1.10, 'Forecasting who controls the pitch, up to 40 seconds ahead', transform=ax.transAxes, color=P['text'], fontsize=13.5, fontweight='bold')
        ax.text(0, 1.03, 'Six matches, each predicted by a model that never saw it  ·  lower is better', transform=ax.transAxes, color=P['muted'], fontsize=10.5)
    fig.tight_layout(); fig.savefig(out / name, dpi=220, facecolor=P['bg']); plt.close(fig)


def possession_panels(res, curves, out, P):
    t = np.arange(1, 41)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.4), facecolor=P['bg'], gridspec_kw={'width_ratios': [1.35, 1]})
    style(a1, P); style(a2, P)
    a1.plot(t, 100 * curves['possession_accuracy_repeat'], color=P['repeat'], lw=2)
    a1.plot(t, 100 * curves['possession_accuracy_ours'], color=P['ours'], lw=2.4)
    a1.annotate('Our forecast', (9, 100 * curves['possession_accuracy_ours'][8]), xytext=(15, 86), color=P['text'], fontsize=10.5,
                arrowprops=dict(arrowstyle='-', color=P['ours'], lw=1.2))
    a1.annotate('Same team keeps it', (12, 100 * curves['possession_accuracy_repeat'][11]), xytext=(2, 62), color=P['text'], fontsize=10.5,
                arrowprops=dict(arrowstyle='-', color=P['repeat'], lw=1.2))
    a1.text(40, 100 * curves['possession_accuracy_ours'][-1] + 3, 'beyond ~20 s nobody\ncan call it', color=P['muted'], fontsize=9.5, ha='right')
    a1.set_xlim(0, 41); a1.set_ylim(50, 100); a1.set_xticks([0, 10, 20, 30, 40]); a1.set_xlabel('Seconds ahead'); a1.set_ylabel('Frames with the right team (%)')
    a1.set_title('Who has the ball: right team, by seconds ahead', color=P['text'], loc='left', fontsize=12)
    bm = res['by_match']; ms = list(bm)
    short = {'J03WMX': 'KOE–FCB', 'J03WOH': 'F95–SSV', 'J03WOY': 'F95–FCH', 'J03WPY': 'F95–FCN', 'J03WQQ': 'F95–STP', 'J03WR9': 'F95–FCK'}
    d = [bm[m]['macro_f1'] - bm[m]['macro_f1_repeat'] for m in ms]
    y = np.arange(len(ms))
    a2.barh(y, d, color=P['ours'], height=0.55)
    for yi, v in zip(y, d):
        a2.text(v + 0.0006, yi, '+%.3f' % v, va='center', color=P['text'], fontsize=10)
    a2.set_yticks(y); a2.set_yticklabels([short.get(m, m) for m in ms], color=P['muted']); a2.invert_yaxis()
    a2.xaxis.grid(True, color=P['grid']); a2.yaxis.grid(False); a2.set_xlim(0, max(d) * 1.35)
    a2.set_xlabel('Macro F1 gain over "same team keeps it"')
    a2.set_title('Better in every unseen match', color=P['text'], loc='left', fontsize=12)
    fig.tight_layout(); fig.savefig(out / 'possession_light.png', dpi=220, facecolor=P['bg']); plt.close(fig)


def effort_bars(res, out, P):
    pr = res['pooled']
    if 'ours_without_effort' not in pr:
        return
    a = np.array(pr['ours']['control_mae']); b = np.array(pr['ours_without_effort']['control_mae']); r = np.array(pr['repeat_current']['control_mae'])
    fig, ax = plt.subplots(figsize=(8, 4), facecolor=P['bg']); style(ax, P)
    x = np.arange(4); w = 0.26
    for off, v, c, lab in ((-w, r, P['repeat'], 'Assume nothing changes'), (0, b, '#84b9f3', 'Model without effort'), (w, a, P['ours'], 'Model with effort')):
        ax.bar(x + off, v, w - 0.03, color=c, label=lab)
        for xi, vi in zip(x + off, v):
            ax.text(xi, vi + 0.15, '%.1f' % vi, ha='center', color=P['text'], fontsize=9)
    ax.set_xticks(x); ax.set_xticklabels(['0–10 s', '10–20 s', '20–30 s', '30–40 s'], color=P['muted'])
    ax.set_ylabel('Control error (points)'); leg = ax.legend(frameon=False, loc='upper left', labelcolor=P['text'], ncol=3, fontsize=9.5)
    ax.set_ylim(0, r.max() * 1.25)
    ax.set_title('Effort adds a little in the first seconds, nothing later', color=P['text'], loc='left', fontsize=12)
    fig.tight_layout(); fig.savefig(out / 'effort_ablation_light.png', dpi=220, facecolor=P['bg']); plt.close(fig)


def decision_chart(res, out, P):
    t3 = res['pooled']['task3']
    p = np.linspace(0, 1, 101)
    fig, ax = plt.subplots(figsize=(7.6, 4.2), facecolor=P['bg']); style(ax, P)
    ax.plot(p, 4 * p - 1, color=P['ours'], lw=2.2); ax.plot(p, 3 - 4 * p, color=P['repeat'], lw=2.2); ax.plot(p, 0 * p, color=P['muted'], lw=1.6, ls='--')
    ax.text(0.97, 3.15, 'say "yes": 4p − 1', color=P['text'], ha='right'); ax.text(0.0, 3.15, 'say "no": 3 − 4p', color=P['text'], ha='left'); ax.text(0.62, 0.12, 'abstain: 0', color=P['muted'], ha='center')
    ax.axvline(0.5, color=P['grid'], lw=1)
    for e, lab in (('shot', 'shots'), ('foul', 'fouls')):
        r = t3[e]['rate']; ax.plot([r], [3 - 4 * r], 'o', ms=8, color=P['repeat'], mec=P['bg'], mew=2)
        ax.annotate('%s: %.0f%% of windows' % (lab, 100 * r), (r, 3 - 4 * r), xytext=(r + 0.07, 3 - 4 * r + (0.25 if e == 'shot' else -0.45)), color=P['text'], fontsize=10)
    ax.set_xlabel('Chance that the event happens'); ax.set_ylabel('Expected points per window'); ax.set_ylim(-1.2, 3.5)
    ax.set_title('With +3 / −1 / 0, abstaining never pays; "yes" needs p > 0.5', color=P['text'], loc='left', fontsize=12)
    fig.tight_layout(); fig.savefig(out / 'task3_decision_light.png', dpi=220, facecolor=P['bg']); plt.close(fig)


def pitch(ax, P, line='#d9d9d9'):
    kw = dict(fill=False, ec=line, lw=1.2)
    ax.add_patch(Rectangle((-52.5, -34), 105, 68, **kw)); ax.plot([0, 0], [-34, 34], color=line, lw=1.2)
    ax.add_patch(Circle((0, 0), 9.15, **kw))
    for s in (-1, 1):
        ax.add_patch(Rectangle((s * 52.5 - (16.5 if s > 0 else 0), -20.16), 16.5, 40.32, **kw))
        ax.add_patch(Rectangle((s * 52.5 - (5.5 if s > 0 else 0), -9.16), 5.5, 18.32, **kw))
    ax.set_xlim(-55, 55); ax.set_ylim(-36.5, 36.5); ax.set_aspect('equal'); ax.axis('off')


def voronoi_frame(data, out, P):
    d = np.load(Path(data) / 'J03WOY' / 'firstHalf.npz')
    k = int(np.argmin(np.abs(d['time'] - 600)))
    while not d['active'][k]:
        k += 25
    H, A, b = d['home'][k], d['away'][k], d['ball'][k]
    H = H[np.isfinite(H).all(1)]; A = A[np.isfinite(A).all(1)]
    pts = np.vstack([H, A, [[-1e4, -1e4], [-1e4, 1e4], [1e4, -1e4], [1e4, 1e4]]])
    v = Voronoi(pts)
    fig, ax = plt.subplots(figsize=(10, 6.6), facecolor=P['bg']); ax.set_facecolor(P['bg'])
    home_c, away_c = '#9F1922', '#3b5b92'
    for i in range(len(H) + len(A)):
        poly = v.vertices[v.regions[v.point_region[i]]]
        cen = poly.mean(0); poly = _clip(poly[np.argsort(np.arctan2(poly[:, 1] - cen[1], poly[:, 0] - cen[0]))])
        ax.add_patch(Polygon(poly, closed=True, fc=home_c if i < len(H) else away_c, alpha=0.55, ec=P['bg'], lw=1.5))
    pitch(ax, P)
    ax.scatter(H[:, 0], H[:, 1], s=70, c='#ffffff', ec=home_c, lw=2.2, zorder=3)
    ax.scatter(A[:, 0], A[:, 1], s=70, c='#ffffff', ec=away_c, lw=2.2, zorder=3)
    ax.scatter([b[0]], [b[1]], s=35, c='#f2a600', ec=P['bg'], lw=1.5, zorder=4)
    c = d['control'][k, 0]
    ax.text(-52.5, 38.5, 'Fortuna Düsseldorf %.0f%%' % (100 * c), color='#e88b92', fontsize=13, fontweight='bold')
    ax.text(52.5, 38.5, 'Hansa Rostock %.0f%%' % (100 * (1 - c)), color='#8fb0e8', fontsize=13, fontweight='bold', ha='right')
    ax.set_ylim(-36.5, 42)
    fig.tight_layout(); fig.savefig(out / 'voronoi_frame_dark.png', dpi=200, facecolor=P['bg']); plt.close(fig)


def example_window(res, out, P):
    z = np.load(Path(res['_dir']) / 'lomo_predictions.npz')
    y, p, r = z['y_ctrl'], z['p_ctrl'], z['last_ctrl']
    gain = np.abs(y - r).mean(1) - np.abs(y - p).mean(1)
    i = int(np.argsort(gain)[int(0.9 * len(gain))])          # a clear, not the most extreme, example
    t = np.arange(1, 1001) / 25
    fig, ax = plt.subplots(figsize=(8, 4), facecolor=P['bg']); style(ax, P)
    ax.plot(t, 100 * y[i], color=P['text'], lw=1.6); ax.plot(t, 100 * p[i], color=P['ours'], lw=2.4); ax.plot(t, 100 * r[i], color=P['repeat'], lw=2, ls='--')
    label_end(ax, 40, 100 * y[i, -1], 'What happened', P['text'], P)
    label_end(ax, 40, 100 * p[i, -1], 'Our forecast', P['ours'], P)
    label_end(ax, 40, 100 * r[i, -1], 'Nothing changes', P['repeat'], P)
    ax.set_xlim(0, 52); ax.set_xticks([0, 10, 20, 30, 40]); ax.set_xlabel('Seconds ahead'); ax.set_ylabel('Home share of the pitch (%)')
    ax.set_title('One forecast from an unseen match', color=P['text'], loc='left', fontsize=12)
    fig.tight_layout(); fig.savefig(out / 'example_window_light.png', dpi=220, facecolor=P['bg']); plt.close(fig)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--results', required=True); ap.add_argument('--data', required=True); ap.add_argument('--out', required=True)
    a = ap.parse_args(); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    res = json.loads((Path(a.results) / 'lomo_results.json').read_text()); res['_dir'] = a.results
    curves = dict(np.load(Path(a.results) / 'lomo_curves.npz'))
    control_curve(res, curves, out, DARK, 'control_horizon_dark.png')
    control_curve(res, curves, out, LIGHT, 'control_horizon_light.png')
    control_curve(res, curves, out, DARK, 'control_horizon_dark_wide.png', size=(10, 2.7), titles=False)
    possession_panels(res, curves, out, LIGHT)
    effort_bars(res, out, LIGHT)
    decision_chart(res, out, LIGHT)
    voronoi_frame(a.data, out, DARK)
    example_window(res, out, LIGHT)
    print('figures written to', out)
