"""Static figures for the deck and the executive summary (same design system as the video)."""
import os
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
import json
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyBboxPatch
from matplotlib.collections import PolyCollection
import kit as K
from kit import NIGHT, NIGHT2, GRASS, LIME, GOLD, HOME, AWAY, INK, SOFT, MUTE, LINE

OUT = os.path.join(REPO, 'media', 'figures')
import os; os.makedirs(OUT, exist_ok=True)
MATCH, HALF, CUT, WIN = 'J03WMX', 'firstHalf', 27790, 207   # Köln v Bayern, 18:31 (held-out forecasts)
D = K.load(MATCH, HALF); P = np.load(os.path.join(REPO, 'results', 'lomo_predictions.npz'))
EM = None
HN, AN = K.TEAMS[MATCH]


def style(ax):
    ax.set_facecolor('none'); ax.tick_params(colors=MUTE, labelsize=12, length=0)
    for s in ax.spines.values():
        s.set_visible(False)


def pitch_moment(ax, k, size=170):
    K.pitch(ax)
    polys = K.cells(D['home'][k], D['away'][k])
    ax.add_collection(PolyCollection([p for p, _ in polys], facecolors=[HOME if t == 1 else AWAY for _, t in polys], edgecolors=NIGHT, linewidths=1, alpha=0.6, zorder=2))
    for arr, c in ((D['home'][k], HOME), (D['away'][k], AWAY)):
        ax.scatter(arr[:, 0], arr[:, 1], s=size, c=c, edgecolors='white', linewidths=1.3, zorder=6)
    b = D['ball'][k]; ax.scatter([b[0]], [b[1]], s=70, c='white', edgecolors=NIGHT, zorder=7)


def bars(ax, y, lab, name, marks=(), mc=INK):
    seg = np.r_[0, np.where(lab[1:] != lab[:-1])[0] + 1, 1000]
    for a, b in zip(seg[:-1], seg[1:]):
        ax.add_patch(Rectangle((a / 25, y), (b - a) / 25, 0.62, fc=HOME if lab[a] == 1 else AWAY, ec='none'))
    ax.text(-1, y + 0.31, name, color=INK, fontsize=14, fontweight='bold', ha='right', va='center')
    for f, txt in marks:
        ax.plot([f / 25] * 2, [y - 0.08, y + 0.7], color=mc, lw=2.2)
        ax.text(f / 25, y + 0.78, txt, color=mc, fontsize=11.5, fontweight='bold', ha='center')


def showcase():
    fig = plt.figure(figsize=(24, 10), dpi=100, facecolor=NIGHT)
    fig.text(0.02, 0.94, 'ONE MOMENT FROM A MATCH THE MODELS NEVER SAW  ·  KÖLN v BAYERN, 18:31', color=LIME, fontsize=15, fontweight='bold')
    fig.text(0.02, 0.885, 'Forecast against reality for all three tasks', color=INK, fontsize=30, fontweight='bold', fontfamily='Inter Display')
    ax = fig.add_axes([0.015, 0.2, 0.33, 0.62]); pitch_moment(ax, CUT)
    onball = HN if P['last_poss'][WIN][0] == 1 else AN
    ax.text(-52.5, 38.5, f'At the cutoff: {onball} on the ball, {HN} owns {100 * D["control"][CUT, 0]:.0f}% of the pitch', color=SOFT, fontsize=13)
    # Task 1
    a = fig.add_axes([0.45, 0.42, 0.22, 0.38]); style(a)
    y, p, l = P['y_poss'][WIN], P['p_poss'][WIN], P['last_poss'][WIN]
    bars(a, 2.4, y, 'What happened', [(8, '+0.3 s')])
    bars(a, 1.2, p, 'Our forecast', [(104, '+4.1 s')], mc=LIME)
    bars(a, 0.0, l, 'Same team keeps it')
    a.set_xlim(0, 40); a.set_ylim(-0.4, 3.4); a.set_yticks([]); a.set_xticks([0, 10, 20, 30, 40]); a.set_xticklabels(['now', '+10 s', '+20 s', '+30 s', '+40 s'])
    acc_p, acc_l = (p == y).mean(), (l == y).mean()
    fig.text(0.37, 0.84, 'TASK 1 · WHO HAS THE BALL', color=LIME, fontsize=13, fontweight='bold')
    fig.text(0.37, 0.25, f'Turnover called within 4 s.  Frames right: {100 * acc_p:.0f}% vs {100 * acc_l:.0f}% for “same team keeps it”', color=INK, fontsize=13)
    fig.text(0.37, 0.215, f'■ {HN}', color=HOME, fontsize=13, fontweight='bold'); fig.text(0.41, 0.215, f'■ {AN}', color=AWAY, fontsize=13, fontweight='bold')
    # Task 2
    c = fig.add_axes([0.74, 0.3, 0.24, 0.5]); style(c)
    sec = np.arange(1, 1001) / 25
    yc, pc, lc = 100 * P['y_ctrl'][WIN], 100 * P['p_ctrl'][WIN], 100 * P['last_ctrl'][WIN]
    for v in (20, 30, 40, 50, 60):
        c.axhline(v, color=LINE, lw=0.8, zorder=0)
    c.plot(sec, lc, color=MUTE, lw=2, ls=(0, (5, 4)), label='“nothing changes”')
    c.plot(sec, yc, color='white', lw=2.6, label='what happened')
    c.plot(sec, pc, color=LIME, lw=3.6, label='our forecast')
    c.set_xlim(0, 40); c.set_ylim(5, 65); c.set_xticks([0, 10, 20, 30, 40]); c.set_xticklabels(['now', '+10 s', '+20 s', '+30 s', '+40 s'])
    c.set_yticks([10, 20, 30, 40, 50, 60]); c.set_yticklabels([f'{v}%' for v in (10, 20, 30, 40, 50, 60)])
    leg = c.legend(loc='upper left', frameon=False, fontsize=12, labelcolor=INK)
    fig.text(0.715, 0.84, f'TASK 2 · {HN.upper()}’S SHARE OF THE PITCH', color=LIME, fontsize=13, fontweight='bold')
    e_p, e_l = np.abs(pc - yc).mean(), np.abs(lc - yc).mean()
    fig.text(0.715, 0.215, f'Average error {e_p:.1f} points vs {e_l:.1f} for “nothing changes”', color=INK, fontsize=13)
    # Task 3 strip
    fig.add_artist(FancyBboxPatch((0.37, 0.04), 0.61, 0.12, boxstyle='round,pad=0,rounding_size=0.012', transform=fig.transFigure, fc=NIGHT2, ec='none'))
    fig.text(0.385, 0.125, 'TASK 3 · SHOT OR FOUL IN THE NEXT 30 S', color=LIME, fontsize=13, fontweight='bold')
    fig.text(0.385, 0.07, 'P(shot) 10%  →  “no”      P(foul) 17%  →  “no”      What happened: neither   ✓ ✓   (+6 points)', color=INK, fontsize=17, fontweight='bold')
    fig.text(0.02, 0.06, 'Each cell is the grass a player reaches first (Voronoi). Red = Köln, blue = Bayern.', color=MUTE, fontsize=12.5)
    fig.savefig(f'{OUT}/showcase.png', facecolor=NIGHT); plt.close(fig)


def event_map():
    """Shot probability by game state, drawn on the attacking half; foul table beside it."""
    tb = EM['tables']['shot']; Z = ['own third', 'middle third', 'final third', 'penalty box']; B = ['0-1', '2-3', '4+']
    fig = plt.figure(figsize=(16, 7.2), dpi=100, facecolor=NIGHT)
    ax = fig.add_axes([0.075, 0.1, 0.54, 0.78]); style(ax)
    M = np.array([[tb[f'{z} / {b} attackers in box']['p'] for b in B] for z in Z]); N = np.array([[tb[f'{z} / {b} attackers in box']['n'] for b in B] for z in Z])
    for i in range(4):
        for j in range(3):
            v = M[i, j]; n = N[i, j]
            f = float(np.clip((v - 0.1) / 0.28, 0, 1))
            c0, c1 = np.array([0x1F, 0x4A, 0x3E]) / 255, np.array([0x2B, 0xD4, 0x7D]) / 255
            col = tuple(c0 + (c1 - c0) * f)
            dark = n and f > 0.55
            ax.add_patch(FancyBboxPatch((i + 0.04, j + 0.06), 0.92, 0.88, boxstyle='round,pad=0,rounding_size=0.06', fc=col if n else NIGHT2, ec='none'))
            ax.text(i + 0.5, j + 0.58, f'{100 * v:.0f}%' if n else '–', color=NIGHT if dark else INK, fontsize=24, fontweight='bold', ha='center', va='center')
            ax.text(i + 0.5, j + 0.3, f'n = {n:,}' if n else 'never seen', color=NIGHT if dark else SOFT, fontsize=11.5, ha='center', va='center')
    ax.set_xlim(0, 4); ax.set_ylim(0, 3); ax.set_xticks([0.5, 1.5, 2.5, 3.5]); ax.set_xticklabels(['own third', 'middle third', 'final third', 'penalty box'], fontsize=13.5, color=INK)
    ax.set_yticks([0.5, 1.5, 2.5]); ax.set_yticklabels(['0–1', '2–3', '4+'], fontsize=13.5, color=INK)
    ax.set_ylabel('attackers in the box', color=SOFT, fontsize=13); ax.set_xlabel('where the ball is (for the team on the ball)', color=SOFT, fontsize=13)
    fig.text(0.03, 0.93, 'P(shot in the next 30 s) by game state  ·  shrunk to the 15% base rate', color=INK, fontsize=17, fontweight='bold')
    ft = EM['tables']['foul']
    fig.text(0.66, 0.93, 'P(foul in the next 30 s)', color=INK, fontsize=17, fontweight='bold')
    rows = [('no tackle, no braking', 'tackle<2s=False / braking=False'), ('players braking', 'tackle<2s=False / braking=True'),
            ('tackle in the last 2 s', 'tackle<2s=True / braking=False'), ('tackle + braking', 'tackle<2s=True / braking=True')]
    for i, (lab, key) in enumerate(rows):
        y = 0.8 - i * 0.12; v = ft[key]['p']
        fig.text(0.66, y, lab, color=SOFT, fontsize=13.5)
        fig.add_artist(Rectangle((0.66, y - 0.05), 0.3, 0.028, transform=fig.transFigure, fc=NIGHT2, ec='none'))
        fig.add_artist(Rectangle((0.66, y - 0.05), 0.3 * v / 0.6, 0.028, transform=fig.transFigure, fc=GRASS, ec='none'))
        fig.text(0.665 + 0.3 * v / 0.6, y - 0.037, f'  {100 * v:.0f}%', color=INK, fontsize=13, fontweight='bold', va='center')
    fig.add_artist(plt.Line2D([0.66 + 0.25, 0.66 + 0.25], [0.3, 0.86], transform=fig.transFigure, color=HOME, lw=2, ls=(0, (4, 3))))
    fig.text(0.91, 0.27, '50% = “yes” pays', color=HOME, fontsize=12.5, fontweight='bold', ha='center')
    fig.text(0.66, 0.14, 'Highest probabilities on unseen matches: 0.39 (shot), 0.22 (foul).\nThe points rule (yes only if p > 0.5) therefore answers “no”.', color=SOFT, fontsize=12.5, linespacing=1.5)
    fig.savefig(f'{OUT}/event_map.png', facecolor=NIGHT); plt.close(fig)



def summary_forecast():
    fig = plt.figure(figsize=(4.4, 2.15), dpi=300, facecolor=NIGHT)
    y, p = P['y_poss'][WIN], P['p_poss'][WIN]
    a = fig.add_axes([0.25, 0.73, 0.72, 0.22]); style(a)
    for yy, lab, name, mc in ((1.0, y, 'What happened', INK), (0.0, p, 'Our forecast', LIME)):
        seg = np.r_[0, np.where(lab[1:] != lab[:-1])[0] + 1, 1000]
        for s0, s1 in zip(seg[:-1], seg[1:]):
            a.add_patch(Rectangle((s0 / 25, yy), (s1 - s0) / 25, 0.7, fc=HOME if lab[s0] == 1 else AWAY, ec='none'))
        a.text(-0.8, yy + 0.35, name, color=mc, fontsize=6.6, fontweight='bold', ha='right', va='center')
    a.set_xlim(0, 40); a.set_ylim(-0.1, 1.8); a.set_xticks([]); a.set_yticks([])
    a.text(0, 1.82, 'Who has the ball', color=SOFT, fontsize=6.3)
    c = fig.add_axes([0.25, 0.14, 0.72, 0.48]); style(c)
    sec = np.arange(1, 1001) / 25
    c.plot(sec, 100 * P['last_ctrl'][WIN], color=MUTE, lw=0.9, ls=(0, (4, 3)))
    c.plot(sec, 100 * P['y_ctrl'][WIN], color='white', lw=1.1)
    c.plot(sec, 100 * P['p_ctrl'][WIN], color=LIME, lw=1.8)
    c.set_xlim(0, 40); c.set_ylim(15, 65); c.set_yticks([20, 40, 60]); c.set_yticklabels(['20%', '40%', '60%'])
    c.set_xticks([0, 10, 20, 30, 40]); c.set_xticklabels(['now', '+10 s', '+20 s', '+30 s', '+40 s'])
    c.tick_params(labelsize=5.6, colors=MUTE)
    for v in (20, 40, 60):
        c.axhline(v, color=LINE, lw=0.4, zorder=0)
    c.text(0, 66.5, f'{HN}’s share of the pitch', color=SOFT, fontsize=6.3)
    c.text(40.5, 100 * P['p_ctrl'][WIN][-1] - 4, 'forecast', color=LIME, fontsize=5.8, fontweight='bold', ha='right')
    c.text(36.8, 100 * P['y_ctrl'][WIN][-60] + 3.5, 'what happened', color=INK, fontsize=5.8, ha='right')
    c.text(40.5, 100 * P['last_ctrl'][WIN][-1] - 5.5, '“nothing changes”', color=MUTE, fontsize=5.6, ha='right')
    fig.text(0.02, 0.44, f'■ {HN}', color=HOME, fontsize=6, fontweight='bold'); fig.text(0.02, 0.36, f'■ {AN}', color=AWAY, fontsize=6, fontweight='bold')
    fig.savefig(f'{OUT}/summary_forecast.png', facecolor=NIGHT); plt.close(fig)



def event_auc():
    R = json.load(open(os.path.join(REPO, 'results', 'event_model.json')))['targets']
    fig = plt.figure(figsize=(16, 7.2), dpi=100, facecolor=NIGHT)
    ax = fig.add_axes([0.07, 0.13, 0.52, 0.7]); style(ax)
    series = [('Shot by the team on the ball', 'shot_team', LIME), ('Corner won by the team on the ball', 'corner_team', GOLD), ('Foul by the defending team', 'foul_def', '#E8A0A5')]
    for v in (0.5, 0.6, 0.7, 0.8):
        ax.axhline(v, color=LINE, lw=0.8, zorder=0)
    ax.axhline(0.5, color=MUTE, lw=1.4, ls=(0, (5, 4)))
    ax.text(13.4, 0.505, 'random ranking', color=MUTE, fontsize=12, ha='left', va='bottom')
    for lab, key, col in series:
        hs = [15, 30, 40]; ours = [R[f'{key}_{h}']['auc_pooled'] for h in hs]
        ax.plot(hs, ours, color=col, lw=3.2, marker='o', ms=10, label=lab, zorder=3)
        tt = [(h, R[f'{key}_{h}'].get('team_tech_2_auc')) for h in hs if R[f'{key}_{h}'].get('team_tech_2_auc')]
        ax.scatter([h for h, _ in tt], [v for _, v in tt], s=170, facecolors='none', edgecolors=col, linewidths=2.2, zorder=4)
        ax.text(15.6, ours[0] + (0.012 if key != 'corner_team' else -0.03), f'{ours[0]:.2f}', color=col, fontsize=13, fontweight='bold')
    ax.set_xlim(13, 42); ax.set_ylim(0.45, 0.86); ax.set_xticks([15, 30, 40]); ax.set_xticklabels(['15 s', '30 s', '40 s'], fontsize=14, color=INK)
    ax.set_yticks([0.5, 0.6, 0.7, 0.8]); ax.tick_params(labelsize=13)
    ax.legend(loc='upper right', frameon=False, labelcolor=INK, fontsize=13)
    fig.text(0.07, 0.9, 'AUC on unseen matches   ● ours   ○ Team Tech 2', color=INK, fontsize=17, fontweight='bold')
    x0 = 0.65
    fig.text(x0, 0.9, 'Task 3: shot / foul, either team, 30 s', color=INK, fontsize=17, fontweight='bold')
    S, F = R['shot_any_30'], R['foul_any_30']
    rows = [('Shot', S), ('Foul', F)]
    for i, (lab, r) in enumerate(rows):
        y = 0.76 - i * 0.3; ow = r['official_windows']
        fig.text(x0, y, lab, color=LIME, fontsize=15, fontweight='bold')
        fig.text(x0, y - 0.06, f"AUC {r['auc_pooled']:.2f} on all live seconds, {ow['auc']:.2f} on the 284 official windows", color=INK, fontsize=13)
        fig.text(x0, y - 0.11, f"Brier skill {r['brier_skill_pct']:+.1f}%  ·  highest calibrated p {r['calibrated']['max_probability']:.2f}", color=INK, fontsize=13)
        fig.text(x0, y - 0.16, f"points-optimal call: {ow['points_model']} of {ow['points_max']} points, best of every rule tested", color=SOFT, fontsize=13)
    fig.text(x0, 0.12, '“yes” pays only if p > 0.5 (+3 right, −1 wrong).\nRaw probabilities above 0.5 came true only 19% of the\ntime on unseen matches, so they are calibrated first.', color=MUTE, fontsize=12, linespacing=1.5)
    fig.savefig(f'{OUT}/event_auc.png', facecolor=NIGHT); plt.close(fig)



def effort_buys():
    E = json.load(open(os.path.join(REPO, 'results', 'effort_analysis.json')))
    keys = ['mb_effort40', 'acc_load10', 'distance40', 'hi_distance40', 'hard_accels40', 'effort_off_ball']
    short = {'hard_accels40': 'Hard accelerations (1-s bursts)'}
    fig = plt.figure(figsize=(16, 7.2), dpi=100, facecolor=NIGHT)
    ax = fig.add_axes([0.24, 0.12, 0.37, 0.72]); style(ax)
    for v in (-6, -3, 0, 3, 6):
        ax.axvline(v, color=LINE if v else MUTE, lw=0.8 if v else 1.6, zorder=0)
    for i, k in enumerate(keys):
        m = E['metrics'][k]
        for j, (hz, col, dy) in enumerate((('10s', LIME, -0.17), ('40s', GOLD, 0.17))):
            r = m[hz]; y = i + dy
            lo, hi = max(r['ci95'][0], -7.8), min(r['ci95'][1], 7.8)
            ax.plot([lo, hi], [y, y], color=col, lw=2.2, alpha=0.75)
            for edge, real in ((lo, r['ci95'][0]), (hi, r['ci95'][1])):
                if abs(edge) > abs(real) - 1e-9 and abs(real) > 7.8:
                    ax.annotate('', (edge + (0.2 if edge > 0 else -0.2), y), (edge, y), arrowprops=dict(arrowstyle='->', color=col, lw=1.6))
            ax.scatter([r['points_per_sd']], [y], s=90, c=col, zorder=3)
            ax.text(10.6, y, f"{r['points_per_sd']:+.1f}", color=col, fontsize=12, va='center', ha='right', fontweight='bold', clip_on=False)
            ax.text(12.6, y, f"{r['matches_positive']}/6", color=col, fontsize=12, va='center', ha='right', fontweight='bold', clip_on=False)
        ax.text(-8.6, i, short.get(k, m['label']), color=INK, fontsize=13, va='center', ha='right')
    ax.set_ylim(len(keys) - 0.5, -0.5); ax.set_xlim(-8, 8); ax.set_yticks([]); ax.set_xticks([-6, -3, 0, 3, 6])
    ax.set_xticklabels(['−6', '−3', '0', '+3', '+6'], fontsize=12)
    ax.set_xlabel('change in pitch share (points) per extra SD of effort, vs the other team', color=SOFT, fontsize=12.5)
    ax.text(10.6, -0.75, 'pts/SD', color=MUTE, fontsize=11, ha='right', clip_on=False); ax.text(12.6, -0.75, '> 0 in', color=MUTE, fontsize=11, ha='right', clip_on=False)
    fig.text(0.03, 0.92, 'What does one extra SD of effort buy?', color=INK, fontsize=17, fontweight='bold')
    fig.text(0.31, 0.92, '●  10 s later', color=LIME, fontsize=15, fontweight='bold'); fig.text(0.41, 0.92, '●  40 s later', color=GOLD, fontsize=15, fontweight='bold')
    fig.text(0.51, 0.92, 'bars: 95% interval across the six matches', color=MUTE, fontsize=12.5)
    fig.text(0.03, 0.885, 'controls: current share, who has the ball, ball position, 5-s trend, match', color=MUTE, fontsize=12)
    x0 = 0.755
    fig.text(x0, 0.78, 'Answer', color=LIME, fontsize=15, fontweight='bold')
    fig.text(x0, 0.70, 'Nothing measurable.', color=INK, fontsize=22, fontweight='bold')
    fa = E['full_model_effort_ablation']
    lines = [f"Every metric: under ±1.3 points (≈ 90 m²) per SD,", 'sign flips between matches, never significant.', '',
             'In a forecast, effort is worth', f"{fa['without_effort'][0] - fa['with_effort'][0]:.2f} points at 0–10 s, {fa['without_effort'][1] - fa['with_effort'][1]:.2f} at 10–20 s,",
             f"{fa['without_effort'][3] - fa['with_effort'][3]:.2f} at 30–40 s (our full model).", '',
             f"Raw: the team that worked harder over the last", f"40 s has {abs(E['raw_harder_working_team_gain_40s_points']):.1f} points LESS space 40 s later:", 'effort follows the game; it does not lead it.',
             '', 'Team Tech 1: −11.4 m² per SD of load within a role.', 'Team Tech 2: load improved 0 of 16 forecasts.']
    for i, l in enumerate(lines):
        fig.text(x0, 0.62 - i * 0.04, l, color=SOFT if not l.startswith('Team') else MUTE, fontsize=11.5)
    fig.savefig(f'{OUT}/effort_buys.png', facecolor=NIGHT); plt.close(fig)


if __name__ == '__main__':
    showcase(); summary_forecast(); event_auc(); effort_buys(); print('ok')
