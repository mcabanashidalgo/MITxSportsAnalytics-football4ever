import json, sys
import numpy as np
sys.path.insert(0, '../figures')
RES = '../../../results'
J = lambda n: json.load(open(f'{RES}/{n}'))
L = J('lomo_results.json'); P = L['pooled']; B = J('possession_by_band.json'); FI = J('football_insights.json')
wins = sum(v['macro_f1'] > v['macro_f1_repeat'] for v in L['by_match'].values())
o, r = P['ours']['control_mae'], P['repeat_current']['control_mae']; gain = 100 * (1 - o[0] / r[0])
acc10 = 100 * B['frames_right_ours'][0]
z = np.load('../../../submission/event_weights.npz'); pmax = 100 * max(z['shot_any_30_cal_y'].max(), z['foul_any_30_cal_y'].max())
F = 'file://../figures/out/'
INK, INK2, RULE, OLIVE, HOME, AWAY, PANEL, LIME = '#111418', '#4B5563', '#E3E6EA', '#4E7A0E', '#E63B60', '#2EC4F1', '#14181D', '#B6F24A'
def row(n, tag, q, imgs, big, cap):
    return f'''<section class="row"><div class="lab"><div class="tag"><span>{n}</span>{tag}</div><h2>{q}</h2>
<div class="big">{big}</div><div class="cap">{cap}</div></div><div class="figs">{imgs}</div></section>'''
html = f'''<!doctype html><html><head><meta charset="utf-8"><style>
@page {{ size: 8.5in 11in; margin: 0 }} * {{ box-sizing: border-box }}
body {{ margin: 0; font-family: 'Fira Sans', sans-serif; color: {INK}; -webkit-print-color-adjust: exact }}
.page {{ width: 816px; height: 1056px; display: flex; flex-direction: column; overflow: hidden }}
header {{ background: {PANEL}; color: #EDF0F3; padding: 24px 40px 20px; display: flex; gap: 24px; align-items: center }}
header .t {{ flex: 1 }} .kick {{ font-size: 10px; letter-spacing: 2.4px; font-weight: 600; color: {LIME} }}
h1 {{ font-family: Anton; font-weight: 400; font-size: 44px; line-height: 0.98; margin: 7px 0 10px; text-transform: uppercase }}
header p {{ margin: 0; font-size: 14px; line-height: 1.4; color: #C9D0D7 }}
.who {{ margin-top: 10px; font-size: 10.5px; color: #8A94A0 }}
.hero {{ width: 236px }} .hero img {{ width: 100%; display: block; border-radius: 4px }}
.key {{ display: flex; gap: 14px; margin-top: 6px; font-size: 9px; color: #A7B0BA }} .key i {{ display: inline-block; width: 9px; height: 9px; border-radius: 5px; margin-right: 4px; vertical-align: -1px }}
.how {{ display: flex; padding: 11px 40px; border-bottom: 1px solid {RULE} }}
.how div {{ flex: 1; display: flex; align-items: center; gap: 9px; font-size: 12.5px; font-weight: 600 }}
.how b {{ font-family: Anton; font-weight: 400; font-size: 24px; color: {OLIVE}; flex: none }}
.how div + div {{ border-left: 1px solid {RULE}; padding-left: 14px }}
main {{ padding: 2px 40px 0; display: flex; flex-direction: column }}
.row {{ display: flex; gap: 18px; padding: 10px 0; border-bottom: 1px solid {RULE}; align-items: center }}
.lab {{ width: 214px; flex: none }}
.tag {{ font-size: 9.5px; letter-spacing: 2px; font-weight: 600; color: {INK2}; display: flex; gap: 7px; align-items: center }}
.tag span {{ background: {PANEL}; color: {LIME}; width: 19px; height: 19px; border-radius: 10px; display: inline-flex; align-items: center; justify-content: center; letter-spacing: 0; font-size: 10px }}
h2 {{ font-family: Anton; font-weight: 400; font-size: 25px; line-height: 1.02; margin: 6px 0 6px; text-transform: uppercase }}
.big {{ font-family: Anton; font-size: 40px; line-height: 1; color: {OLIVE} }}
.cap {{ font-size: 11.5px; line-height: 1.3; color: {INK2}; margin-top: 3px }}
.figs {{ flex: 1; display: flex; gap: 8px; justify-content: flex-end }} .figs img {{ display: block; border-radius: 4px; height: 140px }}
.moment {{ display: flex; gap: 16px; align-items: center; padding: 10px 0 }}
.moment img {{ height: 100px; border-radius: 4px }} .moment .m b {{ font-family: Anton; font-weight: 400; font-size: 18px; text-transform: uppercase; display: block }}
.moment .m span {{ font-size: 11.5px; color: {INK2}; line-height: 1.35 }} .moment .m em {{ font-style: normal; font-family: Anton; font-size: 26px; color: {OLIVE} }}
.talk {{ background: {PANEL}; color: #EDF0F3; margin: 4px 40px 0; border-radius: 6px; padding: 14px 18px; display: flex; gap: 14px }}
.talk h3 {{ font-family: Anton; font-weight: 400; font-size: 16px; margin: 0; color: {LIME}; text-transform: uppercase; width: 92px; line-height: 1.1 }}
.talk div.i {{ flex: 1; border-left: 2px solid #2A3139; padding-left: 12px }}
.talk div.i b {{ display: block; font-family: Anton; font-weight: 400; font-size: 17px; text-transform: uppercase; letter-spacing: 0.2px }}
.talk div.i span {{ font-size: 11px; color: #A7B0BA; line-height: 1.3 }}
footer {{ margin-top: auto; padding: 8px 40px 13px; font-size: 9px; color: #8A94A0; display: flex; justify-content: space-between }}
</style></head><body><div class="page">
<header><div class="t"><div class="kick">FOOTBALL 4EVER · EXECUTIVE SUMMARY</div>
<h1>Reading the game<br>40 seconds ahead</h1>
<p>We taught a computer to read player-tracking data and forecast what happens next on the pitch.</p>
<div class="who">Slav Stefanov · Santosh Singh · Marc Cabañas</div></div>
<div class="hero"><img src="{F}hero.png"><div class="key"><span><i style="background:{HOME}"></i>Düsseldorf</span><span><i style="background:{AWAY}"></i>Kaiserslautern</span><span>shaded = space each team owns</span></div></div></header>
<div class="how"><div><b>6</b>league matches</div><div><b>25</b>snapshots a second</div><div><b>40 s</b>forecast ahead</div><div><b>1,839</b>moments tested, all unseen</div></div>
<main>
{row(1, 'POSSESSION', 'Who will have the ball?', f'<img src="{F}turnover.png">', f'{acc10:.0f}%', 'of the next 10 s called right')}
{row(2, 'PITCH CONTROL', 'Who will own the space?', f'<img src="{F}regain.png"><img src="{F}ctrl_bands.png">', f'−{gain:.0f}%', 'smaller error than guessing “nothing changes”')}
{row(3, 'SHOTS &amp; FOULS', 'Is a chance coming?', f'<img src="{F}danger.png">', '“NO”', f'is the smart call: chances never pass {np.ceil(pmax):.0f}%')}
<div class="moment"><img src="{F}moment_strip.png"><div class="m"><b>A real moment it never saw</b><span>Düsseldorf win the ball back a second after the cutoff. Our forecast calls it.</span><br><em>88%</em> <span>of the next 40 s right, vs 2.5% for “same team keeps it”.</span></div></div>
</main>
<div class="talk"><h3>Team talk</h3>
<div class="i"><b>Press together, fast</b><span>Two opponents close: a turnover every other time.</span></div>
<div class="i"><b>Attack the regain</b><span>A team that just won the ball is tightest for ~9 s.</span></div>
<div class="i"><b>Position beats effort</b><span>Running harder bought no extra space.</span></div></div>
<footer><span>Official DFL tracking data, 2022/23 · every result from matches the model never saw · possession beat “same team keeps it” in {wins} of 6 matches</span><span>Code: [repository link]</span></footer>
</div></body></html>'''
open('./summary2.html', 'w').write(html); print('ok')
