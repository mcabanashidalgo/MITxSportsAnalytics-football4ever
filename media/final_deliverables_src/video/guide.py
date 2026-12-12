import html, sys
sys.path.insert(0, '.')
import vscript as S
COL = {'Slav': '#E63B60', 'Santosh': '#1A9FD0', 'Marc': '#5E8F12', 'All': '#111418'}
mmss = lambda x: f'{int(x // 60)}:{int(x % 60):02d}'
cards = ''
for i, (d, key, kick, lines) in enumerate(S.SCENES):
    tl = S.timeline(i)
    rows = ''.join(f'<tr><td class="t">{mmss(S.STARTS[i] + a)}</td><td class="s" style="color:{COL[sp]}">{sp}</td><td>{html.escape(l)}</td></tr>' for a, b, sp, l in tl)
    cards += f'''<div class="sc"><img src="file://out/thumb_{i + 1}.jpg"><div class="b">
<div class="h"><span>{i + 1}</span>{html.escape(kick.title() if kick.isupper() else kick)}<em>{mmss(S.STARTS[i])}–{mmss(S.STARTS[i] + d)} · {d} s</em></div>
<table>{rows}</table></div></div>'''
words = {sp: sum(len(l.split()) for sc in S.SCENES for s2, l in sc[3] if s2 == sp) for sp in ('Slav', 'Santosh', 'Marc')}
page = f'''<!doctype html><html><head><meta charset="utf-8"><style>
@page {{ size: A4; margin: 14mm 14mm 12mm }} body {{ font-family: 'Fira Sans'; color: #111418; font-size: 10.5px; margin: 0 }}
h1 {{ font-family: Anton; font-weight: 400; font-size: 30px; margin: 0; text-transform: uppercase }}
.k {{ font-size: 9px; letter-spacing: 2px; color: #4E7A0E; font-weight: 700 }}
.intro {{ display: flex; gap: 16px; margin: 8px 0 12px }} .intro div {{ flex: 1; background: #F2F4F6; border-radius: 6px; padding: 9px 11px; line-height: 1.4 }}
.intro b {{ display: block; font-size: 9px; letter-spacing: 1.5px; margin-bottom: 3px }}
.sc {{ display: flex; gap: 12px; padding: 8px 0; border-top: 1px solid #E3E6EA; break-inside: avoid }}
.sc img {{ width: 190px; height: 107px; border-radius: 4px; object-fit: cover }} .b {{ flex: 1 }}
.h {{ font-family: Anton; font-size: 15px; text-transform: uppercase; display: flex; align-items: center; gap: 7px; margin-bottom: 4px }}
.h span {{ background: #111418; color: #B6F24A; width: 18px; height: 18px; border-radius: 9px; font-size: 10px; display: inline-flex; align-items: center; justify-content: center; font-family: 'Fira Sans'; font-weight: 700 }}
.h em {{ font-family: 'Fira Sans'; font-style: normal; font-size: 9.5px; color: #6E7883; margin-left: auto; text-transform: none }}
table {{ border-collapse: collapse; width: 100% }} td {{ padding: 2px 4px; vertical-align: top; line-height: 1.38 }}
td.t {{ width: 30px; color: #6E7883 }} td.s {{ width: 52px; font-weight: 700 }}
</style></head><body>
<div class="k">FOOTBALL 4EVER · PUBLIC VIDEO</div><h1>Narration guide</h1>
<div class="intro"><div><b>WHAT YOU HAVE</b>A finished 3:00 video (1080p) with clean and captioned versions. Every scene has a camera slot for whoever speaks. Slav {words["Slav"]} words, Santosh {words["Santosh"]}, Marc {words["Marc"]}.</div>
<div><b>HOW TO RECORD</b>Each person films a webcam clip reading their lines, then drops it into their slot in any editor (CapCut, iMovie, Clipchamp) and lays the voice over the video. No editor? Record one call on Zoom with the video shared and all three cameras on.</div>
<div><b>RUBRIC CHECK</b>All three on screen and speaking (scenes 2 and 9 show everyone) · how the team came together (scene 2) · the problem (1, 3) · one clear insight without jargon (4–9).</div></div>
{cards}</body></html>'''
open('out/guide.html', 'w').write(page); print(words)
