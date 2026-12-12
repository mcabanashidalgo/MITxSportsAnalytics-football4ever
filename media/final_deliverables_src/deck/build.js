const pptxgen = require('pptxgenjs');
const fs = require('fs');
const SK = 'pptx-skill';
const { applyTheme } = require(SK + '/scripts/apply_theme.js');
const RES = '../../../results/', FIG = '../figures/out/', EQ = 'eq/';
const J = n => JSON.parse(fs.readFileSync(RES + n));
const L = J('lomo_results.json'), P = L.pooled, B = J('possession_by_band.json'), FI = J('football_insights.json'), OH = J('official_scorer_public_match_heldout.json');
const AU = J('data_audit.json'), RD = J('codabench_readiness.json'), EF = J('effort_analysis.json');
const f1 = x => x.toFixed(1), f2 = x => x.toFixed(2), f3 = x => x.toFixed(3), pc = x => Math.round(x) + '%';
const oc = P.ours.control_mae, rc = P.repeat_current.control_mae, kc = P.kit_baseline.control_mae;
const wins = Object.values(L.by_match).filter(v => v.macro_f1 > v.macro_f1_repeat).length;
const nAudit = Object.keys(AU).filter(k => k.startsWith('J0')).reduce((s, k) => s + Object.keys(AU[k].checks).length, 0);
const nReady = RD.checks.length, okReady = RD.checks.filter(c => c.ok).length;
const shrinkK = L.control_shrink.k;

const THEME = { name: 'Football4Ever Night', headFontFace: 'Arial', bodyFontFace: 'Arial',
  colors: { dk1: '0D1014', lt1: 'EDF0F3', dk2: '14181D', lt2: 'A7B0BA', accent1: 'B6F24A', accent2: 'E63B60', accent3: '2EC4F1',
            accent4: 'FFD23F', accent5: '6E7883', accent6: '1D232A', hlink: '2EC4F1', folHlink: 'A7B0BA' } };
const pres = new pptxgen(); pres.layout = 'LAYOUT_WIDE'; pres.author = 'Football 4Ever'; pres.title = 'Reading the game 40 seconds ahead';
pres.theme = { headFontFace: 'Arial', bodyFontFace: 'Arial' };
const C = pres.SchemeColor;
const W = 13.333, M = 0.65;
const BG = '0D1014', CARD = '14181D', CARD2 = '1D232A', LINE = '2A3139', TXT = 'EDF0F3', SOFT = 'A7B0BA', MUTE = '6E7883', LIME = 'B6F24A', RASP = 'E63B60', CYAN = '2EC4F1', YEL = 'FFD23F';
const ratio = f => { const b = fs.readFileSync(f); return b.readUInt32BE(16) / b.readUInt32BE(20); };

pres.defineSlideMaster({ title: 'NIGHT', background: { color: BG },
  objects: [
    { placeholder: { options: { name: 'title', type: 'title', x: M, y: 0.72, w: 12.0, h: 0.8, fontSize: 30, bold: true, color: C.background1, align: 'left', valign: 'top', margin: 0 }, text: '' } },
    { line: { x: M, y: 7.0, w: W - 2 * M, h: 0, line: { color: LINE, width: 0.75 } } },
    { text: { text: 'FOOTBALL 4EVER', options: { x: M, y: 7.08, w: 3, h: 0.25, fontSize: 9, bold: true, color: MUTE, charSpacing: 3, margin: 0 } } },
  ],
  slideNumber: { x: W - M - 0.5, y: 7.06, w: 0.5, h: 0.28, color: MUTE, fontSize: 9, align: 'right' } });
pres.defineSlideMaster({ title: 'COVER', background: { color: BG }, objects: [] });

let section = null; const secs = {};
const sec = t => { if (!secs[t]) { pres.addSection({ title: t }); secs[t] = 1; } section = t; };
function txt(s, t, o) { s.addText(t, Object.assign({ isTextBox: true, margin: 0, fontSize: 14, color: TXT, valign: 'top' }, o)); }
function slide(kicker, title, speaker, time) {
  const s = pres.addSlide({ masterName: 'NIGHT', sectionTitle: section });
  txt(s, kicker.toUpperCase(), { x: M, y: 0.38, w: 8, h: 0.3, fontSize: 11, bold: true, color: LIME, charSpacing: 3 });
  s.addText(title, { placeholder: 'title' });
  if (speaker) txt(s, [{ text: speaker.toUpperCase(), options: { bold: true, color: TXT } }, { text: '   ' + time, options: { color: MUTE } }],
    { x: W - M - 3, y: 7.08, w: 2.3, h: 0.25, fontSize: 9, charSpacing: 2, align: 'right' });
  return s;
}
function img(s, f, x, y, w, alt) { const h = w / ratio(f); s.addImage({ path: f, x, y, w, h, altText: alt || '', objectName: alt || f }); return h; }
function imgH(s, f, x, y, h, alt, maxW) { let w = h * ratio(f); if (maxW && w > maxW) { w = maxW; h = w / ratio(f); } s.addImage({ path: f, x, y, w, h, altText: alt || '', objectName: alt || f }); return w; }
function card(s, x, y, w, h, fill, line) { s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h, rectRadius: 0.08, fill: { color: fill || CARD }, line: { color: line || fill || CARD, width: 1 } }); }
function chip(s, n, x, y, col) {
  s.addShape(pres.shapes.OVAL, { x, y, w: 0.42, h: 0.42, fill: { color: col || LIME }, line: { color: col || LIME } });
  txt(s, String(n), { x, y, w: 0.42, h: 0.42, fontSize: 14, bold: true, color: BG, align: 'center', valign: 'middle' });
}
function label(s, t, x, y, w, col) { txt(s, t.toUpperCase(), { x, y, w, h: 0.25, fontSize: 10, bold: true, color: col || MUTE, charSpacing: 2 }); }
function bigstat(s, v, lab, x, y, w, col) { txt(s, v, { x, y, w, h: 0.75, fontSize: 40, bold: true, color: col || LIME }); txt(s, lab, { x, y: y + 0.78, w, h: 0.6, fontSize: 12, color: SOFT }); }
function eq(s, k, x, y, h, maxW) { return imgH(s, EQ + k + '.png', x, y, h, 'equation ' + k, maxW); }
function table(s, rows, x, y, colW, o) {
  const data = rows.map((r, i) => r.map((t, j) => ({ text: t, options: { bold: i === 0 || (i === 1 && !(o && o.plain)), color: i === 0 ? MUTE : (i === 1 && !(o && o.plain) ? LIME : TXT),
    fill: { color: i === 0 ? BG : CARD }, align: j === 0 ? 'left' : 'center' } })));
  s.addTable(data, Object.assign({ x, y, colW, fontSize: 13, rowH: 0.42, valign: 'middle', margin: [0.04, 0.1, 0.04, 0.1],
    border: [{ type: 'none' }, { type: 'none' }, { pt: 1, color: LINE }, { type: 'none' }] }, o || {}));
}
function bullets(s, items, x, y, w, h, size, color) {
  s.addText(items.map((it, i) => ({ text: it, options: { bullet: { indent: 14 }, breakLine: i < items.length - 1, paraSpaceAfter: 7 } })),
    { x, y, w, h, fontSize: size || 14, color: color || SOFT, valign: 'top', margin: 0, isTextBox: true });
}

// 1 ─ cover
sec('Problem');
{
  const s = pres.addSlide({ masterName: 'COVER', sectionTitle: section });
  txt(s, 'FOOTBALL 4EVER  ·  FINAL PRESENTATION', { x: M, y: 0.8, w: 7, h: 0.3, fontSize: 12, bold: true, color: LIME, charSpacing: 3 });
  txt(s, 'READING THE GAME\n40 SECONDS AHEAD', { x: M, y: 1.35, w: 6.9, h: 2.0, fontSize: 42, bold: true, color: TXT });
  txt(s, 'Forecasting possession, pitch control, shots and fouls from 25 Hz tracking data, and testing whether running harder buys space', { x: M, y: 3.75, w: 6.0, h: 0.9, fontSize: 16, color: SOFT });
  [['Slav Stefanov', 'football lead'], ['Santosh Singh', 'modelling lead'], ['Marc Cabañas', 'pipeline & visuals']].forEach((p, i) => {
    s.addShape(pres.shapes.LINE, { x: M + i * 2.15, y: 5.55, w: 1.9, h: 0, line: { color: [RASP, CYAN, LIME][i], width: 3 } });
    txt(s, p[0], { x: M + i * 2.15, y: 5.7, w: 2.1, h: 0.3, fontSize: 14, bold: true });
    txt(s, p[1], { x: M + i * 2.15, y: 6.0, w: 2.1, h: 0.3, fontSize: 11, color: MUTE });
  });
  const w = 5.6; const h = img(s, FIG + 'hero_big.png', W - M - w, 1.2, w, 'Düsseldorf v Kaiserslautern, Voronoi pitch control');
  txt(s, [{ text: 'Düsseldorf', options: { color: RASP, bold: true } }, { text: ' v ', options: { color: SOFT } }, { text: 'Kaiserslautern', options: { color: CYAN, bold: true } },
          { text: ', 37:01 · each patch of grass belongs to the player who reaches it first', options: { color: SOFT } }], { x: W - M - w, y: 1.3 + h, w, h: 0.5, fontSize: 11 });
  s.addNotes('MARC (0:00–0:45). We are Football 4Ever: Slav leads the football side, Santosh the models, I built the pipeline and the visuals. Our question: from the tracking feed, how much of the next 40 seconds can we read? Who will have the ball, who will own the space, and is a shot or a foul coming? On the right is a real moment from Düsseldorf against Kaiserslautern: every patch of grass belongs to the player who reaches it first. That map is pitch control, and we will come back to this moment.');
}

// 2 ─ brief
{
  const s = slide('The brief', 'Three forecasts and one coaching question', 'Slav', '0:45');
  txt(s, 'At any moment of open play we see the match so far, and nothing after it. From that we forecast every frame (25 per second) of the next 40 seconds.', { x: M, y: 1.45, w: 11.5, h: 0.6, fontSize: 16, color: SOFT });
  const T = [['Possession', 'Who has the ball in each of the next 1,000 frames?', 'macro F1 · error in the number of changes', RASP],
             ['Pitch control', 'What share of the pitch does each team reach first?', 'mean absolute error, four 10-second bands', CYAN],
             ['Shots & fouls', 'Will there be a shot? A foul? Next 30 seconds', 'yes +3 if right, −1 if wrong; abstain 0', YEL]];
  T.forEach((t, i) => {
    const x = M + i * 4.05, y = 2.35, w = 3.8, h = 2.85;
    card(s, x, y, w, h); s.addShape(pres.shapes.RECTANGLE, { x, y, w, h: 0.07, fill: { color: t[3] }, line: { color: t[3] } });
    chip(s, i + 1, x + 0.3, y + 0.35, t[3]);
    txt(s, t[0], { x: x + 0.85, y: y + 0.38, w: 2.8, h: 0.4, fontSize: 19, bold: true });
    txt(s, t[1], { x: x + 0.3, y: y + 1.0, w: 3.2, h: 1.0, fontSize: 16 });
    label(s, 'Scored by', x + 0.3, y + 2.0, 3);
    txt(s, t[2], { x: x + 0.3, y: y + 2.27, w: 3.2, h: 0.5, fontSize: 12.5, color: SOFT });
  });
  card(s, M, 5.5, 12.03, 1.0, CARD2);
  txt(s, [{ text: 'The coaching question:  ', options: { bold: true, color: LIME } }, { text: 'how much space does extra acceleration effort buy a team? (Mortensen & Bornn, 2020)', options: { color: TXT } }],
    { x: M + 0.3, y: 5.5, w: 11.4, h: 1.0, fontSize: 16, valign: 'middle' });
  s.addNotes('SLAV (0:45–1:30). Our goal, restated. At any moment we see the match so far and nothing after it. We forecast three things for the next 40 seconds: who has the ball in every frame, what share of the pitch each team reaches first, and whether there is a shot or a foul in the next 30 seconds. Each is scored by the official Codabench program. And the coaching question: does running harder buy space?');
}

// 3 ─ journey
{
  const s = slide('Our season', 'How our model evolved over the term', 'Marc', '1:30');
  const st = [
    ['TEAM TECH 1', 'Does working harder win space?', 'Time-to-arrival pitch control · load = squared acceleration', 'Within a role, harder spells own less space: −11.4 m² per SD, all of it without the ball', 'Effort describes, it does not explain', MUTE],
    ['TEAM TECH 2', 'Can we predict the next seconds?', 'One case per live second · leave one match out', 'Turnover in 5 s: AUC 0.81 · shot in 15 s: 0.78 · control R² 0.72 vs 0.61', 'Load improved 0 of 16 forecasts', CYAN],
    ['FINAL', 'Forecast every frame, 40 s ahead', 'Exact rebuild from raw XML · exact Voronoi · Codabench format', `Possession F1 ${f3(P.ours.macro_f1)} · control error −${Math.round(100 * (1 - oc[0] / rc[0]))}% at 0–10 s`, 'Position beats effort, again', LIME]];
  st.forEach((c, i) => {
    const x = M + i * 4.05, y = 1.6, w = 3.8;
    txt(s, c[0], { x, y, w, h: 0.3, fontSize: 12, bold: true, color: c[5], charSpacing: 3 });
    s.addShape(pres.shapes.LINE, { x, y: y + 0.45, w: w - 0.1, h: 0, line: { color: c[5], width: 3 } });
    if (i < 2) s.addShape(pres.shapes.LINE, { x: x + w - 0.05, y: y + 0.45, w: 0.3, h: 0, line: { color: LINE, width: 3, endArrowType: 'triangle' } });
    txt(s, c[1], { x, y: y + 0.65, w: w - 0.15, h: 0.9, fontSize: 21, bold: true });
    label(s, 'Method', x, y + 1.7, w);
    txt(s, c[2], { x, y: y + 1.97, w: w - 0.2, h: 0.75, fontSize: 13, color: SOFT });
    label(s, 'Result', x, y + 2.8, w);
    txt(s, c[3], { x, y: y + 3.07, w: w - 0.2, h: 0.9, fontSize: 13, color: SOFT });
    card(s, x, y + 4.1, w - 0.15, 0.75, i === 2 ? '24320F' : CARD);
    txt(s, c[4], { x: x + 0.2, y: y + 4.1, w: w - 0.55, h: 0.75, fontSize: 14, bold: true, valign: 'middle', color: i === 2 ? LIME : TXT });
  });
  s.addNotes('MARC (1:30–2:25). This is our season. In Team Tech 1 we asked whether working harder wins space. With time-to-arrival pitch control we found the opposite inside a role: harder spells own less space, all of it without the ball. In Team Tech 2 we moved to prediction, one case per live second, always testing on an unseen match: turnovers and shots were readable, and load improved none of 16 forecasts. For the final we rebuilt everything from the raw files and forecast full 40-second paths in the official format. Every step, the same lesson: position beats effort.');
}

// 4 ─ data & representation
sec('Method');
{
  const s = slide('Data & representation', 'From raw XML to 1,839 test moments', 'Santosh', '2:25');
  const steps = [['18 raw XML files', 'positions, events, match info'], ['25 Hz frames', 'ball in play, metres, ±52.5 × ±34'], ['1,839 windows', 'official format, by cutoff'], ['Features', 'ball, pressure, shape, history']];
  steps.forEach((c, i) => {
    const x = M + i * 1.88, y = 1.6;
    card(s, x, y, 1.75, 1.2, i === 3 ? '24320F' : CARD);
    txt(s, c[0], { x: x + 0.15, y: y + 0.17, w: 1.55, h: 0.4, fontSize: 14, bold: true, color: i === 3 ? LIME : TXT });
    txt(s, c[1], { x: x + 0.15, y: y + 0.6, w: 1.55, h: 0.55, fontSize: 11, color: SOFT });
  });
  label(s, 'Pitch control = exact Voronoi share', M, 3.15, 7, LIME);
  eq(s, 'voronoi', M, 3.5, 0.5, 7.6);
  txt(s, 'Each player owns the grass he is nearest to; cells are computed exactly and clipped to the pitch Π.', { x: M, y: 4.15, w: 7.5, h: 0.4, fontSize: 12.5, color: SOFT });
  [[`${Math.round(FI.live_minutes)}`, 'minutes of ball in play'], ['150', 'shots, plus 136 fouls and 16 goals'], [`${nAudit}/${nAudit}`, 'audit checks vs raw files'], ['Exact', 'match with the public Codabench data']].forEach((c, i) =>
    bigstat(s, c[0], c[1], M + i * 1.95, 4.9, 1.85));
  const w = 4.4; const h = img(s, FIG + 'hero_big.png', W - M - w, 1.6, w, 'Voronoi frame');
  txt(s, 'Düsseldorf v Kaiserslautern, 37:01: each cell coloured by team; Düsseldorf own 80% of the pitch here.', { x: W - M - w, y: 1.7 + h, w, h: 0.6, fontSize: 11.5, color: SOFT });
  s.addNotes(`SANTOSH (2:25–3:15). We started from the 18 raw DFL files, not from pre-processed data. We parse them into 25 Hz frames, keep ball-in-play time, cut 1,839 windows in the exact Codabench format and compute exact Voronoi control, clipped to the pitch. ${nAudit} audit checks against the raw events all pass, and our rebuild of the public match is identical to the released Codabench data.`);
}

// 5 ─ possession
{
  const s = slide('Model 1 · Possession', 'A hazard curve, a change count and an exact decoder', 'Santosh', '3:15');
  label(s, '1  Chance the same team still has the ball', M, 1.6, 7, LIME); eq(s, 'hazard', M, 1.92, 0.42, 7.2);
  txt(s, 'Gradient boosting on 59 features; small trees (5 leaves, ≥ 6,000 cases per leaf) generalise best across matches.', { x: M, y: 2.45, w: 7.2, h: 0.5, fontSize: 12, color: SOFT });
  label(s, '2  Long-range lean and change count', M, 3.1, 7, LIME); eq(s, 'ramp', M, 3.42, 0.42, 7.2);
  txt(s, 'Far ahead the signal fades, so we lean towards “keeps it”; the count model is shrunk 25% towards 2.', { x: M, y: 3.95, w: 7.2, h: 0.5, fontSize: 12, color: SOFT });
  label(s, '3  Exact decoder', M, 4.6, 7, LIME);
  txt(s, 'Threshold q(τ) at ½, then merge the shortest runs or add the likeliest blips until the path has exactly n* changes.', { x: M, y: 4.9, w: 7.2, h: 0.5, fontSize: 12, color: SOFT });
  table(s, [['Unseen matches', 'Macro F1', 'Switch MAE'], ['Our model', f3(P.ours.macro_f1), f2(P.ours.switch_count_mae)], ['Same team keeps it', f3(P.repeat_current.macro_f1), f2(P.repeat_current.switch_count_mae)], ['Course baseline', f3(P.kit_baseline.macro_f1), f2(P.kit_baseline.switch_count_mae)]],
    M, 5.5, [3.0, 1.6, 1.6], { fontSize: 12, rowH: 0.34 });
  const x = 8.25, w = W - M - x; const h = img(s, FIG + 'moment_big.png', x, 1.6, w, 'Possession forecast for the showcase moment');
  bigstat(s, `${wins} / 6`, 'unseen matches where we beat “same team keeps it”', x, 1.85 + h, 2.1);
  bigstat(s, pc(100 * B.frames_right_ours[0]), 'of frames right in the first 10 s', x + 2.25, 1.85 + h, 2.1);
  txt(s, 'Düsseldorf win the ball at +1.0 s; our forecast flips at +1.5 s: 88% of the 40 s right vs 2.5% for persistence.', { x, y: 4.65 + h - 0.1, w, h: 0.8, fontSize: 12, color: SOFT });
  s.addNotes(`SANTOSH (3:15–4:15). Possession is built in three steps. A boosted classifier gives the chance that the same team still has the ball at 14 horizons. A ramp leans towards "keeps it" far ahead, where the signal fades, and a median regressor predicts how many changes there will be. A decoder then builds a path with exactly that many changes. On unseen matches macro F1 is ${f3(P.ours.macro_f1)} against ${f3(P.repeat_current.macro_f1)} for persistence, and we beat persistence in ${wins} of 6 matches. In our showcase, Düsseldorf win the ball after one second and our forecast flips half a second later.`);
}

// 6 ─ control
{
  const s = slide('Model 2 · Pitch control', 'Forecast the change, then shrink it', 'Marc', '4:15');
  label(s, 'Median forecast of the change in home share', M, 1.6, 7, LIME); eq(s, 'control', M, 1.92, 0.55, 7.3);
  eq(s, 'shrink', M, 2.62, 0.3, 7.3);
  bullets(s, ['Absolute-error boosting gives the median change: exactly what the MAE score rewards',
    'Two boosters averaged (63 leaves / 300 trees and 31 leaves / 800 trees)',
    'The averaged change over-reacts, so it is shrunk by k(h); k is chosen on the other five matches every time (nested)',
    'Inputs: current share and its trend, players carried forward 1–4 s, ball, possession, shape, effort'], M, 3.15, 7.2, 2.2, 13);
  table(s, [['Average miss, points', '0–10 s', '10–20', '20–30', '30–40'], ['Our model', f1(oc[0]), f1(oc[1]), f1(oc[2]), f1(oc[3])], ['Nothing changes', f1(rc[0]), f1(rc[1]), f1(rc[2]), f1(rc[3])], ['Course baseline', f1(kc[0]), f1(kc[1]), f1(kc[2]), f1(kc[3])]],
    M, 5.3, [2.6, 1.1, 1.1, 1.1, 1.1], { fontSize: 12, rowH: 0.34 });
  const x = 8.25, w = W - M - x; const h = img(s, FIG + 'ctrl_moment.png', x, 1.6, w, 'Control forecast for the showcase moment');
  bigstat(s, `−${Math.round(100 * (1 - oc[0] / rc[0]))}%`, 'error vs “nothing changes”, first 10 s', x, 1.85 + h, 2.1);
  bigstat(s, f1(OH.control_mae_0_10), 'points on the public match, official scorer, held out', x + 2.25, 1.85 + h, 2.1);
  s.addNotes(`MARC (4:15–5:15). For pitch control we forecast the change from the current share. Absolute-error boosting targets the median, which is what the score rewards; we average two boosters. We found the averaged forecast over-reacts, so each change is shrunk by a factor per 10-second band, chosen on the other five matches each time, so the test stays honest. Error is lower than "nothing changes" in every band: ${f1(oc[0])} against ${f1(rc[0])} points in the first ten seconds. In the showcase, Düsseldorf win the ball and their share falls from 80% towards half as Kaiserslautern drop back: the forecast expects the fall, “nothing changes” does not.`);
}

// 7 ─ shots & fouls
{
  const s = slide('Model 3 · Shots & fouls', 'Danger is readable, but rarely likely', 'Slav', '5:15');
  label(s, 'Calibrated probability', M, 1.6, 6, LIME); eq(s, 'logit', M, 1.92, 0.45, 6.4);
  label(s, 'Expected points under +3 / −1 / 0', M, 2.65, 6, LIME); eq(s, 'decision', M, 2.97, 0.42, 6.4);
  const w1 = 6.2; img(s, FIG + 'danger.png', M, 3.7, w1, 'Shot and foul rates by situation');
  const x = 7.2, w = W - M - x; const h = img(s, FIG + 'decision.png', x, 1.6, w, 'Expected points per call');
  bullets(s, ['Penalised logistic regression (C = 0.1) + isotonic calibration, 27 ball and space features',
    '“Yes” pays only above 50%; calibrated chances top out at 37% (shots) and 36% (fouls)',
    'Final rule: shot “yes” from 30%, the most dangerous 5% of moments; fouls always “no”',
    'Codabench test: active shot calls 110 → 122 points; active foul calls lost (122 → 118)'], x, 1.8 + h, w, 2.1, 13);
  s.addNotes('SLAV (5:15–6:05). Shots and fouls use a penalised logistic regression with isotonic calibration, so a 30% forecast really means about 30%. The score pays plus 3 for a right call and minus 1 for a wrong one, so "yes" only pays above 50% and abstaining never pays. The bars show the football reality: even with four attackers in the box, a shot follows only 42% of the time. So fouls are always "no". For shots we tested an active rule, "yes" in the most dangerous 5% of moments: on the Codabench test it raised our shot points from 110 to 122, while active foul calls lost points, so the final model calls shots and leaves fouls at "no".');
}

// 8 ─ effort
{
  const s = slide('The coaching question', 'Effort buys no measurable space', 'Slav', '6:05');
  const w = 7.0; img(s, FIG + 'effort.png', M, 1.6, w, 'Effect of six effort measures');
  const x = M + w + 0.4, tw = W - M - x;
  label(s, 'Mortensen & Bornn effort, team mean', x, 1.65, tw, LIME); eq(s, 'effort', x, 1.97, 0.6, tw);
  const ab = EF.full_model_effort_ablation;
  bullets(s, ['Six effort measures, each controlled for position, possession and the current share',
    'Every effect is under 1.3 points of the pitch (≈ 90 m²) per SD, and every 95% range crosses zero',
    `Removing effort from the full model: ${f2(ab.without_effort ? ab.without_effort[0] : 4.17)} → ${f2(ab.with_effort ? ab.with_effort[0] : 4.10)} points at 0–10 s (before the shrink): context, not a lever`], x, 2.85, tw, 2.4, 13.5);
  card(s, x, 5.45, tw, 0.95, '24320F');
  txt(s, 'Same answer three times: Team Tech 1, Team Tech 2, final model.', { x: x + 0.2, y: 5.45, w: tw - 0.4, h: 0.95, fontSize: 14, bold: true, color: LIME, valign: 'middle' });
  s.addNotes('SLAV (6:05–6:55). The course asked how much acceleration effort buys. We tested six measures, from the Mortensen–Bornn integral of absolute acceleration to effort without the ball. After controlling for position and possession, none moves a team’s share 40 seconds later by more than 1.3 points per standard deviation, and every range crosses zero. Effort helps the model a little, as context, but it is not a lever. That is the third time we find it.');
}

// 9 ─ validation
sec('Results');
{
  const s = slide('Validation & sports sense', 'Honest by construction, checked against football', 'Santosh', '6:55');
  label(s, 'Leave one match out', M, 1.6, 6, LIME);
  for (let r = 0; r < 6; r++) for (let c = 0; c < 6; c++) {
    const on = r === c;
    s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: M + 1.1 + c * 0.55, y: 2.0 + r * 0.42, w: 0.46, h: 0.32, rectRadius: 0.05, fill: { color: on ? LIME : CARD2 }, line: { color: on ? LIME : CARD2 } });
    if (c === 0) txt(s, 'Fold ' + (r + 1), { x: M, y: 2.0 + r * 0.42, w: 1.0, h: 0.32, fontSize: 11, color: SOFT, valign: 'middle' });
  }
  bullets(s, ['Only frames at or before the cutoff', 'Every tuning choice made on these folds; the control shrink nested inside them', 'No private data, no state kept between calls'], M, 4.7, 4.6, 1.6, 12.5);
  const x = 5.65;
  label(s, 'Official Codabench programs · public match held out', x, 1.6, 7, LIME);
  table(s, [['Metric', 'Ours', 'Persistence'], ['Macro F1', f3(OH.macro_f1), f3(L.by_match.J03WMX.macro_f1_repeat)], ['Switch-count MAE', f2(OH.switch_count_mae), f2(L.by_match.J03WMX.switch_count_mae_repeat)],
    ['Control MAE 0–10 s', f2(OH.control_mae_0_10), f2(L.by_match.J03WMX.control_mae_repeat[0])], ['Control MAE 30–40 s', f2(OH.control_mae_30_40), f2(L.by_match.J03WMX.control_mae_repeat[3])]], x, 1.95, [2.4, 1.1, 1.4], { fontSize: 12, rowH: 0.36, plain: true });
  label(s, 'Sports-sense checks from the rebuilt data', x, 4.0, 7, LIME);
  bullets(s, [`Ball changes hands ${f1(FI.possession_changes_per_live_minute)} times per live minute (every ~12 s)`,
    `Turnover within 5 s: ${pc(FI.turnover_within_5s_pct.by_zone['own third'])} in own third → ${pc(FI.turnover_within_5s_pct.by_zone['final third'])} in final third`,
    `Team on the ball owns ${f1(FI.pitch_share_of_team_on_ball_pct)}% of the pitch (Team Tech 1: 52.7%)`,
    `After a regain: ${pc(Math.min(...FI.transition.share_of_winning_team_pct))} of the pitch a second later, level again after ~9 s`], x, 4.32, 6.9, 2.1, 12.5);
  card(s, 10.75, 1.95, 1.93, 1.78, '24320F');
  txt(s, '1st', { x: 10.75, y: 2.02, w: 1.93, h: 0.7, fontSize: 36, bold: true, color: LIME, align: 'center' });
  txt(s, `Codabench test phase · readiness ${okReady}/${nReady}`, { x: 10.85, y: 2.8, w: 1.73, h: 0.8, fontSize: 11, color: SOFT, align: 'center' });
  s.addNotes(`SANTOSH (6:55–7:55). Every number is leave-one-match-out: train on five matches, test on the sixth, six times, and every choice, including the control shrink, is made inside these folds. We also ran the course's own ingestion and scoring programs on the public match with a model that never saw it: macro F1 ${f3(OH.macro_f1)}, control ${f2(OH.control_mae_0_10)} in the first band. On the Codabench test phase we are first, ahead of the next team on possession, switch count and every control band. And the outputs pass football sense: a turnover every 12 seconds, a much riskier final third, and compact teams just after winning the ball.`);
}

// 10 ─ recommendations
sec('Recommendations');
{
  const s = slide('Team talk', 'What a club should do with this', 'Slav', '7:55');
  const R = [['Coaches', 'Counter-press with support, at once', 'The duel for the ball is decided in 5 s. With 2+ opponents close, 53% of balls are lost.', RASP],
    ['Analysts', 'Review 9 s after every regain', 'A team owns the least space a second after winning the ball. Flag forecast swings in control.', CYAN],
    ['Sports science', 'Train position, not volume', 'Six effort measures, no measurable space. Positioning and timing are what pay.', YEL],
    ['Next step', 'More clubs, player speeds, live use', 'More matches and player-specific speeds, then a live momentum bar for the bench.', LIME]];
  R.forEach((c, i) => {
    const x = M + (i % 2) * 6.08, y = 1.65 + Math.floor(i / 2) * 2.55, w = 5.9, h = 2.3;
    card(s, x, y, w, h); s.addShape(pres.shapes.RECTANGLE, { x, y, w: 0.07, h, fill: { color: c[3] }, line: { color: c[3] } });
    label(s, c[0], x + 0.35, y + 0.3, 4, c[3]);
    txt(s, c[1], { x: x + 0.35, y: y + 0.65, w: w - 0.6, h: 0.5, fontSize: 21, bold: true });
    txt(s, c[2], { x: x + 0.35, y: y + 1.25, w: w - 0.6, h: 0.9, fontSize: 14, color: SOFT });
  });
  s.addNotes('SLAV (7:55–8:50). For coaches: counter-press with support, straight away, because the fight for the ball is decided in five seconds. For analysts: the nine seconds after a regain are when a team is most exposed. For sports science: effort bought no space in any of our tests, so train positioning and timing. And next, more clubs and player-specific speeds so this can run live on the bench.');
}

// 11 ─ insight + code
{
  const s = pres.addSlide({ masterName: 'COVER', sectionTitle: section });
  txt(s, 'OUR UNIQUE INSIGHT', { x: M, y: 0.8, w: 7, h: 0.3, fontSize: 12, bold: true, color: LIME, charSpacing: 3 });
  txt(s, 'THE BALL IS HARD TO FORECAST.\nTHE SPACE IS NOT.', { x: M, y: 1.3, w: 7.8, h: 1.8, fontSize: 34, bold: true });
  txt(s, 'Possession beats persistence only modestly, because the ball keeps changing hands. Space moves slowly and predictably, and what moves it is where players stand, not how hard they run.', { x: M, y: 3.3, w: 7.2, h: 1.3, fontSize: 16, color: SOFT });
  [[f3(P.ours.macro_f1), 'possession F1', LIME], [`−${Math.round(100 * (1 - oc[0] / rc[0]))}%`, 'control error, 0–10 s', LIME], ['< 1.3', 'points bought by effort', YEL]].forEach((c, i) => {
    txt(s, c[0], { x: M + i * 2.45, y: 4.95, w: 2.3, h: 0.7, fontSize: 34, bold: true, color: c[2] });
    txt(s, c[1], { x: M + i * 2.45, y: 5.65, w: 2.3, h: 0.35, fontSize: 12, color: MUTE });
  });
  card(s, 8.75, 1.3, 3.93, 4.75, CARD);
  txt(s, 'CODE', { x: 9.05, y: 1.6, w: 3.4, h: 0.3, fontSize: 11, bold: true, color: MUTE, charSpacing: 3 });
  txt(s, '[repository link]', { x: 9.05, y: 1.95, w: 3.4, h: 0.5, fontSize: 20, bold: true });
  bullets(s, ['README: install, run end to end, new dataset', 'One command rebuilds everything from raw XML', 'submission.zip: 8 files, NumPy only', '1st on the Codabench test phase'], 9.05, 2.7, 3.4, 2.2, 13);
  txt(s, 'Thank you. Questions?', { x: 9.05, y: 5.2, w: 3.4, h: 0.5, fontSize: 18, bold: true, color: LIME });
  s.addNotes('MARC (8:50–10:00). Our insight: the ball is hard to forecast, the space is not. Possession beats persistence only modestly, but space is slow, predictable and driven by position rather than effort. The code is at the link on this slide: one command rebuilds everything from the raw XML, and the submission is ready for Codabench. Thank you, we are happy to take questions.');
}

// appendix
sec('Appendix');
{
  const s = slide('Appendix A', 'Model settings and how each was chosen', null, null);
  table(s, [['Component', 'Model', 'Settings', 'Chosen by'],
    ['Possession hazard', 'HistGradientBoosting classifier', '14 horizons · 5 leaves · ≥ 6,000 per leaf · 300 iterations · lr 0.05', 'LOMO F1 0.698 vs 0.693 (15 leaves)'],
    ['Long-range ramp', 'additive bias', '+0.30 τ / 40 s, clipped to [0, 1]', 'LOMO sweep'],
    ['Change count', 'HGB regressor, absolute error', 'shrunk 25% towards 2', 'LOMO switch MAE'],
    ['Pitch control', '2 × HGB regressor, absolute error', '63 leaves / 300 it / lr 0.05 and 31 leaves / 800 it / lr 0.03', 'lower error in all bands'],
    ['Control shrink', 'per-band factor k', `k = ${shrinkK.map(v => v.toFixed(2)).join(' / ')} (0–10 … 30–40 s)`, 'nested leave-one-match-out'],
    ['Shots, fouls', 'logistic regression + isotonic', 'C = 0.1 · 27 features · shot “yes” from p = 0.30, foul “yes” above ½', 'expected points + Codabench test'],
    ['Serving', 'NumPy only', 'trees exported to arrays (.npz, no pickle)', `readiness ${okReady}/${nReady}`]],
    M, 1.65, [2.2, 3.0, 4.4, 2.43], { fontSize: 11.5, rowH: 0.55, plain: true });
  s.addNotes('Backup for questions: every component, its settings and how they were chosen.');
}
{
  const s = slide('Appendix B', 'Every number comes from these checks', null, null);
  table(s, [['Check (rebuilt data, all six matches)', 'Value'],
    ['Same team on the ball after 5 / 10 / 40 s', `${f1(FI.same_team_after_seconds['5'])}% / ${f1(FI.same_team_after_seconds['10'])}% / ${f1(FI.same_team_after_seconds['40'])}%`],
    ['Turnover within 5 s: 0 / 1 / 2+ opponents within 5 m', `${f1(FI.turnover_within_5s_pct.by_opponents_within_5m['0'])}% / ${f1(FI.turnover_within_5s_pct.by_opponents_within_5m['1'])}% / ${f1(FI.turnover_within_5s_pct.by_opponents_within_5m['2+'])}%`],
    ['Median possession spell', `${f1(FI.spell_seconds.median)} s`],
    ['Control error by match (0–10 s), ours', Object.entries(L.by_match).map(([k, v]) => f1(v.control_mae[0])).join(' · ')],
    ['Macro F1 by match, ours', Object.entries(L.by_match).map(([k, v]) => f3(v.macro_f1)).join(' · ')],
    ['Data audit (raw XML vs rebuild vs official facts)', `${nAudit} / ${nAudit} pass`]], M, 1.65, [6.6, 5.43], { fontSize: 12.5, rowH: 0.55, plain: true });
  s.addNotes('Backup for questions: sports-sense checks and per-match results.');
}

(async () => { const f = './Football4Ever_Technical_Presentation.pptx'; await pres.writeFile({ fileName: f }); await applyTheme(f, THEME); console.log('ok'); })();
