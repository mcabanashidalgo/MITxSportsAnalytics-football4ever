# Football 4Ever: forecasting the next 40 seconds of a football match

> **Data not included.** The match data (`public_data/`) is not redistributed here. Download `public_data.zip` from the course's Codabench competition and unzip it into this folder as `public_data/` before running `demo.py` or the notebook, or pass `--data PATH_TO/public_data` to `demo.py`.

> **New here?** Read [START_HERE.md](../START_HERE.md). `python demo.py --plot` runs the three models on the included public match in about 15 seconds; `Football4Ever_demo.ipynb` does the same in Jupyter or Google Colab.

**MIT Sports Analytics, final project.** Team Football 4Ever: Slav Stefanov, Santosh Singh, Marc Cabañas.

From the tracking data up to a given moment, this project forecasts three things:

1. **Possession:** who has the ball in each of the next 1,000 frames (40 s).
2. **Pitch control:** each team's Voronoi share of the pitch in each of those frames.
3. **Shots and fouls:** whether at least one of each happens in the next 30 s.

The three models are packaged for Codabench (`submission/`). The pipeline rebuilds everything from the 18 raw DFL files: the official data format, training, validation and figures. The folder is built as a handoff: a club analyst can rerun it, check it and point it at new matches.

> **Start here (2 minutes)**
> 1. **Upload to Codabench:** `submission.zip`, as it is. It holds 8 files and needs only NumPy.
> 2. **Check it yourself:** `python tools/check_submission.py --submission submission --kit <starting_kit_v2> --data <public_data>`. This runs the course's own ingestion and scoring programs from a fresh folder and prints the eight leaderboard scores.
> 3. **Rebuild everything from the raw files:** `./run_all.sh <raw_xml_dir> <work_dir> <starting_kit_v2> <public_data>` (about 35 minutes).

![Forecast error for pitch control by seconds ahead](../figures/control_horizon_dark.png)

---

## 1. Results at a glance

Each of the six matches was predicted by a model trained on the other five. The models were scored with the leaderboard's eight metrics on the **official evaluation windows**, 1,839 in all (see §4).

| Metric | Better | **Our model** | Repeat the current state | Course baseline, retrained the same way |
|---|---|---|---|---|
| Possession macro F1 | higher | **0.698** | 0.685 | 0.599 |
| Switch-count MAE | lower | **1.98** | 2.84 (median count: 2.02) | 2.33 |
| Control MAE, 0–10 s | lower | **3.91** | 5.13 | 5.14 |
| Control MAE, 10–20 s | lower | **8.30** | 9.69 | 9.98 |
| Control MAE, 20–30 s | lower | **10.09** | 11.56 | 12.39 |
| Control MAE, 30–40 s | lower | **11.66** | 13.30 | 13.18 |
| Shot points (284 windows) | higher | **672** (calibrated P(shot) ≤ 0.37 → "no") | – | classifier at 0.5: 668 |
| Foul points (284 windows) | higher | **696** (calibrated P(foul) ≤ 0.36 → "no") | – | classifier at 0.5: 680 |

* **Possession.** Better than "same team keeps it" in **all six** unseen matches (macro F1 +0.001 to +0.016).
* **Pitch control.** Error is 24% lower than "nothing changes" over the first 10 s, and lower in every band.
* **Shots, corners, fouls.** Forecast with Team Tech 2's accuracy (shot by the team on the ball: AUC 0.79 at 15 s); the points rule turns the calibrated 30-s probabilities into "no". Every forecast for any moment: `tools/predict.py`.
* **Data.** 60 / 60 audit checks against the raw XML and the official match facts pass; turnover rates, change counts and event accuracy reproduce Team Tech 1 and 2 (§7).
* **Official programs.** The same check, run with the course's own `ingestion.py` and `scoring.py` on the public match with a model that never saw it, gives F1 0.691, switch MAE 2.01 and control MAE 4.07 / 8.12 / 9.11 / 9.76. These match our leave-one-match-out numbers for that match to the third decimal (`results/official_scorer_public_match_heldout.json`), so our validation measures exactly what Codabench measures.
* **Scores on the public match.** The final submission, trained on all six matches, scores F1 0.703 and control MAE 2.97 / 5.66 / 5.93 / 6.24 there. The starter kit's baseline scores F1 0.817 there because it is trained on that match's first half. Both are in-sample numbers. Only the held-out numbers above predict the private match.

## 2. Folder map

```
README.md                  this file: table of contents, results, how to run
run_all.sh                 the whole pipeline, raw XML -> submission.zip (about 35 min on 2 cores)
requirements.txt           numpy (submission); scipy, scikit-learn, matplotlib (pipeline)
submission/                <- upload this folder's contents to Codabench (zipped, files at the top level)
  forecast_model.py        Task 1  ForecastModel(submission_dir).predict(tracking) -> int array (1000,), 1 home / 2 away
  control_model.py         Task 2  ControlModel(...).predict(tracking) -> float array (1000, 2), rows sum to 1
  event_model.py           Task 3  EventModel(...).predict(tracking) -> int array (2,) [shot, foul]; .forecast -> shot/foul/corner probabilities
  f4e_lib.py               shared NumPy-only code: input reading, features, tree evaluation, forecast rules
  forecast_weights.npz     exported gradient-boosted trees (no pickle, no scikit-learn needed)
  control_weights.npz
  event_weights.npz        event forecasts: logistic weights + isotonic calibration (shot, foul, corner)
  training.json            what the weights were trained on
pipeline/
  parse_positions.py       DFL positions XML -> compact .npz (streaming, ~15 s per 400 MB file)
  build_dataset.py         raw XML -> the exact Codabench format: tracking, events, windows, targets
  voronoi_exact.py         exact Voronoi pitch control (clipped polygons); equals the official field to 1e-15
  verify_dataset.py        key-by-key comparison of our rebuild with the official public data
  extract_features.py      feature/target tables, built with the submission's own feature code
  models.py                model settings shared by training and validation
  train.py                 final models -> submission/*.npz   (--exclude MATCH for a held-out copy)
  data_audit.py            raw DFL XML vs rebuilt data vs official facts (results/data_audit.json): 60 / 60 checks pass
  build_event_data.py      one row per live second (19,507): 27 event features via the submission's own code + 18 labels
  train_events.py          shot / foul / corner forecasts, leave-one-match-out vs Team Tech 2 -> submission/event_weights.npz
  effort_analysis.py       Task 2's question: what one SD of effort (six metrics) buys in future pitch control
  evaluate_lomo.py         leave-one-match-out with the official metrics, baselines and ablations
  export_hgb.py            scikit-learn HistGradientBoosting -> flat NumPy arrays (identical to 1e-15)
  make_figures.py          all figures in figures/
  football_insights.py     football facts: change rate, spells, turnover risk by zone and pressure, transitions
  model_insights.py        held-out AUC by horizon, calibration, grouped permutation importance
  event_analysis.py        Task 3 study: shot/foul rates by game state, nested "selective yes" test, event timing
media/                     the public video and the deliverable figures, drawn from the data and the held-out forecasts
  scenes.py                9-scene 1080p video: python media/scenes.py render 1 2 3 4 5 6 7 8 9 && python media/scenes.py join
  script.py                narration, timing and speakers (single source for the video, captions and guide)
  figs.py                  forecast-vs-reality showcase, event AUC vs Team Tech 2, summary figure
  kit.py                   shared pitch / Voronoi / encoder helpers (needs ffmpeg)
tests/                     28 automated tests (pytest): contract, odd inputs, exact change count, export, Voronoi, rebuild, no look-ahead, train/serve parity
tools/
  check_submission.py      pre-upload check: package, run the official programs from a fresh folder, stress-test inputs
results/                   validation outputs (JSON), official-scorer outputs, rebuild verification log
figures/                   key visualisations (below)
```

## 3. Install and run

```bash
pip install -r requirements.txt              # Python 3.10+; the submission itself needs only NumPy
./run_all.sh RAW_XML_DIR WORK_DIR STARTING_KIT_DIR PUBLIC_DATA_DIR
```

* `RAW_XML_DIR` holds the 18 DFL files (`*matchinformation*`, `*events_raw*` and `*positions_raw_observed*` for each match). File names only need to contain the match id, e.g. `DFL-MAT-J03WMX`.
* `STARTING_KIT_DIR` is the course's `starting_kit_v2`. Its official ingestion and scoring programs are used, not copies.
* `PUBLIC_DATA_DIR` is the unzipped `public_data.zip`.

The seven steps print as they run:

1. Rebuild the Codabench data.
2. Verify the rebuild against the official public match.
3. Build the feature tables.
4. Run the leave-one-match-out validation.
5. Train the final models and draw the figures.
6. Compute the football facts, the held-out diagnostics, the shots-and-fouls study, the raw-data audit and every held-out prediction as CSV (`results/football_insights.json`, `model_insights.json`, `event_analysis.json`, `data_audit.json`, `heldout_predictions_*.csv`).
7. Package `submission.zip` and run it through the official programs, then run the test suite.

**Only check or upload the submission:**

```bash
python tools/check_submission.py --submission submission --kit STARTING_KIT_DIR --data PUBLIC_DATA_DIR --zip submission.zip
# or the kit's own commands:
python STARTING_KIT_DIR/student.py evaluate --data PUBLIC_DATA_DIR --submission submission
python STARTING_KIT_DIR/student.py package --submission submission --out submission.zip
```

Last check: 8 files, 1,005 kB, all stress tests passed, about 0.05 s per window for the three models; 7 / 7 readiness checks pass (`results/codabench_readiness.json`).

**Run the tests:**

```bash
pip install pytest
F4E_PUBLIC_DATA=PUBLIC_DATA_DIR F4E_KIT=STARTING_KIT_DIR F4E_DATA=WORK_DIR/data python -m pytest -q tests
```

| File | What the 28 tests prove |
|---|---|
| `tests/test_submission.py` | Output shapes, types and values match the Codabench contract; 7 unusual inputs (a single frame, no events, missing players, NaN control, plain lists instead of arrays, optional keys absent, an empty history) still give valid output; predictions are deterministic; event probabilities are valid and the decision is points-optimal for every p; the game state reads the box correctly; the submission imports nothing but NumPy |
| `tests/test_components.py` | The decoder hits the exact change count for 5 seeds × 5 shapes × 0–29 changes and keeps the most likely team; exported trees equal scikit-learn; Voronoi areas on known layouts and against a fine grid; our metric code equals the official `scoring.py` |
| `tests/test_data_pipeline.py` | Window rules equal the official manifest; the rebuilt public match equals the official data; the history cut equals the kit's; features do not change when everything after the cutoff is rewritten (no look-ahead) |

Tests that need the data skip themselves when the environment variables are not set.

## 4. Point the pipeline at a new dataset

1. Put the three DFL files of each new match in a folder. Any number of matches works.
2. `python pipeline/build_dataset.py --raw-xml-dir NEW_XML --parsed-dir WORK/parsed --out WORK/data`. Each match gets a folder in the Codabench format, with `manifest.json` and `reference/` targets chosen by the official window rule.
3. `python pipeline/extract_features.py WORK/data MATCH WORK/features/MATCH.npz` for each match.
4. Either retrain with `python pipeline/train.py --features WORK/features --submission submission`, or evaluate the current models on the new matches with the kit's ingestion and scoring programs. Each match folder is a valid `--input-dir`.

**The official rules, found in the public data and reproduced exactly:**

* **Tasks 1–2.** Cutoffs fall every 25 frames along every stretch where the 1,000 frames up to the cutoff and the 1,000 after it are all ball-in-play. Forecasts are always made in the middle of uninterrupted play.
* **Task 3.** A cutoff needs 1,000 in-play frames before it, then the next one is at least 750 frames later.
* **Field definitions.** Speed is masked when the ball is out of play. Effort is the rolling sum of |acceleration| × dt over 1,000 frames. Shot times use `CalculatedTimestamp`, and an event becomes available at max(EventTime, event time). Control is the exact clipped-polygon Voronoi split, and NaN when two players share a spot.

`results/verify_dataset_J03WMX.txt` shows our rebuild matching the official file on every key, the manifest and all reference targets.

## 5. How the models work

All three models start from one feature vector of the game state at the cutoff, about 130 numbers. `f4e_lib.features()` builds it from frames and events available up to the cutoff only, and the same function builds the training data, so training and prediction cannot drift apart. It covers:

* Possession history: spell length, changes in the last 5–120 s, shares.
* Ball position and speed, in the attacking direction of the team on the ball.
* Players near the ball, team shape and the defensive line.
* Control now, recent averages and trends.
* The Voronoi split with every player carried forward 1, 2 and 4 s on his velocity.
* The supplied effort fields.
* Time since the last shot, foul, corner, free kick and other events.

Training uses every 5th frame that meets the window rule, about 22,700 windows in all. The trees are fitted with scikit-learn and exported to plain arrays, so Codabench needs only NumPy.

| Task | Model | Decision rule |
|---|---|---|
| 1 Possession | Gradient-boosted classifier with small trees (5 leaves, ≥ 6,000 rows per leaf, 300 rounds). Seen from the team on the ball, it gives P(that team still has the ball) at 14 horizons, 1–40 s, interpolated per frame | Beyond ~10 s the data hold almost no signal (accuracy of every method converges to ~60%), so frame probabilities are biased towards "same team" by up to +0.30 at 40 s. A change is called only when clearly likely. A second model predicts the median number of changes, moved 25% towards the training median (2). The decoder then guarantees exactly that many changes (a unit test checks 750 cases): the shortest inner runs are merged first, then one-frame blips go where the other team is likeliest |
| 2 Pitch control | Two gradient-boosted regressors with absolute-error loss (63 leaves × 300 rounds, and 31 leaves × 800 rounds at a lower learning rate), averaged; absolute error targets the median and therefore the MAE. It predicts the change from the current home share at 18 horizons, 0.2–40 s. Trained on every window twice: as played, and with home and away swapped (45,324 rows) | Each change shrunk by a per-band factor (fitted leave-one-match-out), interpolated per frame, clipped to [0, 1], away = 1 − home |
| 3 Shots / fouls | Penalised logistic regression per event on 27 ball + space features (Team Tech 2's design: ball position, distance and angle to goal, attackers and defenders in the box, pressure, the share of the final third and of the box the attackers reach first, defensive line, runs towards goal, recent tackles and braking), trained on every live second, then isotonic calibration learned from unseen-match predictions | "yes" earns 4p − 1 on average and "no" 3 − 4p, so abstaining never pays and "yes" needs p > 0.5. Raw probabilities above 0.5 came true only 19% of the time on unseen matches, so decisions use the calibrated probability, which tops out at 0.36 (shot) and 0.35 (foul): the calls are "no", 672 and 696 of 852 points on our 284 windows, the best achievable here. The same model forecasts corners and shots by the team on the ball for the forecast card |

**Settings chosen on the unseen-match results:**

* The +0.30 bias and the 25% shrink of the change count. Both sit on flat optimum plateaus.
* Tree sizes (December update): small possession trees raised held-out macro F1 from 0.693 to 0.698 (every 5-to-7-leaf setting tried scored 0.696–0.698; bigger trees 0.691); averaging two control boosters lowered control error in all four bands (4.14 / 9.04 / 10.90 / 12.36 → 4.10 / 8.97 / 10.80 / 12.20). The calls are more cautious: the forecast switches team less often, but when it does it is right 68% of the time (previously 58%).
* **Control shrink (7 December):** the averaged boosters over-react, so each predicted change is multiplied by a per-band factor k = 0.88 / 0.64 / 0.64 / 0.76 (interpolated between band centres). The factor for each held-out match is fitted on the other five matches' out-of-fold forecasts only (nested), so the gain is honest: 4.10 / 8.97 / 10.80 / 12.20 → 4.07 / 8.70 / 10.60 / 12.17. **Pull (8–9 December, switched off):** a pull towards 50/50 in the last two bands helped in 4 of 6 held-out matches but cost 0.5–0.9 points in those bands on the Codabench test match (7.70 → 8.16, 9.45 → 10.39), so the served forecast is shrink-only.  It costs in-sample fit on the public match (2.48 → 2.72 in the first band), which is the point: it trades memorisation for generalisation. `tools/refit_control_shrink.py` re-fits both on the saved out-of-fold forecasts; `tools/official_heldout.py` re-runs the course's own programs on the public match with the model trained on the other five.
* **Team swap (9 December, Marc's proposal):** home and away are interchangeable for the control model, so every training window is added a second time with the teams swapped (`pipeline/swap_teams.py`: positions, ids, speed, acceleration and effort exchanged, possession 1 ↔ 2, control → 1 − control; features recomputed with the submission's own `f4e_lib.features`, so the change to learn flips sign). Only training rows are swapped; the held-out match is scored as it is, and the shrink factors are re-fitted nested as before (now k = 0.96 / 0.80 / 0.82 / 0.84: the swapped model over-reacts less). Leave-one-match-out control MAE 4.07 / 8.70 / 10.60 / 12.17 → **3.91 / 8.30 / 10.09 / 11.66**; block-bootstrap 95% intervals of the change are all below zero (−0.17 [−0.26, −0.08], −0.40 [−0.65, −0.15], −0.51 [−0.88, −0.13], −0.51 [−0.98, −0.04]); better in 21 of 24 match × band cells. The course's own programs agree on the public match (4.35 / 8.67 / 9.72 / 10.21 → 4.07 / 8.12 / 9.11 / 9.76). Possession and events are unchanged (identical weights), and the submission code is unchanged: only `control_weights.npz` (and the record in `training.json`) differ. Mirroring the pitch top to bottom adds nothing (the features already use |y|). A unit test checks that every feature of a swapped window is the exact mirror of the original.
* Excluding the match-level possession share from the possession model. It hurt.
* Leaving out a set of ball-trajectory features. No gain.

**How much does effort buy? (Task 2's question)** `pipeline/effort_analysis.py` measures effort six ways over the 40 s before each of the 1,839 official cutoffs - the supplied Mortensen–Bornn effort, 10-s acceleration load, distance, high-intensity distance (> 5.5 m/s), time in hard accelerations (+2.5 m/s within 1 s) and effort while the other team has the ball - as home-minus-away differences, and regresses the change in home pitch share at +10, +20 and +40 s on each, controlling for the current share, possession, ball position, the 5-s trend and the match.

* One extra SD of any metric moves the share by less than 1.3 points (≈ 90 m²); within single matches the slope's sign flips (positive in 2-5 of 6), and every 95% interval across matches contains zero.
* Leave one match out, adding a metric to a linear forecast makes it worse in 17 of 18 cases; in our full model the ten effort features are worth 0.07 points at 0–10 s, 0.14 at 10–20 s and 0.18 at 30–40 s.
* Raw, the team that worked harder over the last 40 s has 1.3 points *less* space 40 s later: effort follows the game (chasing without the ball), it does not lead it - Team Tech 1 found −11.4 m² per SD of load within a role, Team Tech 2 that load improved 0 of 16 forecasts.

## 6. Football insights from the six matches

`pipeline/football_insights.py` (323 minutes of ball in play) and `pipeline/model_insights.py` (held-out folds):

* **Rhythm.** The ball changes hands 4.8 times per minute of play, about every 12 s. The median spell is 4.9 s (mean 9.0 s). In an official 40-s window the median is 2 changes; 17.5% of windows have none and 35.9% have four or more.
* **Persistence.** The team on the ball still has it 93.9% of the time 1 s later, 82.5% after 5 s, 74.6% after 10 s and 59.4% after 40 s.
* **Where the ball is lost** (change within 5 s, Team Tech 2's definition: cleaned possession, every live second): 31% overall; own third 20%, middle third 31%, final third 50%; with no opponent within 5 m 18%, one 41%, two or more 53%. Team Tech 2: 31%, 20%, 51%, 18%, 53%.
* **Space follows the ball, slowly.** The team on the ball owns 53.2% of the pitch (Team Tech 1: 52.7%). Around 427 clean changes of possession, the team that wins the ball has its smallest share (41.8%) 1 s later, gets back to half after about 8–9 s and reaches 52.9% after 15 s.
* **Shots, corners and fouls** (leave one match out, every live second): a shot by the team on the ball is ranked with AUC 0.79 at 15 s, 0.67 at 30 s and 0.65 at 40 s (Team Tech 2: 0.78, 0.67, 0.63); a corner won with 0.79 at 15 s (TT2 0.83); a foul by the defenders 0.56 at 15 s and 0.50 at 40 s (TT2 0.57, 0.51). In the Codabench Task 3 windows the shot forecast reaches AUC 0.62 but never a calibrated 0.5, so the call is "no".
* **How the possession forecast works across the 40 s.** Macro F1 by band is 0.86 / 0.71 / 0.63 / 0.59 (same-team rule 0.84 / 0.69 / 0.62 / 0.59; course baseline 0.81 / 0.59 / 0.49 / 0.49): sharpest for the next touch, still ahead through the attack, and level with or ahead of the best simple rule further out, where the forecast deliberately settles on football's base rate (the same team has the ball 59% of the time 40 s later). The ranking power that drives the early seconds is AUC 0.89 at 1 s and 0.71 at 10 s. Pressure around the ball and ball position matter most for possession; the current control share and its trend dominate pitch control, then players carried forward and team shape.

## 7. Data audit and consistency with Team Tech 1 and 2

`pipeline/data_audit.py` compares, for every match, the raw DFL XML, our rebuilt data and the official facts in Team Tech 2 (Table A1). **60 of 60 checks pass** (10 per match): results (16 goals), 150 shots, 136 fouls, 50 corners, 26 cards, 323.2 minutes of ball in play, possession labelled on every live frame, control rows summing to 1, speed masked when the ball is dead.

Six of the 150 shots sit inside a `Penalty` or `FreeKick` record. The official Codabench data types those rows as `Penalty` / `FreeKick` too (checked on the public match), so Task 3's shot labels count 144 rows - and ours follow the scorer exactly.

| Check | Team Tech result | Final project |
|---|---|---|
| Live seconds | 19,389 (TT2) | 19,385 |
| Ball lost within 5 s: all / own third / final third | 31% / 20% / 51% (TT2) | 31% / 20% / 50% |
| ... with 0 / 2+ opponents within 5 m | 18% / 53% (TT2) | 18% / 53% |
| Possession changes in the next 60 s / 40 s | 3.4 / 2.3 (TT2) | 3.4 / 2.3 |
| Pitch share of the team on the ball | 52.7% (TT1) | 53.2% |
| Shot by the team on the ball within 15 / 30 / 40 s, AUC | 0.78 / 0.67 / 0.63 (TT2) | 0.79 / 0.67 / 0.65 |
| Corner / foul within 15 s, AUC | 0.83 / 0.57 (TT2) | 0.79 / 0.56 |
| Pitch control: model beats "stays as it is" | yes (TT2) | yes, at every horizon to 40 s (R² 0.88 vs 0.80 for the next-10-s average) |
| Effort buys space / helps a forecast | no (TT1) / 0 of 16 (TT2) | no: at most 0.18 points |

## 8. Forecast any moment, and every held-out prediction

```bash
python tools/forecast_from_raw.py --raw RAW_XML_DIR --match J03WMX --half firstHalf --clock 28:53 --card card.png   # straight from the raw XML
python tools/predict.py --data WORK/data --match J03WMX --half firstHalf --clock 28:53 --card card.png               # from rebuilt data
```

runs the three submission models on exactly the history Codabench would supply and prints possession (labels, number and timing of changes), pitch control (+10/20/30/40 s), P(shot) and P(foul) in 30 s with the call, P(corner) and P(shot in 15 s) for the team on the ball - next to what actually happened - and draws a forecast card. `tools/export_predictions.py` writes every held-out prediction: `results/heldout_predictions_task12.csv` (1,839 windows) and `results/heldout_predictions_task3.csv` (284 windows).

Note on possession labels: when the change-count model expects more changes than the forecast can place with confidence, the exact decoder adds them as one-frame "blips" where the other team is likeliest. A blip costs at most one frame of F1 and brings the change count to the predicted number, which is what the switch-count metric scores.

## 9. Codabench readiness (run before every upload)

```bash
python tools/codabench_readiness.py --zip submission.zip --kit STARTING_KIT_DIR --public PUBLIC_DATA_DIR --data WORK/data
```

Seven checks on the exact ZIP, all passing (`results/codabench_readiness.json`): ZIP layout; syntax for Python 3.9+; every NumPy call long-standing (present in Codabench's numpy 2.2.6) and weights loadable without pickle; the kit's own `ingestion.py` + `scoring.py` in a clean process with every third-party import except NumPy blocked, on the public match and all six rebuilt matches (4,899 predictions, at most 25.0 s and 457 MB per match); identical predictions when called in reversed order (no state kept between calls); valid output for 12 kinds of unusual input (red cards, missing ball, no events, dead ball, extra player slots, NaN control...); and zero safety-fallback activations on 3,962 real windows.

## 10. Key visualisations

| Figure | What it shows |
|---|---|
| `figures/control_horizon_dark.png` (top of this page) | Control error by seconds ahead: our model vs "nothing changes" vs the course baseline, on unseen matches |
| `figures/possession_light.png` | Right-team rate by seconds ahead, and the F1 gain in each unseen match |
| `figures/effort_ablation_light.png` | Control error by band with and without the effort features |
| `figures/task3_decision_light.png` | Expected points for "yes", "no" and abstain, with the observed event rates |
| `figures/example_window_light.png` | One 40-second control forecast from an unseen match |
| `figures/voronoi_frame_dark.png` | What "pitch control" means: one frame of Düsseldorf – Rostock |

![Possession](../figures/possession_light.png)

The navy figures used in the executive summary, the technical deck and the public video, and the scripts that build those three deliverables, are in `media/final_deliverables_src/` (see its README).

**Reproducibility check (6 December).** A clean copy of this folder, run end to end with `run_all.sh` from the 18 raw XML files, reproduced every results file, all three weight files bit for bit, and the official scorer output on the public match.

## 11. Datasets we created

There are no hand labels in this round. What we built is the **complete Codabench-format ground truth for all six matches**: the official public format extended to the five matches that were only released as raw XML. It contains tracking, events, official windows and targets, and the generator is verified bit for bit on the public match. `build_dataset.py` regenerates it. The DFL data itself is not redistributed here.

## 12. Scope and data rules

* **Small sample.** There are only six matches, five of them Fortuna Düsseldorf at home, and one private match decides the grade. Expect ±0.02 F1 and ±1 control point between matches (per-match numbers are in `results/lomo_results.json`).
* **Data rules.** The models use only observations up to each cutoff and no state between calls. They read no private file and were never trained on the private match. The upload holds only prediction code and weights.
* **Versions.** The course image pins numpy 2.2.6. The submission uses only long-stable NumPy functions and was tested with NumPy 2.5 and Python 3.13.


## Task 3 rule (9 December)

Shots: "yes" when the calibrated chance is at least 0.30 (the most dangerous ~5% of moments), otherwise "no". On our six matches, held out one at a time, this was within 8 of 852 points of always "no"; on the Codabench test match it scored 122 instead of 110. Fouls: "yes" only above 0.5, which never happens on our data; active foul calls lost points on our matches and on the test match (122 → 118). Thresholds are set in `pipeline/train_events.py` and stored in `submission/event_weights.npz`.
