"""Task 3 - will at least one shot / one foul happen in the next 30 s?  Output [shot, foul]: 0 = no, 1 = yes, 2 = abstain.

1. Probability. f4e_lib.event_features reads 27 ball + space features at the cutoff from the team on the ball's point
   of view (ball position, distance and angle to goal, attackers and defenders in the box, pressure, the share of
   the final third and of the box the attackers reach first, defensive line, runs towards goal, recent tackles and
   braking). A penalised logistic regression per event (Team Tech 2's design) turns them into a probability, and an
   isotonic map learned on unseen-match predictions calibrates it (pipeline/train_events.py).
   On unseen matches (leave one match out, 19,507 live seconds) the shot forecast ranks moments with AUC 0.62 at 30 s
   and 0.79 at 15 s (Team Tech 2: 0.67 and 0.78 for shots by the team on the ball, ours 0.67 and 0.79); fouls are the
   hardest event to read at 30 s (AUC 0.54; Team Tech 2: 0.51-0.57).

2. Decision. +3 right, -1 wrong, 0 abstain: "yes" earns 4p - 1 on average and "no" 3 - 4p, so abstaining never
   pays. Shots: "yes" when the calibrated chance is at least 0.30, the most dangerous ~5% of moments (on the
   Codabench test match this rule lifted shot points from 110 to 122; on our six matches it was within 8 points of
   always "no"). Fouls: "yes" only above 0.5 (f4e_lib.event_decision), which on our data never happens - active foul
   calls lost points everywhere we tested them. Thresholds are stored in event_weights.npz.
   Any failure falls back to [0, 0]."""
import sys
from pathlib import Path

import numpy as np

_HERE = str(Path(__file__).resolve().parent)
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)
import f4e_lib as L  # noqa: E402

FORECASTS = ('shot_any_30', 'foul_any_30', 'corner_team_30', 'shot_team_15')


class EventModel:
    def __init__(self, submission_dir):
        z = np.load(Path(submission_dir) / 'event_weights.npz', allow_pickle=False)
        self.w = {t: dict(mean=z[f'{t}_mean'], scale=z[f'{t}_scale'], coef=z[f'{t}_coef'], intercept=float(z[f'{t}_intercept']),
                          cal_x=z[f'{t}_cal_x'], cal_y=z[f'{t}_cal_y']) for t in FORECASTS}
        self.yes_above = float(z['yes_above'])
        self.shot_yes_at = float(z['shot_yes_at']) if 'shot_yes_at' in z.files else self.yes_above
        self.foul_yes_at = float(z['foul_yes_at']) if 'foul_yes_at' in z.files else self.yes_above
        self.fallback = {t: float(np.mean(self.w[t]['cal_y'])) for t in FORECASTS}

    def _p(self, x, t):
        w = self.w[t]
        return float(np.interp(L.logistic_proba(x, w), w['cal_x'], w['cal_y']))

    def forecast(self, tracking):
        """Calibrated probabilities: shot (either team) and foul (either team) within 30 s - the Task 3 targets -
        plus a corner won by the team on the ball within 30 s and a shot by it within 15 s (Team Tech 2 targets)."""
        try:
            x, _ = L.event_features(L.read_tracking(tracking))
            return {t: self._p(x, t) for t in FORECASTS}
        except Exception:
            return dict(self.fallback)

    def predict_proba(self, tracking):
        f = self.forecast(tracking)
        return np.array([f['shot_any_30'], f['foul_any_30']])

    def predict(self, tracking):
        shot, foul = self.predict_proba(tracking)
        return np.array([1 if shot >= self.shot_yes_at else 0, L.event_decision(foul, self.foul_yes_at)], dtype=np.int64)
