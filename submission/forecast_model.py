"""Task 1 - who has the ball in each of the next 1,000 frames (40 s).

A gradient-boosted classifier, fed with the game state seen from the team on the ball, gives the chance
that this team still has the ball 1, 2, 3, ... 40 s ahead. Frame probabilities are interpolated between
these horizons and biased towards "same team" more and more with time (beyond ~10 s the data hold little
signal, and keeping the team is then the safer call), so a change is called only when it is clearly likely.
A second model predicts the median number of possession changes, moved a quarter of the way towards the typical
count of the training windows (2), because the change rate differs from match to match. The labels are given that
many changes: short called runs are merged first, then one-frame blips are added where the other team is most likely.
Leave-one-match-out on the official window rule it beats "repeat the current team" in all six matches."""
import sys
from pathlib import Path
import numpy as np

_HERE = str(Path(__file__).resolve().parent)
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)
import f4e_lib as L  # noqa: E402


class ForecastModel:
    def __init__(self, submission_dir):
        z = np.load(Path(submission_dir) / 'forecast_weights.npz', allow_pickle=False)
        self.same = L.Forest(z, 'p_'); self.count = L.Forest(z, 'n_')
        self.horizons = z['horizons'].astype(float)
        self.feat_names = [str(s) for s in z['feat_names']]
        self.ramp = float(z['ramp'])
        self.count_prior = float(z['count_prior']); self.count_shrink = float(z['count_shrink'])

    @staticmethod
    def _repeat_current(tracking):
        try:
            p = L._fill_poss(L.read_tracking(tracking)['poss'])
            last = int(p[-1]) if p[-1] in (1, 2) else 1
        except Exception:
            last = 1
        return np.full(1000, last, dtype=np.int64)

    def predict(self, tracking):
        try:
            names, x = L.features(L.read_tracking(tracking))
            lab = L.possession_from_features(x, names, self.same, self.count, self.horizons, self.ramp, self.feat_names,
                                             self.count_prior, self.count_shrink)
            lab = np.asarray(lab, dtype=np.int64)
            if lab.shape == (1000,) and np.isin(lab, (1, 2)).all():
                return lab
        except Exception:
            pass
        return self._repeat_current(tracking)          # safe fallback: keep the team on the ball
