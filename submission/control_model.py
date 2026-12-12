"""Task 2 - home and away Voronoi pitch control in each of the next 1,000 frames (40 s).

Two gradient-boosted regressors (absolute-error loss, so they target the median and therefore the MAE), averaged, predict
the change from the current home share 0.2, 0.4, ... 40 s ahead, from the control history (now, recent
averages and trends, the level of the match so far), the Voronoi split with every player carried forward
1, 2 and 4 s on his current velocity, possession, ball position, team shape and the supplied effort fields.
Each predicted change is multiplied by a per-band factor fitted leave-one-match-out (the boosters
over-react) and, in the last 20 s, pulled slightly towards an even split; frames are interpolated between horizons, clipped to [0, 1], and away = 1 - home."""
import sys
from pathlib import Path
import numpy as np

_HERE = str(Path(__file__).resolve().parent)
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)
import f4e_lib as L  # noqa: E402


class ControlModel:
    def __init__(self, submission_dir):
        z = np.load(Path(submission_dir) / 'control_weights.npz', allow_pickle=False)
        prefixes = [str(p) for p in z['prefixes']] if 'prefixes' in z.files else ['c_']
        self.forest = [L.Forest(z, p) for p in prefixes]
        self.horizons = z['horizons'].astype(float)
        self.feat_names = [str(s) for s in z['feat_names']]
        self.shrink = z['shrink'].astype(float) if 'shrink' in z.files else None
        self.shrink_knots = z['shrink_knots'].astype(float) if 'shrink_knots' in z.files else None
        self.pull = z['pull'].astype(float) if 'pull' in z.files else None

    @staticmethod
    def _out(home):
        home = np.clip(np.nan_to_num(np.asarray(home, float), nan=0.5), 0.0, 1.0)
        return np.column_stack([home, 1.0 - home])

    def _repeat_current(self, tracking):
        try:
            c = L.read_tracking(tracking)['ctrl']
            last = float(c[np.isfinite(c)][-1]) if c is not None and np.isfinite(c).any() else 0.5
        except Exception:
            last = 0.5
        return self._out(np.full(1000, last))

    def predict(self, tracking):
        try:
            names, x = L.features(L.read_tracking(tracking))
            if np.isfinite(x[names.index('c_now')]):
                out = self._out(L.control_from_features(x, names, self.forest, self.horizons, self.feat_names,
                                                                self.shrink, self.shrink_knots, self.pull))
                if out.shape == (1000, 2) and np.isfinite(out).all():
                    return out
        except Exception:
            pass
        return self._repeat_current(tracking)          # safe fallback: keep the current split
