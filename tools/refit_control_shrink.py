"""Re-fit the control shrink and pull on saved leave-one-match-out forecasts, without re-training the folds.

    python tools/refit_control_shrink.py [--results results]

evaluate_lomo.py does exactly this at the end of a full run; this tool repeats only that last step (the raw
out-of-fold forecasts in lomo_predictions.npz do not change), then updates lomo_results.json,
lomo_predictions.npz and the control curve in lomo_curves.npz.
"""
import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), 'pipeline'))
import models as M  # noqa: E402
from evaluate_lomo import shrink_control  # noqa: E402


def main(a):
    rp, pp, cp = (os.path.join(a.results, f) for f in ('lomo_results.json', 'lomo_predictions.npz', 'lomo_curves.npz'))
    res = json.load(open(rp)); P = dict(np.load(pp))
    shrink_control(P, res, list(res['by_match']))
    res['pooled']['ours']['control_mae'] = M.control_mae(P['y_ctrl'], P['p_ctrl'])
    curves = dict(np.load(cp))
    curves['control_mae_ours'] = (100 * np.abs(P['y_ctrl'] - P['p_ctrl'])).reshape(len(P['y_ctrl']), 40, 25).mean(axis=(0, 2))
    json.dump(res, open(rp, 'w'), indent=2)
    np.savez_compressed(pp, **P); np.savez_compressed(cp, **curves)
    print('control MAE', [round(v, 3) for v in res['pooled']['ours']['control_mae']])


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('--results', default=os.path.join(os.path.dirname(HERE), 'results'))
    main(p.parse_args())
