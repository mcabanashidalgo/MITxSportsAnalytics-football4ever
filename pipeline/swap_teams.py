"""Team-swap augmentation for the Task 2 (pitch control) training data.

Home and away are interchangeable for the control model: a window seen with the teams swapped is a second,
equally valid example. swap_half() relabels one half of a match in the Codabench data format:
  * home <-> away positions, player ids, speed, acceleration, effort and effort coverage;
  * possession 1 <-> 2 (0 = unassignable stays 0);
  * control columns swapped (home share -> 1 - home share).
Coordinates, ball, time and events are unchanged (the features do not use event teams, and the attacking
direction is read from the positions, so it follows the relabelled teams automatically).

Mirroring the pitch top-to-bottom is not added: the features already use |y| or are symmetric in y.
Only training rows are swapped; held-out matches are always evaluated as they are."""
import numpy as np

PAIRED = ('', '_ids', '_speed', '_acceleration', '_effort40', '_effort_coverage40')


def swap_half(d):
    """A copy of one half (dict of arrays, Codabench format) with the two teams' labels exchanged."""
    s = dict(d)
    for suf in PAIRED:
        h, a = 'home' + suf, 'away' + suf
        if h in d and a in d:
            s[h], s[a] = d[a], d[h]
    p = np.asarray(d['possession'])
    s['possession'] = np.where(p == 1, 2, np.where(p == 2, 1, p)).astype(p.dtype)
    c = np.asarray(d['control'])
    s['control'] = c[:, ::-1].copy() if c.ndim == 2 else 1.0 - c
    return s
