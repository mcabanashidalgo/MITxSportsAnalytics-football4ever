"""Exact Voronoi pitch control: home share of the 105 x 68 m pitch, from polygon areas.
Cells are built for all players present (goalkeepers included, NaN players ignored), then clipped to the pitch.
Matches the official Codabench `control` field to ~1e-12."""
import numpy as np
from scipy.spatial import Voronoi

X0, X1, Y0, Y1 = -52.5, 52.5, -34.0, 34.0
FAR = np.array([[-1e4, -1e4], [-1e4, 1e4], [1e4, -1e4], [1e4, 1e4]])


def _clip(poly):
    """Sutherland-Hodgman clipping of a convex polygon to the pitch rectangle."""
    for axis, bound, keep_less in ((0, X1, True), (0, X0, False), (1, Y1, True), (1, Y0, False)):
        if len(poly) == 0:
            return poly
        out = []
        n = len(poly)
        for i in range(n):
            p, q = poly[i], poly[(i + 1) % n]
            pin = p[axis] <= bound if keep_less else p[axis] >= bound
            qin = q[axis] <= bound if keep_less else q[axis] >= bound
            if pin:
                out.append(p)
            if pin != qin:
                t = (bound - p[axis]) / (q[axis] - p[axis])
                out.append(p + t * (q - p))
        poly = np.array(out)
    return poly


def _area(poly):
    if len(poly) < 3:
        return 0.0
    x, y = poly[:, 0], poly[:, 1]
    return 0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


def home_fraction(home, away):
    h = home[np.isfinite(home).all(1)]
    a = away[np.isfinite(away).all(1)]
    if len(h) == 0 or len(a) == 0:
        return np.nan
    if len(np.unique(np.vstack([h, a]), axis=0)) < len(h) + len(a):
        return np.nan                       # two players on the same spot: no valid tessellation (as in the official data)
    P = np.vstack([h, a, FAR])
    v = Voronoi(P)
    tot = 0.0
    for i in range(len(h)):
        poly = v.vertices[v.regions[v.point_region[i]]]
        c = poly.mean(0)
        poly = poly[np.argsort(np.arctan2(poly[:, 1] - c[1], poly[:, 0] - c[0]))]
        tot += _area(_clip(poly))
    return tot / ((X1 - X0) * (Y1 - Y0))


def control_series(home, away):
    """(F, Ph, 2), (F, Pa, 2) -> (F, 2) home/away fractions."""
    c = np.array([home_fraction(home[k], away[k]) for k in range(len(home))])
    return np.column_stack([c, 1 - c])


if __name__ == '__main__':
    # quick check against an official Codabench half: python voronoi_exact.py PATH/TO/firstHalf.npz
    import sys
    import time
    o = dict(np.load(sys.argv[1]))
    idx = np.arange(0, len(o['time']), 350)
    t = time.time(); c = np.array([home_fraction(o['home'][k], o['away'][k]) for k in idx])
    print('%.2f ms per frame, max difference to the official control: %.1e' % ((time.time() - t) / len(idx) * 1000, np.nanmax(np.abs(c - o['control'][idx, 0]))))
