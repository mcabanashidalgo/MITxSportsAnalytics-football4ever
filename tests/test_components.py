"""Building blocks: decoder, tree export, exact Voronoi, metric formulas."""
import numpy as np
import pytest

import f4e_lib as L


@pytest.mark.parametrize('seed', range(5))
def test_decoder_hits_the_target_number_of_changes_exactly(seed):
    rng = np.random.default_rng(seed)
    shapes = [rng.uniform(0, 1, 1000), np.clip(np.cumsum(rng.normal(0, .08, 1000)) + .5, 0, 1),
              np.r_[np.full(999, .9), .1], np.r_[.1, np.full(998, .9), .1], np.full(1000, .5)]
    for p in shapes:
        for n in range(0, 30):
            lab = L.decode_possession(p, n)
            assert lab.shape == (1000,) and np.isin(lab, [1, 2]).all()
            assert int(np.sum(np.diff(lab) != 0)) == n


def test_decoder_keeps_the_most_likely_team_when_no_change_is_wanted():
    p = np.r_[np.full(500, .8), np.full(500, .3)]
    assert (L.decode_possession(p, 1) == np.r_[np.ones(500), np.full(500, 2)]).all()


def test_exported_trees_reproduce_scikit_learn():
    from sklearn.ensemble import HistGradientBoostingRegressor, HistGradientBoostingClassifier
    from export_hgb import export
    rng = np.random.default_rng(0)
    X = rng.normal(size=(3000, 6)); X[rng.uniform(size=X.shape) < .05] = np.nan
    y = np.nan_to_num(X[:, 0]) * 2 + np.nan_to_num(X[:, 1]) ** 2 + rng.normal(0, .1, 3000)
    reg = HistGradientBoostingRegressor(max_iter=50, random_state=0).fit(X, y)
    f = L.Forest(export(reg, 'r_'), 'r_')
    assert np.allclose(f.raw(X), reg.predict(X), atol=1e-9)
    clf = HistGradientBoostingClassifier(max_iter=50, random_state=0).fit(X, y > np.median(y))
    g = L.Forest(export(clf, 'c_'), 'c_')
    assert np.allclose(L.sigmoid(g.raw(X)), clf.predict_proba(X)[:, 1], atol=1e-9)


def test_exact_voronoi_on_known_layouts():
    from voronoi_exact import home_fraction
    assert home_fraction(np.array([[-10.0, 0]]), np.array([[10.0, 0]])) == pytest.approx(0.5, abs=1e-12)
    # home player at the halfway line of his half: owns the left 52.5 + 10 m strip boundary at x = 10 -> (52.5+10)/105
    assert home_fraction(np.array([[0.0, 0]]), np.array([[20.0, 0]])) == pytest.approx((52.5 + 10) / 105, abs=1e-12)
    assert np.isnan(home_fraction(np.array([[1.0, 1.0]]), np.array([[1.0, 1.0]])))      # same spot: undefined


def test_exact_voronoi_agrees_with_a_fine_grid():
    from voronoi_exact import home_fraction
    rng = np.random.default_rng(1)
    h, a = rng.uniform([-50, -32], [50, 32], (11, 2)), rng.uniform([-50, -32], [50, 32], (11, 2))
    xs, ys = np.meshgrid(np.arange(-52.45, 52.5, 0.1), np.arange(-33.95, 34, 0.1))
    G = np.column_stack([xs.ravel(), ys.ravel()])
    dh = ((G[:, None] - h[None]) ** 2).sum(-1).min(1); da = ((G[:, None] - a[None]) ** 2).sum(-1).min(1)
    assert home_fraction(h, a) == pytest.approx((dh < da).mean(), abs=2e-3)


def test_metrics_match_the_official_scoring_program(kit):
    import importlib.util
    import models as M
    spec = importlib.util.spec_from_file_location('scoring', kit / 'scoring_program' / 'scoring.py')
    S = importlib.util.module_from_spec(spec); spec.loader.exec_module(S)
    rng = np.random.default_rng(0)
    y = rng.integers(1, 3, (40, 1000)); p = rng.integers(1, 3, (40, 1000))
    assert M.macro_f1(y, p) == pytest.approx(S.macro_f1(y, p), abs=1e-12)


def test_control_shrink_scales_the_change_only():
    """The shrink multiplies the predicted change, never the current share, and k = 1 changes nothing."""
    class Flat:
        def raw(self, X):
            return np.full(len(X), 0.2)
    names = ['c_now', 'a']; x = np.array([0.3, 1.0]); hz = np.array([1.0, 10.0, 40.0])
    plain = L.control_from_features(x, names, Flat(), hz, ['a'])
    ones = L.control_from_features(x, names, Flat(), hz, ['a'], [1, 1, 1, 1], [125, 375, 625, 875])
    half = L.control_from_features(x, names, Flat(), hz, ['a'], [.5, .5, .5, .5], [125, 375, 625, 875])
    assert np.allclose(plain, ones)
    assert np.allclose(half - 0.3, (plain - 0.3) / 2)
    assert half.shape == (1000,) and np.all((half >= 0) & (half <= 1))


def test_control_pull_moves_towards_even_split():
    """A pull of a moves the forecast a fraction a of the way to 0.5; a = 0 changes nothing."""
    class Flat:
        def raw(self, X):
            return np.full(len(X), 0.2)
    names = ['c_now', 'a']; x = np.array([0.3, 1.0]); hz = np.array([1.0, 10.0, 40.0]); kn = [125, 375, 625, 875]
    base = L.control_from_features(x, names, Flat(), hz, ['a'], [1, 1, 1, 1], kn)
    zero = L.control_from_features(x, names, Flat(), hz, ['a'], [1, 1, 1, 1], kn, [0, 0, 0, 0])
    half = L.control_from_features(x, names, Flat(), hz, ['a'], [1, 1, 1, 1], kn, [.5, .5, .5, .5])
    assert np.allclose(base, zero)
    assert np.allclose(half, 0.5 * base + 0.25)


def test_team_swap_mirrors_every_feature():
    """Home <-> away relabelling (training augmentation for Task 2): shares become 1 - share, home/away features
    trade places, features in the home attacking frame flip sign, and the possession-relative ones are unchanged."""
    from conftest import synthetic_tracking
    from swap_teams import swap_half
    tr = synthetic_tracking()
    sw = swap_half(tr)
    assert np.array_equal(sw['possession'], 3 - tr['possession'])
    assert np.allclose(sw['control'][:, 0], 1 - tr['control'][:, 0])
    names, x = L.features(L.read_tracking(tr)); f = dict(zip(names, x))
    _, xs = L.features(L.read_tracking(sw)); g = dict(zip(names, xs))
    for n in ('c_now', 'c_m5', 'c_m30', 'c_ext2', 'poss_home', 'possh30'):
        assert np.isclose(g[n], 1 - f[n]), n
    for n in ('c_d1', 'c_ext2_d', 'bx', 'bvx', 'eff40_diff'):
        assert np.isclose(g[n], -f[n]), n
    for n in ('cx', 'vx', 'line'):
        assert np.isclose(g['h_' + n], -f['a_' + n]) and np.isclose(g['a_' + n], -f['h_' + n]), n
    for n in ('near_ball', 'in10', 'speed', 'spread'):
        assert np.isclose(g['h_' + n], f['a_' + n]) and np.isclose(g['a_' + n], f['h_' + n]), n
    for n in names:
        if n.startswith('r_') or n in ('by', 'bspeed', 'spell', 'sw30', 'active', 'ts_foul', 'bx_att', 'bdist_goal_att'):
            assert np.isclose(g[n], f[n], equal_nan=True), n
