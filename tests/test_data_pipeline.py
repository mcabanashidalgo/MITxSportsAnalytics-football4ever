"""The data pipeline reproduces the official Codabench data and windows (needs the course data)."""
import json

import numpy as np


def test_window_rules_reproduce_the_official_manifest(public_data):
    from build_dataset import windows_task12, windows_task3
    man = json.loads((public_data / 'manifest.json').read_text())
    for half in ('firstHalf', 'secondHalf'):
        act = np.load(public_data / f'{half}.npz')['active']
        assert windows_task12(act) == [w['cutoff_index'] for w in man['windows']['task1'] if w['half'] == half]
        assert windows_task3(act) == [w['cutoff_index'] for w in man['windows']['task3'] if w['half'] == half]


def test_rebuilt_match_equals_the_official_public_match(public_data, built_data):
    a_dir, b_dir = public_data, built_data / 'J03WMX'
    for half in ('firstHalf', 'secondHalf'):
        a, b = np.load(a_dir / f'{half}.npz'), np.load(b_dir / f'{half}.npz')
        assert set(a.files) == set(b.files)
        for k in a.files:
            x, y = a[k], b[k]
            assert x.shape == y.shape, k
            if x.dtype.kind == 'f':
                assert np.array_equal(np.isnan(x), np.isnan(y)), k
                assert np.nanmax(np.abs(x - y)) <= 1e-6 * max(1.0, np.nanmax(np.abs(x))), k
            else:
                assert np.array_equal(x, y), k
    assert json.loads((a_dir / 'manifest.json').read_text()) == json.loads((b_dir / 'manifest.json').read_text())


def test_training_history_cut_equals_the_official_cut(public_data, kit):
    """extract_features.prefix (views) gives the same history as the course's history.prefix (copies)."""
    import sys
    sys.path.insert(0, str(kit / 'ingestion_program'))
    from history import prefix as official
    from extract_features import prefix as ours
    d = dict(np.load(public_data / 'firstHalf.npz'))
    for i in (0, 5000, 40000):
        A, B = official(d, i), ours(d, i)
        for k in B:
            if k in A and isinstance(A[k], np.ndarray):
                assert np.array_equal(np.asarray(A[k]), np.asarray(B[k]), equal_nan=A[k].dtype.kind == 'f'), k


def test_features_never_look_past_the_cutoff(public_data):
    """Changing everything after the cutoff (frames and events) leaves the features unchanged."""
    import f4e_lib as L
    from extract_features import prefix
    d = dict(np.load(public_data / 'firstHalf.npz'))
    i = 30000
    x0 = L.features(L.read_tracking(prefix(d, i)))[1]
    e = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in d.items()}
    for k in ('home', 'away', 'ball', 'control'):
        e[k][i + 1:] = np.random.default_rng(0).normal(size=e[k][i + 1:].shape)
    e['possession'][i + 1:] = 3 - e['possession'][i + 1:]
    x1 = L.features(L.read_tracking(prefix(e, i)))[1]
    assert np.array_equal(x0, x1, equal_nan=True)


def test_event_features_identical_on_full_half_and_codabench_prefix():
    """Training reads features from a whole half at frame c; serving reads them from the prefix ending at c."""
    import sys, os
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'pipeline'))
    from build_event_data import full_half
    from extract_features import prefix
    import f4e_lib as L
    data = os.environ.get('F4E_DATA')
    if not data:
        import pytest; pytest.skip('F4E_DATA not set')
    z = np.load(os.path.join(data, 'J03WOY', 'secondHalf.npz')); d = {k: z[k] for k in z.files}
    R = full_half(d)
    for c in (3000, 25000, 43333, 61000):
        a, _ = L.event_features(R, c); b, _ = L.event_features(L.read_tracking(prefix(d, c)))
        assert np.allclose(a, b, equal_nan=True)
