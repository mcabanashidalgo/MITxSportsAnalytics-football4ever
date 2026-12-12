"""The three Codabench models: output contract, robustness, determinism (no course data needed)."""
import numpy as np
import pytest

from conftest import synthetic_tracking


def check(task, p):
    """The validation rules of the course's ingestion_program/ingestion.py."""
    p = np.asarray(p)
    shape = {'task1': (1000,), 'task2': (1000, 2), 'task3': (2,)}[task]
    assert p.shape == shape
    assert np.isfinite(p).all()
    if task == 'task1':
        assert p.dtype.kind in 'iu' and np.isin(p, [1, 2]).all()
    elif task == 'task2':
        assert (p >= 0).all() and (p <= 1).all() and np.allclose(p.sum(axis=1), 1, atol=1e-6)
    else:
        assert p.dtype.kind in 'iu' and np.isin(p, [0, 1, 2]).all()


def test_outputs_follow_the_contract(models):
    tr = synthetic_tracking()
    for task, m in models.items():
        check(task, m.predict(tr))


@pytest.mark.parametrize('case', ['one_frame', 'no_events', 'missing_players', 'nan_control', 'lists', 'no_optional_keys', 'empty'])
def test_unusual_inputs_still_give_valid_outputs(models, case):
    tr = synthetic_tracking()
    if case == 'one_frame':
        tr = {k: (v[:1] if isinstance(v, np.ndarray) and v.ndim and len(v) == 1500 else v) for k, v in tr.items()}
    elif case == 'no_events':
        for k in ('event_time', 'event_available_time', 'event_type', 'event_attributes', 'event_id'):
            tr[k] = tr[k][:0]
    elif case == 'missing_players':
        tr['home'] = tr['home'].copy(); tr['home'][:, :3] = np.nan
    elif case == 'nan_control':
        tr['control'] = tr['control'].copy(); tr['control'][-50:] = np.nan
    elif case == 'lists':
        tr = {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in tr.items()}
    elif case == 'no_optional_keys':
        for k in ('control', 'home_effort40', 'away_effort40', 'home_acceleration', 'away_acceleration', 'home_speed', 'away_speed'):
            tr.pop(k)
    elif case == 'empty':
        tr = {}
    for task, m in models.items():
        check(task, m.predict(tr))


def test_predictions_are_deterministic(models):
    tr = synthetic_tracking(seed=3)
    for task, m in models.items():
        assert np.array_equal(np.asarray(m.predict(tr)), np.asarray(m.predict(tr)))


def test_event_probabilities_are_valid_and_follow_the_points_rule(models):
    m = models['task3']
    for seed in range(5):
        tr = synthetic_tracking(seed=seed)
        p = m.predict_proba(tr)
        assert p.shape == (2,) and ((p > 0) & (p < 1)).all()
        assert m.predict(tr).tolist() == [int(q > 0.5) for q in p]


def test_event_decision_is_points_optimal():
    """'yes' pays 4p - 1, 'no' 3 - 4p, abstain 0: the rule must pick the best of the three for every p."""
    import f4e_lib as L
    for p in np.linspace(0, 1, 101):
        best = max((4 * p - 1, 1), (3 - 4 * p, 0), (0.0, 2))
        if abs((4 * p - 1) - (3 - 4 * p)) > 1e-9:
            assert L.event_decision(p) == best[1]


def test_event_forecast_returns_four_calibrated_probabilities(models):
    f = models['task3'].forecast(synthetic_tracking(seed=2))
    assert set(f) == {'shot_any_30', 'foul_any_30', 'corner_team_30', 'shot_team_15'}
    assert all(0.0 <= v <= 1.0 for v in f.values())


def test_submission_needs_only_numpy():
    """Every import in the submission is the standard library, NumPy or the submission's own helper."""
    import ast
    from conftest import ROOT
    allowed = {'numpy', 'sys', 'pathlib', 'json', 'warnings', 'math', 'f4e_lib'}
    for f in (ROOT / 'submission').glob('*.py'):
        for node in ast.walk(ast.parse(f.read_text())):
            names = [a.name for a in node.names] if isinstance(node, ast.Import) else ([node.module] if isinstance(node, ast.ImportFrom) else [])
            for n in names:
                assert n.split('.')[0] in allowed, f'{f.name} imports {n}'
