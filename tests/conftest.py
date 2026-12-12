"""Shared fixtures. Tests that need the course data or the starting kit are skipped unless these are set:
    F4E_PUBLIC_DATA  unzipped public_data.zip (match J03WMX in Codabench format)
    F4E_KIT          the course's starting_kit_v2 folder (official ingestion and scoring programs)
    F4E_DATA         folder written by pipeline/build_dataset.py (one sub-folder per match)
"""
import os
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'submission'))
sys.path.insert(0, str(ROOT / 'pipeline'))


def _path(var):
    v = os.environ.get(var)
    return Path(v) if v and Path(v).exists() else None


@pytest.fixture(scope='session')
def public_data():
    p = _path('F4E_PUBLIC_DATA')
    if p is None:
        pytest.skip('F4E_PUBLIC_DATA not set')
    return p


@pytest.fixture(scope='session')
def kit():
    p = _path('F4E_KIT')
    if p is None:
        pytest.skip('F4E_KIT not set')
    return p


@pytest.fixture(scope='session')
def built_data():
    p = _path('F4E_DATA')
    if p is None:
        pytest.skip('F4E_DATA not set')
    return p


def synthetic_tracking(n_frames=1500, seed=0):
    """A small, fully synthetic match in the Codabench tracking format (no course data needed)."""
    rng = np.random.default_rng(seed)
    t = np.arange(n_frames) / 25.0

    def team(x0):
        base = np.column_stack([np.linspace(x0 - 40, x0, 11), np.linspace(-25, 25, 11)])
        walk = np.cumsum(rng.normal(0, 0.05, (n_frames, 11, 2)), axis=0)
        return np.clip(base[None] + walk, [-52, -33], [52, 33])

    home, away = team(-5), team(45) - [40, 0]
    poss = np.where((t // 6) % 2 == 0, 1, 2).astype(np.int8)
    ball = np.where(poss[:, None] == 1, home[:, 5], away[:, 5])
    from voronoi_exact import control_series
    ctrl = control_series(home[::25], away[::25]).repeat(25, axis=0)[:n_frames]
    tr = dict(home=home, away=away, ball=ball, possession=poss, active=np.ones(n_frames, bool), time=t, frame=np.arange(n_frames) + 10000,
              control=ctrl, home_ids=np.array([f'H{i}' for i in range(11)]), away_ids=np.array([f'A{i}' for i in range(11)]),
              pitch_bounds=np.array([-52.5, 52.5, -34.0, 34.0]), framerate=25, cutoff_time=float(t[-1]),
              event_time=np.array([1.0, 30.0]), event_available_time=np.array([1.0, 30.0]), event_type=np.array(['Play', 'Foul']),
              event_attributes=np.array(['{}', '{}']), event_id=np.array(['1', '2']))
    for side in ('home', 'away'):
        tr[f'{side}_speed'] = np.zeros((n_frames, 11)); tr[f'{side}_acceleration'] = np.zeros((n_frames, 11))
        tr[f'{side}_effort40'] = np.zeros((n_frames, 11)); tr[f'{side}_effort_coverage40'] = np.ones((n_frames, 11))
    return tr


@pytest.fixture(scope='session')
def models():
    import importlib.util
    out = {}
    for task, (mod, cls) in {'task1': ('forecast_model', 'ForecastModel'), 'task2': ('control_model', 'ControlModel'), 'task3': ('event_model', 'EventModel')}.items():
        spec = importlib.util.spec_from_file_location(mod, ROOT / 'submission' / (mod + '.py'))
        m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
        out[task] = getattr(m, cls)(str(ROOT / 'submission'))
    return out
