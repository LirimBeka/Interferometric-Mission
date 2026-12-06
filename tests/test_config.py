"""Tests for the problem settings (config.py)."""

import numpy as np
import pytest

from interferometry.config import PROBLEMS, get_problem, DRO_PERIOD, HALO_PERIOD


@pytest.mark.parametrize("name, n_sats, grid, n_vars", [
    ("easy", 5, 11, 30),
    ("medium", 40, 21, 240),
    ("hard", 40, 21, 240),
])
def test_problem_sizes(name, n_sats, grid, n_vars):
    config = get_problem(name)
    assert config.n_sats == n_sats
    assert config.grid_size == grid
    assert config.n_variables == n_vars


def test_official_ids_are_accepted():
    assert get_problem("tiny-observatory-in-dro").name == "easy"
    assert get_problem("large-observatory-in-dro").name == "medium"
    assert get_problem("large-observatory-in-halo").name == "hard"


def test_unknown_problem_raises():
    with pytest.raises(ValueError):
        get_problem("extreme")


def test_orbits():
    assert get_problem("easy").period == DRO_PERIOD
    assert get_problem("medium").mothership_state == get_problem("easy").mothership_state
    assert get_problem("hard").period == HALO_PERIOD
    for config in PROBLEMS.values():
        assert len(config.mothership_state) == 6


def test_observation_times():
    config = get_problem("easy")
    t0, t1, t2 = config.observation_times
    assert t0 == 0.0
    assert t1 == pytest.approx(DRO_PERIOD)
    assert t2 == pytest.approx(2 * DRO_PERIOD)


def test_bounds():
    config = get_problem("easy")
    lower, upper = config.bounds()
    assert lower.shape == upper.shape == (30,)
    # first 15 values are positions, last 15 are velocities
    assert np.all(lower[:15] == -1.0) and np.all(upper[:15] == 1.0)
    assert np.all(lower[15:] == -10.0) and np.all(upper[15:] == 10.0)


def test_config_cannot_be_changed():
    config = get_problem("easy")
    with pytest.raises(Exception):
        config.n_sats = 99
