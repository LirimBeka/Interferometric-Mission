"""Tests for the objective function (objective.py)."""

import numpy as np
import pytest

from interferometry.config import MU, INFLATION_FACTOR, get_problem
from interferometry.encoding import encode
from interferometry.grid import plane_fill_factors
from interferometry.objective import Objective


@pytest.fixture(scope="module")
def easy():
    return Objective(get_problem("easy"), MU)


def random_vector(config, seed, velocity_scale=1.0):
    rng = np.random.default_rng(seed)
    lower, upper = config.bounds()
    x = rng.uniform(lower, upper)
    x[3 * config.n_sats:] *= velocity_scale
    return x


def test_all_satellites_on_the_mothership(easy):
    # Everything stays in one square: 1 baseline per plane, 3 planes, at every time
    assert easy(np.zeros(30)) == pytest.approx(-3 / 441)


def test_all_satellites_far_away_scores_zero(easy):
    states = np.zeros((5, 6))
    states[:, 0] = 5.0      # x = 5: off the grid at every time
    assert easy(encode(states)) == 0.0


def test_value_is_minus_the_worst_time(easy):
    for seed in range(10):
        x = random_vector(easy.config, seed, velocity_scale=0.05)
        sums = easy.sums_per_time(x)
        assert len(sums) == 3
        assert easy(x) == pytest.approx(-min(sums))


def test_uses_the_worst_time_not_the_best(easy):
    # Satellites start spread over the grid but have large velocities:
    # good at t = 0, gone at t = T and 2T. The minimum must give 0.
    states = np.zeros((5, 6))
    states[:, 0] = [-0.8, -0.4, 0.0, 0.4, 0.8]
    states[:, 1] = [0.1, -0.5, 0.6, -0.2, 0.3]
    states[:, 3] = 10.0
    x = encode(states)
    sums = easy.sums_per_time(x)
    assert sums[0] > 0.05
    assert sums[1] == 0.0 and sums[2] == 0.0
    assert easy(x) == 0.0


def test_inflation_only_after_the_first_observation(easy):
    assert easy.inflation_at(0) == 1.0
    assert easy.inflation_at(1) == INFLATION_FACTOR
    assert easy.inflation_at(2) == INFLATION_FACTOR   # 1.23, not 1.23 ** 2


def test_details_match_the_grid_module(easy):
    x = random_vector(easy.config, 42, velocity_scale=0.05)
    positions = easy.propagator.relative_positions(x)
    details = easy.details(x)
    for k in range(3):
        expected = plane_fill_factors(positions[k], 11, easy.inflation_at(k))
        assert details[k] == pytest.approx(expected)


def test_value_stays_within_limits(easy):
    for seed in range(20):
        value = easy(random_vector(easy.config, seed))
        assert easy.best_possible <= value <= 0.0


def test_best_possible_values():
    assert Objective(get_problem("easy"), MU).best_possible == pytest.approx(-3 * 21 / 441)
    assert Objective(get_problem("hard"), MU).best_possible == pytest.approx(-3 * 1561 / 1681)


def test_counts_evaluations():
    objective = Objective(get_problem("easy"), MU)
    for _ in range(4):
        objective(np.zeros(30))
    assert objective.n_evaluations == 4


def test_wrong_length_is_rejected(easy):
    with pytest.raises(ValueError):
        easy(np.zeros(31))
