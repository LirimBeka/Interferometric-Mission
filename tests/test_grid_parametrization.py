"""Tests for searching in grid positions (grid_parametrization.py)."""

import numpy as np
import pytest

from interferometry.config import MU, INFLATION_FACTOR, get_problem
from interferometry.grid_parametrization import GridParametrization
from interferometry.objective import Objective
from interferometry.optimizers import differential_evolution


@pytest.fixture(scope="module")
def easy():
    return GridParametrization(Objective(get_problem("easy"), MU))


@pytest.fixture(scope="module")
def medium():
    return GridParametrization(Objective(get_problem("medium"), MU))


def test_conversion_both_ways(medium):
    z = np.random.default_rng(0).uniform(-1, 1, medium.n_variables)
    np.testing.assert_allclose(medium.from_vector(medium.to_vector(z)), z, atol=1e-9)


@pytest.mark.parametrize("problem", ["easy", "hard"])
@pytest.mark.parametrize("times", [(0, 2), (0, 1), (1, 2)])
def test_satellites_land_on_the_chosen_grid_positions(problem, times):
    # The defining property: after propagation, the grid positions at the two
    # chosen times (after inflation) are exactly the values in z.
    objective = Objective(get_problem(problem), MU)
    grid = GridParametrization(objective, times=times)
    z = np.random.default_rng(1).uniform(-1, 1, grid.n_variables)
    positions = objective.propagator.relative_positions(grid.to_vector(z))
    n = grid.n_sats
    for block, k in enumerate(times):
        inflation = 1.0 if k == 0 else INFLATION_FACTOR
        expected = z[block * 3 * n:(block + 1) * 3 * n].reshape(n, 3)
        np.testing.assert_allclose(positions[k] / inflation, expected, atol=1e-8)


def test_invalid_velocities_get_a_positive_value(easy):
    # Find a z whose velocities break ESA's bounds and check the penalty
    rng = np.random.default_rng(2)
    for _ in range(200):
        z = rng.uniform(-1, 1, easy.n_variables)
        x = easy.to_vector(z)
        if np.any(np.abs(x[15:]) > 10):
            assert easy(z) == pytest.approx(easy.velocity_excess(x))
            assert easy(z) > 0
            return
    pytest.skip("no invalid velocities found in this sample")


def test_valid_z_scores_like_the_objective(easy):
    z = np.zeros(easy.n_variables)   # all satellites on the mothership
    assert easy(z) == pytest.approx(easy.objective(easy.to_vector(z)))


def test_same_times_are_rejected():
    objective = Objective(get_problem("easy"), MU)
    with pytest.raises(ValueError):
        GridParametrization(objective, times=(1, 1))


def test_reaches_the_best_easy_score_quickly(easy):
    lower, upper = easy.bounds()
    result = differential_evolution(easy, lower, upper, 10000, seed=0,
                                    target=easy.objective.best_possible)
    x = easy.to_vector(result.x)
    assert easy.objective(x) == pytest.approx(easy.objective.best_possible)
    lower_esa, upper_esa = easy.objective.config.bounds()
    assert np.all(x >= lower_esa) and np.all(x <= upper_esa)   # a valid ESA vector
