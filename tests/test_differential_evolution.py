"""Tests for differential evolution (differential_evolution.py)."""

import numpy as np
import pytest

from interferometry.config import MU, get_problem
from interferometry.objective import Objective
from interferometry.optimizers import differential_evolution, random_search, search_bounds


def sphere(x):
    """Simple test function: sum of squares, best value 0 at x = 0."""
    return float(np.sum(x ** 2))


LOWER = -5 * np.ones(6)
UPPER = 5 * np.ones(6)


def test_finds_the_minimum_of_a_simple_function():
    result = differential_evolution(sphere, LOWER, UPPER, 6000, population_size=30, seed=0)
    assert result.value < 1e-6
    np.testing.assert_allclose(result.x, 0.0, atol=1e-3)


def test_stays_within_bounds():
    # The minimum of this function lies outside the box, so the search pushes against the bounds
    result = differential_evolution(lambda x: -float(np.sum(x)), LOWER, UPPER, 3000, seed=1)
    assert np.all(result.x >= LOWER) and np.all(result.x <= UPPER)
    # Bounce-back approaches a bound gradually, so the result is close to it, not exactly on it
    np.testing.assert_allclose(result.x, UPPER, atol=0.05)


def test_history_never_gets_worse():
    result = differential_evolution(sphere, LOWER, UPPER, 2000, population_size=20, seed=2)
    assert all(b <= a for a, b in zip(result.history, result.history[1:]))
    assert result.history[-1] == result.value


def test_same_seed_gives_same_result():
    a = differential_evolution(sphere, LOWER, UPPER, 1000, population_size=20, seed=3)
    b = differential_evolution(sphere, LOWER, UPPER, 1000, population_size=20, seed=3)
    np.testing.assert_array_equal(a.x, b.x)


def test_budget_is_respected():
    calls = []
    counted = lambda x: calls.append(1) or sphere(x)   # noqa: E731
    result = differential_evolution(counted, LOWER, UPPER, 1000, population_size=20, seed=4)
    assert len(calls) == result.n_evaluations <= 1000


def test_stops_when_target_is_reached():
    result = differential_evolution(sphere, LOWER, UPPER, 100000, population_size=20, seed=5, target=1.0)
    assert result.value <= 1.0
    assert result.n_evaluations < 100000


def test_initial_members_are_used():
    # If the best possible point is given as a starting member, it is kept
    start = np.zeros((1, 6))
    result = differential_evolution(sphere, LOWER, UPPER, 200, population_size=10, seed=6, initial=start)
    assert result.value == 0.0


def test_invalid_settings_are_rejected():
    with pytest.raises(ValueError):
        differential_evolution(sphere, LOWER, UPPER, 100, population_size=3)
    with pytest.raises(ValueError):
        differential_evolution(sphere, LOWER, UPPER, 10, population_size=20)


def test_beats_random_search_on_the_easy_problem():
    # Same budget, same velocity range: DE must find a clearly better formation
    objective = Objective(get_problem("easy"), MU)
    lower, upper = search_bounds(objective.config, 0.1)
    de = differential_evolution(objective, lower, upper, 10000, seed=0)
    rs = random_search(objective, 10000, seed=0, velocity_scale=0.1)
    assert de.value < rs.value - 0.05
