"""Tests for the mothership orbit propagation (orbit.py)."""

import numpy as np
import pytest

from interferometry.config import MU, get_problem
from interferometry.orbit import (
    propagate_with_stm,
    propagate_trajectory,
    mothership_at_observations,
)


@pytest.mark.parametrize("name", ["easy", "hard"])  # DRO and halo
def test_orbit_returns_to_start_after_one_period(name):
    # A periodic orbit must come back to the same state after one period.
    # This also confirms that ESA's starting state and period belong together.
    config = get_problem(name)
    states, _ = propagate_with_stm(config.mothership_state, [0.0, config.period], MU)
    np.testing.assert_allclose(states[1], config.mothership_state, atol=1e-8)


def test_stm_is_identity_at_start():
    config = get_problem("easy")
    _, stms = propagate_with_stm(config.mothership_state, [0.0, 1.0], MU)
    np.testing.assert_allclose(stms[0], np.eye(6), atol=1e-14)


@pytest.mark.parametrize("name", ["easy", "hard"])
def test_stm_matches_finite_differences(name):
    # Column j of the STM says how the final state reacts to a small change in
    # starting value j. We measure that directly by integrating nearby orbits.
    config = get_problem(name)
    x0 = np.array(config.mothership_state)
    t = config.period
    _, stms = propagate_with_stm(x0, [t], MU)
    step = 1e-7
    numerical = np.zeros((6, 6))
    for j in range(6):
        plus, minus = x0.copy(), x0.copy()
        plus[j] += step
        minus[j] -= step
        end_plus, _ = propagate_with_stm(plus, [t], MU)
        end_minus, _ = propagate_with_stm(minus, [t], MU)
        numerical[:, j] = (end_plus[0] - end_minus[0]) / (2 * step)
    np.testing.assert_allclose(stms[0], numerical, rtol=1e-4, atol=1e-5)


@pytest.mark.parametrize("name", ["easy", "hard"])
def test_stm_determinant_is_one(name):
    # The CR3BP conserves "phase-space volume", so det(STM) stays equal to 1.
    config = get_problem(name)
    _, stms = mothership_at_observations(config, MU)
    for stm in stms:
        assert np.linalg.det(stm) == pytest.approx(1.0, abs=1e-6)


@pytest.mark.parametrize("name", ["easy", "hard"])
def test_one_period_stm_has_eigenvalue_one(name):
    # For a periodic orbit, the STM after one period (the "monodromy matrix")
    # always has eigenvalue 1: a shift along the orbit comes back unchanged.
    # It is a double eigenvalue, and double eigenvalues are numerically
    # sensitive (they can split by about the square root of the integration
    # error), so the tolerance is 1e-3.
    config = get_problem(name)
    _, stms = propagate_with_stm(config.mothership_state, [config.period], MU)
    eigenvalues = np.linalg.eigvals(stms[0])
    assert np.min(np.abs(eigenvalues - 1.0)) < 1e-3


def test_observation_times_give_three_results():
    config = get_problem("medium")
    states, stms = mothership_at_observations(config, MU)
    assert states.shape == (3, 6)
    assert stms.shape == (3, 6, 6)


def test_trajectory_for_plotting():
    config = get_problem("easy")
    times, states = propagate_trajectory(config.mothership_state, config.period, MU, n_points=50)
    assert times.shape == (50,)
    assert states.shape == (50, 6)


def test_invalid_times_are_rejected():
    config = get_problem("easy")
    with pytest.raises(ValueError):
        propagate_with_stm(config.mothership_state, [1.0, 0.5], MU)
    with pytest.raises(ValueError):
        propagate_with_stm(config.mothership_state, [-1.0, 1.0], MU)
