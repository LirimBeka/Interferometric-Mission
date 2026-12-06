"""Tests for the formation propagation (formation.py)."""

import numpy as np
import pytest
from scipy.integrate import solve_ivp

from interferometry.config import MU, SCALING_FACTOR, get_problem
from interferometry.dynamics import equations_of_motion
from interferometry.encoding import decode, encode
from interferometry.formation import FormationPropagator


@pytest.fixture(scope="module")
def easy():
    # Created once and shared by the tests below (the orbit integration takes a moment)
    return FormationPropagator(get_problem("easy"), MU)


@pytest.fixture(scope="module")
def hard():
    return FormationPropagator(get_problem("hard"), MU)


def random_vector(config, seed):
    rng = np.random.default_rng(seed)
    lower, upper = config.bounds()
    return rng.uniform(lower, upper)


def test_output_shape():
    propagator = FormationPropagator(get_problem("medium"), MU)
    x = random_vector(propagator.config, 0)
    assert propagator.relative_states(x).shape == (3, 40, 6)
    assert propagator.relative_positions(x).shape == (3, 40, 3)


def test_zero_offset_stays_zero(easy):
    # A satellite exactly on the mothership follows the mothership.
    positions = easy.relative_positions(np.zeros(30))
    np.testing.assert_allclose(positions, 0.0, atol=1e-15)


def test_first_time_returns_the_input(easy):
    # At t = 0 nothing has moved yet.
    x = random_vector(easy.config, 1)
    np.testing.assert_allclose(easy.relative_states(x)[0], decode(x, 5), atol=1e-12)


def test_propagation_is_linear(easy):
    # Doubling an offset doubles the result; two offsets add up.
    x1 = random_vector(easy.config, 2)
    x2 = random_vector(easy.config, 3)
    combined = easy.relative_states(2 * x1 + x2)
    separate = 2 * easy.relative_states(x1) + easy.relative_states(x2)
    np.testing.assert_allclose(combined, separate, atol=1e-9)


def test_velocity_moves_a_satellite(easy):
    # A satellite starting on the mothership but with a velocity offset drifts away.
    states = np.zeros((5, 6))
    states[0, 4] = 1.0  # dvy of satellite 1
    positions = easy.relative_positions(encode(states))
    assert np.linalg.norm(positions[1, 0]) > 0.1
    np.testing.assert_allclose(positions[:, 1:], 0.0, atol=1e-15)  # others stay put


def linear_vs_full_difference(propagator, x):
    """
    Largest difference (in grid units) between the STM prediction and a full
    nonlinear simulation of every satellite, over the three observation times.
    """
    config = propagator.config
    predicted = propagator.relative_positions(x)

    states = decode(x, config.n_sats) * SCALING_FACTOR
    mothership = np.array(config.mothership_state)
    times = config.observation_times
    settings = dict(t_eval=times, args=(MU,), method="DOP853", rtol=1e-13, atol=1e-13)

    ref = solve_ivp(equations_of_motion, (0, times[-1]), mothership, **settings).y.T
    worst = 0.0
    for i in range(config.n_sats):
        sat = solve_ivp(equations_of_motion, (0, times[-1]), mothership + states[i], **settings).y.T
        simulated = (sat[:, :3] - ref[:, :3]) / SCALING_FACTOR
        worst = max(worst, np.max(np.abs(predicted[:, i, :] - simulated)))
    return worst


@pytest.mark.parametrize("fixture_name", ["easy", "hard"])
def test_matches_full_simulation_for_small_offsets(fixture_name, request):
    # Offsets that stay within about 2 grid units (the size that matters on
    # the grid): the STM prediction and the full simulation agree to better
    # than 0.01 grid units, i.e. far below the size of one grid square.
    propagator = request.getfixturevalue(fixture_name)
    x = 0.01 * random_vector(propagator.config, 4)   # positions up to 0.01, velocities up to 0.1
    assert linear_vs_full_difference(propagator, x) < 1e-2


@pytest.mark.parametrize("fixture_name", ["easy", "hard"])
def test_linearisation_error_is_second_order(fixture_name, request):
    # The STM leaves out effects of second order: halving all offsets should
    # make the difference to the full simulation about 4 times smaller.
    propagator = request.getfixturevalue(fixture_name)
    x = 0.1 * random_vector(propagator.config, 5)
    ratio = linear_vs_full_difference(propagator, x) / linear_vs_full_difference(propagator, x / 2)
    assert 3.5 < ratio < 4.5
