"""Tests for the CR3BP equations (dynamics.py)."""

import numpy as np
import pytest
from scipy.integrate import solve_ivp

from interferometry.config import MU, DRO_STATE, DRO_PERIOD, HALO_STATE
from interferometry.dynamics import (
    equations_of_motion,
    jacobian,
    state_and_stm_equations,
    jacobi_constant,
)


def test_l4_is_an_equilibrium():
    # L4 forms an equilateral triangle with the Earth and the Moon.
    # An object resting there feels no acceleration in the rotating frame.
    l4 = np.array([0.5 - MU, np.sqrt(3) / 2, 0.0, 0.0, 0.0, 0.0])
    derivative = equations_of_motion(0.0, l4, MU)
    np.testing.assert_allclose(derivative, 0.0, atol=1e-12)


@pytest.mark.parametrize("state", [DRO_STATE, HALO_STATE, (0.3, -0.2, 0.1, 0.05, 0.4, -0.1)])
def test_jacobian_matches_finite_differences(state):
    # Change each state value a tiny bit and see how the derivative changes.
    # This numerical estimate must agree with the formula in jacobian().
    state = np.array(state, dtype=float)
    step = 1e-6
    numerical = np.zeros((6, 6))
    for j in range(6):
        plus, minus = state.copy(), state.copy()
        plus[j] += step
        minus[j] -= step
        numerical[:, j] = (equations_of_motion(0.0, plus, MU)
                           - equations_of_motion(0.0, minus, MU)) / (2 * step)
    np.testing.assert_allclose(jacobian(state, MU), numerical, atol=1e-6)


def test_stm_derivative_at_start_equals_jacobian():
    # At t = 0 the STM is the identity, so dPhi/dt = A @ I = A.
    y0 = np.concatenate([DRO_STATE, np.eye(6).ravel()])
    dy = state_and_stm_equations(0.0, y0, MU)
    assert dy.shape == (42,)
    np.testing.assert_allclose(dy[:6], equations_of_motion(0.0, np.array(DRO_STATE), MU))
    np.testing.assert_allclose(dy[6:].reshape(6, 6), jacobian(np.array(DRO_STATE), MU))


def test_jacobi_constant_is_conserved_along_dro():
    # Integrate the DRO for one full period; the Jacobi constant must not change.
    solution = solve_ivp(equations_of_motion, (0.0, DRO_PERIOD), DRO_STATE,
                         args=(MU,), rtol=1e-12, atol=1e-12, dense_output=True)
    assert solution.success
    c_start = jacobi_constant(np.array(DRO_STATE), MU)
    for t in np.linspace(0.0, DRO_PERIOD, 20):
        assert jacobi_constant(solution.sol(t), MU) == pytest.approx(c_start, abs=1e-10)
