"""
Propagation of the mothership orbit together with its State Transition Matrix.

The mothership follows a periodic orbit (a DRO or a halo orbit). We integrate
its 6 state values together with the 36 values of the STM, and keep the
results at the requested times (for the objective: t = 0, T and 2T).
"""

import numpy as np
from scipy.integrate import solve_ivp

from .dynamics import equations_of_motion, state_and_stm_equations

# Integrator settings: DOP853 is an accurate Runge-Kutta method of order 8.
# Tight tolerances are needed because the orbit must close after one period.
METHOD = "DOP853"
RTOL = 1e-12
ATOL = 1e-12


def propagate_with_stm(initial_state, times, mu):
    """
    Integrate a state and its STM and return them at the given times.

    initial_state : the 6 values [x, y, z, vx, vy, vz] at t = 0
    times         : increasing times, starting at or after 0
    mu            : Earth-Moon mass parameter

    Returns
        states : array (len(times), 6)     state at each time
        stms   : array (len(times), 6, 6)  STM at each time
    """
    times = np.asarray(times, dtype=float)
    if times.ndim != 1 or times.size == 0:
        raise ValueError("times must be a non-empty 1D sequence")
    if times[0] < 0 or np.any(np.diff(times) <= 0):
        raise ValueError("times must start at or after 0 and be strictly increasing")

    y0 = np.concatenate([np.asarray(initial_state, dtype=float), np.eye(6).ravel()])

    if times[-1] == 0.0:
        # Nothing to integrate: at t = 0 the STM is the identity.
        return y0[:6][None, :], np.eye(6)[None, :, :]

    solution = solve_ivp(
        state_and_stm_equations,
        (0.0, times[-1]),
        y0,
        method=METHOD,
        t_eval=times,
        args=(mu,),
        rtol=RTOL,
        atol=ATOL,
    )
    if not solution.success:
        raise RuntimeError(f"Orbit integration failed: {solution.message}")

    y = solution.y.T                      # one row per requested time
    states = y[:, :6]
    stms = y[:, 6:].reshape(-1, 6, 6)
    return states, stms


def propagate_trajectory(initial_state, t_end, mu, n_points=500):
    """
    Integrate only the state (no STM) and return many points along the way.
    Used for plotting the orbit.
    """
    times = np.linspace(0.0, t_end, n_points)
    solution = solve_ivp(
        equations_of_motion,
        (0.0, t_end),
        np.asarray(initial_state, dtype=float),
        method=METHOD,
        t_eval=times,
        args=(mu,),
        rtol=RTOL,
        atol=ATOL,
    )
    if not solution.success:
        raise RuntimeError(f"Orbit integration failed: {solution.message}")
    return solution.t, solution.y.T


def mothership_at_observations(config, mu):
    """
    Mothership states and STMs at the observation times of a problem
    (t = 0, 1 period and 2 periods).
    """
    return propagate_with_stm(config.mothership_state, config.observation_times, mu)
