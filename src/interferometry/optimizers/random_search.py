"""
Random search: try many random decision vectors and keep the best one.

It is the simplest possible method and serves as the baseline: any real
optimiser must do clearly better with the same number of evaluations.
"""

import time

import numpy as np

from .result import OptimizationResult


def random_search(objective, n_evaluations, seed=0, velocity_scale=1.0, record_every=100):
    """
    objective      : an Objective (callable, with a .config attribute)
    n_evaluations  : how many random vectors to try
    seed           : seed of the random number generator (same seed = same result)
    velocity_scale : velocities are drawn from [-10, 10] * velocity_scale.
                     Values below 1 keep the satellites near the grid.
    record_every   : store the best value after every this many evaluations
    """
    if n_evaluations < 1:
        raise ValueError("n_evaluations must be at least 1")
    if not 0 < velocity_scale <= 1:
        raise ValueError("velocity_scale must be in (0, 1]")

    config = objective.config
    lower, upper = config.bounds()
    n_pos = 3 * config.n_sats
    lower[n_pos:] *= velocity_scale
    upper[n_pos:] *= velocity_scale

    rng = np.random.default_rng(seed)
    start = time.perf_counter()

    best_x, best_value = None, np.inf
    history = []
    for i in range(1, n_evaluations + 1):
        x = rng.uniform(lower, upper)
        value = objective(x)
        if value < best_value:
            best_x, best_value = x, value
        if i % record_every == 0 or i == n_evaluations:
            history.append(best_value)

    return OptimizationResult(
        method="random",
        x=best_x,
        value=best_value,
        n_evaluations=n_evaluations,
        seconds=time.perf_counter() - start,
        history=history,
        settings={"seed": seed, "velocity_scale": velocity_scale},
    )
