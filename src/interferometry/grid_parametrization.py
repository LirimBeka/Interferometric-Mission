"""
Search in grid positions instead of positions and velocities.

Idea
----
ESA's decision vector holds, for every satellite, a position and a velocity
at t = 0. The score, however, only depends on where the satellites are on the
grid at t = 0, T and 2T. Most random velocities push satellites off the grid
by t = T, so a search over positions and velocities wastes most of its time
on formations that score 0.

Because the motion is linear (offset(t) = STM(t) @ offset(0)), each
satellite's grid positions at two observation times are a linear function of
its 6 starting values, given by an invertible 6x6 matrix L:

    [grid position at time a, grid position at time b] = L @ [position, velocity]

So we can choose the grid positions at two times directly (6 numbers per
satellite, each in [-1, 1]) and solve for the starting position and velocity
with L^-1. Those satellites are then on the grid at both times by
construction; only the third time still has to be found by the optimiser.

Using t = 0 and t = 2T as the two chosen times gave the best results in our
tests (see the README).

Why not make every satellite return to the same place after each period?
For a periodic orbit that is only possible along one single direction (the
direction of motion of the mothership), so all satellites would lie on one
line. The two-time approach keeps full freedom on the grid.
"""

import numpy as np

from .config import INFLATION_FACTOR, VELOCITY_BOUND
from .encoding import encode, decode


class GridParametrization:
    """
    Conversion between "grid positions at two observation times" (z) and
    ESA's decision vector (x), plus an objective function written in z.

    z has 6 * n_sats values, all in [-1, 1]:
        z = [grid positions at time a for all satellites (3 * n_sats values),
             grid positions at time b for all satellites (3 * n_sats values)]
    """

    def __init__(self, objective, times=(0, 2)):
        if len(times) != 2 or times[0] == times[1]:
            raise ValueError("times must be two different observation indices, e.g. (0, 2)")
        self.objective = objective
        self.times = tuple(times)
        self.n_sats = objective.config.n_sats

        stms = objective.propagator.stms
        rows = []
        for k in self.times:
            inflation = 1.0 if k == 0 else INFLATION_FACTOR
            rows.append(stms[k][:3, :] / inflation)   # grid position at time k from the 6 starting values
        self.matrix = np.vstack(rows)                  # L, 6 x 6
        self.inverse = np.linalg.inv(self.matrix)      # L^-1

    @property
    def n_variables(self):
        return 6 * self.n_sats

    def bounds(self):
        """Every value of z is a grid coordinate in [-1, 1]."""
        return -np.ones(self.n_variables), np.ones(self.n_variables)

    def to_vector(self, z):
        """Grid positions at the two times -> ESA decision vector."""
        z = np.asarray(z, dtype=float).reshape(2, self.n_sats, 3)
        grid_positions = np.hstack([z[0], z[1]])           # (n_sats, 6)
        states = grid_positions @ self.inverse.T            # L^-1 for every satellite
        return encode(states)

    def from_vector(self, x):
        """ESA decision vector -> grid positions at the two times (inverse of to_vector)."""
        grid_positions = decode(x, self.n_sats) @ self.matrix.T
        return np.concatenate([grid_positions[:, :3].ravel(), grid_positions[:, 3:].ravel()])

    def velocity_excess(self, x):
        """How far the velocities exceed ESA's bounds of +-10 (0 if they are all valid)."""
        velocities = np.abs(np.asarray(x)[3 * self.n_sats:])
        return float(np.sum(np.maximum(velocities - VELOCITY_BOUND, 0.0)))

    def __call__(self, z):
        """
        Objective value of z.

        A z whose velocities fall outside ESA's bounds is not a valid
        solution. It gets a positive value (worse than any valid formation,
        which scores 0 or less) that grows with the size of the violation,
        so the optimiser is guided back towards valid velocities.
        """
        x = self.to_vector(z)
        excess = self.velocity_excess(x)
        if excess > 0:
            return excess
        return self.objective(x)
