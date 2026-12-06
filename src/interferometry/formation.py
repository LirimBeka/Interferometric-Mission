"""
Motion of the satellites relative to the mothership.

Every satellite starts very close to the mothership. For such small offsets
the State Transition Matrix gives the offset at a later time directly:

    offset(t) = STM(t) @ offset(0)

so one integration of the mothership orbit is enough for all satellites.

Scaling
-------
The decision vector uses "grid units": a position of +-1 is the edge of the
observation grid. The physical offset is that value times SCALING_FACTOR
(1e-4 Earth-Moon distances). Because the STM relation is linear, scaling
down, propagating and scaling back up gives the same result as propagating
the grid-unit values directly. The scaling is still applied explicitly to
keep the code close to the physical meaning; test_formation.py checks the
result against a full nonlinear simulation at the physical scale.
"""

import numpy as np

from .config import SCALING_FACTOR
from .encoding import decode
from .orbit import mothership_at_observations


class FormationPropagator:
    """
    Moves a formation of satellites to the observation times of a problem.

    The mothership orbit and its STMs are computed once, when the object is
    created. After that, each call only needs a few matrix multiplications,
    which keeps the objective function fast during optimisation.
    """

    def __init__(self, config, mu):
        self.config = config
        self.mu = mu
        self.mothership_states, self.stms = mothership_at_observations(config, mu)

    def relative_states(self, x):
        """
        Relative states of all satellites at the observation times.

        x : ESA decision vector (length 6 * n_sats), in grid units
        Returns an array (n_times, n_sats, 6), in grid units.
        """
        states = decode(x, self.config.n_sats)            # (n_sats, 6)
        physical = states * SCALING_FACTOR                # real offsets
        # For each time k: (6 x 6) @ (6 x n_sats) -> (6 x n_sats)
        moved = np.einsum("kij,nj->kni", self.stms, physical)
        return moved / SCALING_FACTOR                     # back to grid units

    def relative_positions(self, x):
        """Relative positions only: array (n_times, n_sats, 3), in grid units."""
        return self.relative_states(x)[:, :, :3]
