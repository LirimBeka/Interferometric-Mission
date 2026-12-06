"""
The official objective function of the SpOC-3 Interferometric Mission.

For each observation time i (t = 0, T, 2T) the fill factors of the three
planes are added up:

    S_i = f_i,XY + f_i,XZ + f_i,YZ

The objective is the worst of the three sums, with a minus sign because
ESA's leaderboard minimises:

    f = -min(S_1, S_2, S_3)

So a formation only scores well if it is good at all three times.
Lower (more negative) is better. The best possible value is
-3 * max_fill_factor(n_sats, grid_size), e.g. -3 * 21/441 = -0.1429 for
the easy problem.

Note: ESA's README writes "max" in this formula, but ESA's evaluation code
uses the minimum ("worst of all three observations"), and the code is what
scores submissions.
"""

from .config import INFLATION_FACTOR
from .formation import FormationPropagator
from .grid import plane_fill_factors, max_fill_factor


class Objective:
    """
    Objective function of one problem.

    Create it once per problem (this integrates the mothership orbit), then
    call it with decision vectors:

        objective = Objective(get_problem("easy"), MU)
        value = objective(x)
    """

    def __init__(self, config, mu):
        self.config = config
        self.propagator = FormationPropagator(config, mu)
        self.n_evaluations = 0

    def inflation_at(self, k):
        """Grid inflation at observation k: none at t = 0, 1.23 at t = T and 2T."""
        return 1.0 if k == 0 else INFLATION_FACTOR

    def details(self, x):
        """
        Fill factor of every plane at every observation time.

        Returns a list with one dict per time, e.g.
            [{"XY": 0.03, "XZ": 0.04, "YZ": 0.02}, {...}, {...}]
        """
        positions = self.propagator.relative_positions(x)   # (n_times, n_sats, 3)
        return [
            plane_fill_factors(positions[k], self.config.grid_size, self.inflation_at(k))
            for k in range(len(positions))
        ]

    def sums_per_time(self, x):
        """S_i: sum of the three plane fill factors at each observation time."""
        return [sum(factors.values()) for factors in self.details(x)]

    def __call__(self, x):
        """Objective value f = -min_i S_i (lower is better)."""
        self.n_evaluations += 1
        value = -min(self.sums_per_time(x))
        return value + 0.0   # turns -0.0 into 0.0 so results print cleanly

    @property
    def best_possible(self):
        """Lowest value the objective can reach in theory."""
        return -3 * max_fill_factor(self.config.n_sats, self.config.grid_size)
