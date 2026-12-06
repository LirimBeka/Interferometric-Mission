"""
Problem settings for the three SpOC-3 Interferometric Mission problems.

All values are taken from ESA's official problem definitions
(https://github.com/esa/SpOC3, folder "Challenge 2 Interferometric Mission").

Units: the Earth-Moon system is "nondimensional". Lengths are measured in
units of the Earth-Moon distance and time is scaled so that the Moon needs
2*pi time units for one revolution. The mothership's starting state and
period below are given in these units.
"""

from dataclasses import dataclass

import numpy as np

# Constants shared by all three problems
MU = 0.01215058560962404        # Moon mass / (Earth mass + Moon mass)
SCALING_FACTOR = 1e-4           # size of the formation compared to the orbit
INFLATION_FACTOR = 1.23         # grid relaxation after 1 and 2 periods
N_MEASUREMENTS = 3              # observations at t = 0, 1 and 2 periods
POSITION_BOUND = 1.0            # relative positions must lie in [-1, 1]
VELOCITY_BOUND = 10.0           # relative velocities must lie in [-10, 10]
CHALLENGE_ID = "spoc-3-interferometric-mission"

# Mothership orbits: starting state [x, y, z, vx, vy, vz] and period
DRO_STATE = (0.896508460944940632764, 0.0, 0.0,
             0.000000000000013951082, 0.474817948848534454598, 0.0)
DRO_PERIOD = 2.6905181697222775

HALO_STATE = (1.0829551779304256e+00, -6.9232801936027592e-27, -2.0231744561698364e-01,
              9.7888791827480806e-15, -2.0102644884016105e-01, 2.4744866465838825e-14)
HALO_PERIOD = 2.383491010514447


@dataclass(frozen=True)
class ProblemConfig:
    """Settings of one problem. frozen=True means they cannot be changed by accident."""

    name: str                     # short name used in this project: easy, medium, hard
    problem_id: str               # official ESA problem identifier
    orbit: str                    # "DRO" or "halo"
    n_sats: int                   # number of satellites
    grid_size: int                # the grid is grid_size x grid_size squares
    mothership_state: tuple       # mothership state at t = 0
    period: float                 # mothership orbital period

    @property
    def n_variables(self):
        """Length of the decision vector: 6 numbers per satellite."""
        return 6 * self.n_sats

    @property
    def observation_times(self):
        """The three observation times: 0, 1 period and 2 periods."""
        return tuple(k * self.period for k in range(N_MEASUREMENTS))

    def bounds(self):
        """
        Lower and upper bounds of the decision vector, in ESA's order:
        3*N position values in [-1, 1], then 3*N velocity values in [-10, 10].
        """
        n_pos = 3 * self.n_sats
        lower = np.concatenate([np.full(n_pos, -POSITION_BOUND), np.full(n_pos, -VELOCITY_BOUND)])
        upper = np.concatenate([np.full(n_pos, POSITION_BOUND), np.full(n_pos, VELOCITY_BOUND)])
        return lower, upper


PROBLEMS = {
    "easy": ProblemConfig(
        name="easy",
        problem_id="tiny-observatory-in-dro",
        orbit="DRO",
        n_sats=5,
        grid_size=11,
        mothership_state=DRO_STATE,
        period=DRO_PERIOD,
    ),
    "medium": ProblemConfig(
        name="medium",
        problem_id="large-observatory-in-dro",
        orbit="DRO",
        n_sats=40,
        grid_size=21,
        mothership_state=DRO_STATE,
        period=DRO_PERIOD,
    ),
    "hard": ProblemConfig(
        name="hard",
        problem_id="large-observatory-in-halo",
        orbit="halo",
        n_sats=40,
        grid_size=21,
        mothership_state=HALO_STATE,
        period=HALO_PERIOD,
    ),
}


def get_problem(name):
    """
    Return the settings of a problem.

    name can be the short name ("easy", "medium", "hard")
    or the official ESA identifier (e.g. "tiny-observatory-in-dro").
    """
    key = name.strip().lower()
    if key in PROBLEMS:
        return PROBLEMS[key]
    for config in PROBLEMS.values():
        if config.problem_id == key:
            return config
    valid = list(PROBLEMS) + [c.problem_id for c in PROBLEMS.values()]
    raise ValueError(f"Unknown problem '{name}'. Choose one of: {', '.join(valid)}")
