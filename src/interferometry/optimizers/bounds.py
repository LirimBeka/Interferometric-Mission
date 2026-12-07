"""Search bounds shared by the optimisers."""


def search_bounds(config, velocity_scale=1.0):
    """
    Lower and upper bounds for the search.

    Positions keep ESA's range [-1, 1]. Velocities are searched in
    [-10, 10] * velocity_scale: smaller velocities keep the satellites near
    the grid, and the result always stays inside ESA's bounds.
    """
    if not 0 < velocity_scale <= 1:
        raise ValueError("velocity_scale must be in (0, 1]")
    lower, upper = config.bounds()
    n_pos = 3 * config.n_sats
    lower[n_pos:] *= velocity_scale
    upper[n_pos:] *= velocity_scale
    return lower, upper
