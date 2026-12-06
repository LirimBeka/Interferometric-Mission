"""
Observation grid and fill factor, following ESA's SpOC-3 scoring rules.

At each observation time:
  1. Positions are divided by the inflation factor (only at t = T and 2T).
  2. Satellites outside the open box (-1, 1) in any coordinate are dropped.
  3. The remaining positions are put into grid squares (cells).
  4. The cells are projected onto the XY, XZ and YZ planes. Several
     satellites in the same square of a plane count as one.
  5. On each plane we count the unique baselines: all different difference
     vectors between occupied squares, including the zero vector.
  6. The fill factor is that count divided by the number of possible
     difference vectors, (2 * grid_size - 1) ** 2.

ESA computes step 5 as the number of non-zero entries of the 2D
autocorrelation of the occupied squares. Counting the unique differences
directly gives the same number (each non-zero autocorrelation entry is one
difference vector that occurs at least once) and works with whole numbers,
so there is no rounding error.
"""

import numpy as np

# Which coordinates (0 = x, 1 = y, 2 = z) form each observation plane
PLANES = {"XY": (0, 1), "XZ": (0, 2), "YZ": (1, 2)}


def to_cells(positions, grid_size, inflation=1.0):
    """
    Grid squares of the satellites that are on the grid.

    positions : array (n_sats, 3) of relative positions in grid units
    grid_size : number of squares along each side
    inflation : the positions are divided by this value first

    Returns an integer array (m, 3) with m <= n_sats.

    Cell index = int(p * grid_size / 2 + grid_size // 2), as in ESA's code.
    int() cuts off the decimals towards zero, so values just below zero
    (between -0.5 and 0) also land in cell 0.
    """
    scaled = np.asarray(positions, dtype=float) / inflation
    on_grid = np.all((scaled > -1.0) & (scaled < 1.0), axis=1)
    kept = scaled[on_grid]
    return (kept * grid_size / 2 + grid_size // 2).astype(int)


def project(cells, plane):
    """
    Occupied squares of one plane, without duplicates.

    cells : integer array (m, 3)
    plane : "XY", "XZ" or "YZ"
    Returns an integer array (k, 2) with k <= m.
    """
    columns = PLANES[plane]
    if len(cells) == 0:
        return np.zeros((0, 2), dtype=int)
    return np.unique(cells[:, columns], axis=0)


def count_baselines(points):
    """
    Number of unique difference vectors between the points of one plane,
    including the zero vector (a point minus itself).

    points : integer array (k, 2) of occupied squares (no duplicates)
    """
    if len(points) == 0:
        return 0
    differences = (points[:, None, :] - points[None, :, :]).reshape(-1, 2)
    # Turn each difference (dx, dy) into one whole number so that np.unique
    # works on a flat array, which is much faster than comparing rows.
    span = 2 * int(np.abs(differences).max()) + 1
    keys = differences[:, 0] * span + differences[:, 1]
    return len(np.unique(keys))


def fill_factor(points, grid_size):
    """Unique baselines divided by all possible ones, (2 * grid_size - 1) ** 2."""
    return count_baselines(points) / (2 * grid_size - 1) ** 2


def plane_fill_factors(positions, grid_size, inflation=1.0):
    """
    Fill factor on each of the three planes at one observation time.

    Returns a dict {"XY": f, "XZ": f, "YZ": f}.
    """
    cells = to_cells(positions, grid_size, inflation)
    return {plane: fill_factor(project(cells, plane), grid_size) for plane in PLANES}


def max_fill_factor(n_sats, grid_size):
    """
    Highest possible fill factor on one plane: the zero vector plus
    n_sats * (n_sats - 1) different differences, limited by the grid.
    """
    possible = (2 * grid_size - 1) ** 2
    return min(1 + n_sats * (n_sats - 1), possible) / possible
