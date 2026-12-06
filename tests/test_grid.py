"""Tests for the grid and fill factor (grid.py)."""

import numpy as np
import pytest
from scipy.signal import correlate

from interferometry.grid import (
    to_cells,
    project,
    count_baselines,
    fill_factor,
    plane_fill_factors,
    max_fill_factor,
)


def cell_centre(cell, grid_size):
    """
    A position (grid units) in the middle of the range that lands in a cell.

    Cell c covers positions p with c <= p * grid_size / 2 + grid_size // 2 < c + 1,
    limited to the open box (-1, 1). Because int() cuts towards zero, cell 0
    also takes everything down to -1, and the last cell stops at +1 (half width).
    """
    cell = np.asarray(cell, dtype=float)
    half = grid_size / 2
    low = (cell - grid_size // 2) / half
    high = (cell + 1 - grid_size // 2) / half
    low = np.where(cell == 0, -1.0, low)
    high = np.minimum(high, 1.0)
    return (low + high) / 2


# --- Placing positions into cells -----------------------------------------

def test_cell_formula_examples():
    # grid_size 11: cell = int(p * 5.5 + 5)
    positions = np.array([
        [0.0, 0.99, -0.99],     # -> 5, 10, int(-0.445) = 0
        [-0.1, 0.1, 0.5],       # -> int(4.45) = 4, int(5.55) = 5, int(7.75) = 7
    ])
    np.testing.assert_array_equal(to_cells(positions, 11), [[5, 10, 0], [4, 5, 7]])


def test_satellites_outside_are_dropped():
    positions = np.array([
        [0.0, 0.0, 0.0],        # kept
        [1.0, 0.0, 0.0],        # x = 1 exactly: outside (the box is open)
        [0.0, -1.5, 0.0],       # outside
        [0.5, 0.5, 0.5],        # kept
    ])
    assert len(to_cells(positions, 11)) == 2


def test_edge_cells_have_different_widths():
    # grid_size 11: cell 0 covers (-1, -0.727), wider than a normal cell (0.182),
    # while cell 10 only covers [0.909, 1), half a cell. This follows from
    # ESA's formula and is reproduced on purpose.
    assert to_cells(np.array([[-0.99, -0.75, 0.0]]), 11)[0, :2].tolist() == [0, 0]
    assert to_cells(np.array([[0.95, 0.90, 0.0]]), 11)[0, :2].tolist() == [10, 9]


def test_inflation_brings_satellites_back_on_the_grid():
    positions = np.array([[1.1, 0.0, 0.0]])
    assert len(to_cells(positions, 11)) == 0                  # outside without inflation
    assert len(to_cells(positions, 11, inflation=1.23)) == 1  # 1.1 / 1.23 = 0.89 is inside


# --- Projection -----------------------------------------------------------

def test_projection_removes_duplicates():
    # Two satellites differ only in z: same square on the XY plane
    cells = np.array([[3, 4, 1], [3, 4, 8]])
    assert len(project(cells, "XY")) == 1
    assert len(project(cells, "XZ")) == 2
    assert len(project(cells, "YZ")) == 2


# --- Counting baselines (small examples you can check by hand) ------------

def test_single_point_has_only_the_zero_baseline():
    assert count_baselines(np.array([[2, 3]])) == 1


def test_three_points_in_a_row():
    # (0,0), (1,0), (2,0): differences 0, +-1, +-2 along x -> 5 unique
    # (the difference 1 appears twice but counts once)
    assert count_baselines(np.array([[0, 0], [1, 0], [2, 0]])) == 5


def test_three_points_in_a_corner():
    # (0,0), (1,0), (0,1): zero, +-(1,0), +-(0,1), +-(1,-1) -> 7 unique
    assert count_baselines(np.array([[0, 0], [1, 0], [0, 1]])) == 7


def test_no_points():
    assert count_baselines(np.zeros((0, 2), dtype=int)) == 0


# --- Fill factor ----------------------------------------------------------

def test_one_satellite_fill_factor():
    # Only the zero baseline out of 21 * 21 = 441 possible ones
    factors = plane_fill_factors(np.zeros((1, 3)), 11)
    for value in factors.values():
        assert value == pytest.approx(1 / 441)


def test_perfect_golomb_formation_reaches_the_maximum():
    # 5 cells whose projections are perfect Golomb patterns on all three planes:
    # all 20 differences are different -> 1 + 20 = 21 baselines -> 21/441
    cells = np.array([[5, 1, 10], [8, 10, 1], [7, 3, 5], [10, 3, 7], [1, 3, 10]])
    positions = cell_centre(cells, 11)
    np.testing.assert_array_equal(to_cells(positions, 11), cells)
    for value in plane_fill_factors(positions, 11).values():
        assert value == pytest.approx(21 / 441)
        assert value == pytest.approx(max_fill_factor(5, 11))


def test_max_fill_factor_values():
    assert max_fill_factor(5, 11) == pytest.approx(21 / 441)
    assert max_fill_factor(40, 21) == pytest.approx(1561 / 1681)


# --- Agreement with ESA's method -------------------------------------------

def esa_style_fill_factors(positions, grid_size, inflation=1.0):
    """
    Independent reference that follows the steps of ESA's published code:
    a 3D grid of zeros and ones, maximum along one axis for each plane,
    2D autocorrelation with scipy, count of the non-zero entries.
    """
    points = np.asarray(positions, dtype=float) / inflation
    points = points[np.max(points, axis=1) < 1]
    points = points[np.min(points, axis=1) > -1]
    cells = (points * grid_size / 2 + int(grid_size / 2)).astype(int)
    occupied = np.zeros((grid_size, grid_size, grid_size))
    for i, j, k in cells:
        occupied[i, j, k] = 1
    planes = {"XY": occupied.max(axis=2), "XZ": occupied.max(axis=1), "YZ": occupied.max(axis=0)}
    result = {}
    for name, image in planes.items():
        auto = correlate(image, image, mode="full")
        auto[auto < 1e-8] = 0
        result[name] = np.count_nonzero(auto) / auto.size
    return result


@pytest.mark.parametrize("n_sats, grid_size", [(5, 11), (40, 21)])
@pytest.mark.parametrize("inflation", [1.0, 1.23])
def test_matches_esa_method_on_random_formations(n_sats, grid_size, inflation):
    rng = np.random.default_rng(n_sats + grid_size)
    for _ in range(50):
        positions = rng.uniform(-1.3, 1.3, size=(n_sats, 3))  # some satellites fall off
        ours = plane_fill_factors(positions, grid_size, inflation)
        reference = esa_style_fill_factors(positions, grid_size, inflation)
        for plane in ours:
            assert ours[plane] == pytest.approx(reference[plane], abs=1e-12)
