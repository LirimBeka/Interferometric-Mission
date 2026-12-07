"""Tests for the figures (plotting.py): every function must write a PNG file."""

import numpy as np
import pytest

from interferometry.config import MU, get_problem
from interferometry.objective import Objective
from interferometry.plotting import plot_orbit, plot_formation, convergence_runs, plot_convergence

PNG_SIGNATURE = b"\x89PNG"


@pytest.fixture(scope="module")
def easy():
    return Objective(get_problem("easy"), MU)


def is_png(path):
    return path.exists() and path.read_bytes()[:4] == PNG_SIGNATURE


@pytest.mark.parametrize("problem", ["easy", "hard"])
def test_orbit_figure(tmp_path, problem):
    assert is_png(plot_orbit(get_problem(problem), MU, tmp_path / "orbit.png"))


def test_formation_figure(tmp_path, easy):
    x = np.zeros(30)
    assert is_png(plot_formation(easy, x, tmp_path / "formation.png"))


def test_convergence_runs_and_figure(tmp_path, easy):
    runs = convergence_runs(easy, 500, seed=0)
    assert set(runs) == {"random", "de", "grid-de"}
    for evaluations, values in runs.values():
        assert len(evaluations) == len(values)
        assert np.all(np.diff(values) <= 0)       # best value so far never gets worse
        assert np.all(values <= 0)
    assert is_png(plot_convergence(runs, easy.best_possible, "test", tmp_path / "progress.png"))
