"""Tests for random search, saving results and the command line."""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from interferometry.config import MU, get_problem
from interferometry.objective import Objective
from interferometry.optimizers import random_search
from interferometry.results import save_result, load_vector

PROJECT_ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="module")
def easy():
    return Objective(get_problem("easy"), MU)


def test_result_is_within_bounds(easy):
    result = random_search(easy, 200, seed=1, velocity_scale=0.1)
    lower, upper = easy.config.bounds()
    assert np.all(result.x >= lower) and np.all(result.x <= upper)
    assert np.all(np.abs(result.x[15:]) <= 1.0)   # velocities limited by the scale


def test_reported_value_is_correct(easy):
    result = random_search(easy, 200, seed=2, velocity_scale=0.05)
    assert easy(result.x) == pytest.approx(result.value)
    assert result.n_evaluations == 200


def test_history_never_gets_worse(easy):
    result = random_search(easy, 500, seed=3, velocity_scale=0.05, record_every=50)
    assert len(result.history) == 10
    assert all(b <= a for a, b in zip(result.history, result.history[1:]))
    assert result.history[-1] == result.value


def test_same_seed_gives_same_result(easy):
    a = random_search(easy, 100, seed=7, velocity_scale=0.05)
    b = random_search(easy, 100, seed=7, velocity_scale=0.05)
    np.testing.assert_array_equal(a.x, b.x)


def test_invalid_settings_are_rejected(easy):
    with pytest.raises(ValueError):
        random_search(easy, 0)
    with pytest.raises(ValueError):
        random_search(easy, 10, velocity_scale=2.0)


def test_save_and_load(easy, tmp_path):
    result = random_search(easy, 50, seed=4, velocity_scale=0.05)
    vector_path, summary_path = save_result(result, easy.config, tmp_path)
    np.testing.assert_array_equal(load_vector(vector_path), result.x)
    summary = json.loads(summary_path.read_text())
    assert summary["problem_id"] == "tiny-observatory-in-dro"
    assert summary["value"] == pytest.approx(result.value)


def test_command_line_optimize_and_evaluate(tmp_path):
    # Run main.py the same way a user would, in a temporary results folder
    run = [sys.executable, str(PROJECT_ROOT / "main.py")]
    optimize = subprocess.run(
        run + ["optimize", "--problem", "easy", "--method", "random", "--evaluations", "50",
               "--velocity-scale", "0.05", "--results-dir", str(tmp_path)],
        capture_output=True, text=True, check=True,
    )
    assert "Objective value" in optimize.stdout
    solution = tmp_path / "solutions" / "easy_random.npy"
    assert solution.exists()

    evaluate = subprocess.run(
        run + ["evaluate", "--problem", "easy", "--solution", str(solution)],
        capture_output=True, text=True, check=True,
    )
    assert "Objective value" in evaluate.stdout
