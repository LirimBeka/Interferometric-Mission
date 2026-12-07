"""Tests for ESA submission files (submission.py)."""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from interferometry.config import get_problem
from interferometry.submission import create_submission, read_submission, check_vector

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def valid_vector(config, seed=0):
    lower, upper = config.bounds()
    return np.random.default_rng(seed).uniform(lower, upper)


def test_file_has_esa_format(tmp_path):
    config = get_problem("easy")
    path = create_submission(valid_vector(config), config, tmp_path / "s.json",
                             name="test", description="hello")
    content = json.loads(path.read_text())
    assert isinstance(content, list) and len(content) == 1
    entry = content[0]
    assert set(entry) == {"decisionVector", "problem", "challenge", "name", "description"}
    assert entry["problem"] == "tiny-observatory-in-dro"
    assert entry["challenge"] == "spoc-3-interferometric-mission"
    assert entry["name"] == "test" and entry["description"] == "hello"
    assert len(entry["decisionVector"]) == 30


@pytest.mark.parametrize("name, problem_id", [
    ("easy", "tiny-observatory-in-dro"),
    ("medium", "large-observatory-in-dro"),
    ("hard", "large-observatory-in-halo"),
])
def test_vector_is_stored_exactly(tmp_path, name, problem_id):
    # JSON keeps every digit of a Python float, so the vector comes back unchanged
    config = get_problem(name)
    x = valid_vector(config, seed=1)
    path = create_submission(x, config, tmp_path / f"{name}.json")
    loaded, loaded_id = read_submission(path)
    np.testing.assert_array_equal(loaded, x)
    assert loaded_id == problem_id


def test_invalid_vectors_are_rejected(tmp_path):
    config = get_problem("easy")
    x = valid_vector(config)
    with pytest.raises(ValueError):
        check_vector(x[:-1], config)                 # wrong length
    bad = x.copy()
    bad[0] = 1.5                                     # position outside [-1, 1]
    with pytest.raises(ValueError):
        check_vector(bad, config)
    bad = x.copy()
    bad[20] = -11.0                                  # velocity outside [-10, 10]
    with pytest.raises(ValueError):
        create_submission(bad, config, tmp_path / "bad.json")
    assert not (tmp_path / "bad.json").exists()      # nothing is written for an invalid vector
    bad = x.copy()
    bad[3] = np.nan
    with pytest.raises(ValueError):
        check_vector(bad, config)


def test_command_line_submit(tmp_path):
    config = get_problem("easy")
    solution = tmp_path / "x.npy"
    np.save(solution, valid_vector(config))
    output = tmp_path / "submission.json"
    subprocess.run(
        [sys.executable, str(PROJECT_ROOT / "main.py"), "submit", "--problem", "easy",
         "--solution", str(solution), "--output", str(output)],
        capture_output=True, text=True, check=True,
    )
    x, problem_id = read_submission(output)
    np.testing.assert_array_equal(x, np.load(solution))
    assert problem_id == "tiny-observatory-in-dro"
