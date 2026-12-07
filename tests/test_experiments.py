"""Test for the experiment script (run_experiments.py), with a tiny budget."""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np

from interferometry.config import MU, get_problem
from interferometry.objective import Objective

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def test_experiment_script_saves_runs_and_best_solution(tmp_path):
    subprocess.run(
        [sys.executable, str(PROJECT_ROOT / "run_experiments.py"),
         "--problems", "easy", "--seeds", "0", "1", "--evaluations", "500",
         "--results-dir", str(tmp_path)],
        capture_output=True, text=True, check=True,
    )
    runs = [json.loads((tmp_path / "runs" / f"easy_seed{s}.json").read_text()) for s in (0, 1)]
    best = json.loads((tmp_path / "solutions" / "easy_best.json").read_text())
    summary = json.loads((tmp_path / "summary.json").read_text())

    # The best solution is the better of the two runs
    assert best["value"] == min(run["value"] for run in runs)
    assert summary["best"]["easy"] == best["value"]

    # The saved vector really has the reported score
    x = np.load(tmp_path / "solutions" / "easy_best.npy")
    assert Objective(get_problem("easy"), MU)(x) == best["value"]
