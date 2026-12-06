"""
Saving and loading solutions.

Each run produces two files in results/solutions/:
    <problem>_<method>.npy    the decision vector (numpy format, exact values)
    <problem>_<method>.json   the summary: score, evaluations, time, settings
"""

import json
from pathlib import Path

import numpy as np


def save_result(result, config, results_dir="results"):
    """Save a result and return the paths of the two files."""
    folder = Path(results_dir) / "solutions"
    folder.mkdir(parents=True, exist_ok=True)
    stem = f"{config.name}_{result.method}"

    vector_path = folder / f"{stem}.npy"
    np.save(vector_path, np.asarray(result.x, dtype=float))

    summary = {"problem": config.name, "problem_id": config.problem_id, **result.summary()}
    summary_path = folder / f"{stem}.json"
    summary_path.write_text(json.dumps(summary, indent=2))

    return vector_path, summary_path


def load_vector(path):
    """Load a decision vector saved by save_result (.npy)."""
    return np.load(path)
