"""
Submission files for ESA's Optimize platform (https://optimize.esa.int).

The platform expects a JSON file containing a list with one entry:

    [
      {
        "decisionVector": [x1, x2, ...],
        "problem": "tiny-observatory-in-dro",
        "challenge": "spoc-3-interferometric-mission",
        "name": "...",
        "description": "..."
      }
    ]

This is the format written by the submission helper in ESA's SpOC-3
tutorial notebook.
"""

import json
from pathlib import Path

import numpy as np

from .config import CHALLENGE_ID


def check_vector(x, config):
    """Raise ValueError if x is not a valid decision vector for this problem."""
    x = np.asarray(x, dtype=float)
    if x.ndim != 1 or x.size != config.n_variables:
        raise ValueError(f"Decision vector must have length {config.n_variables}, got shape {x.shape}")
    if not np.all(np.isfinite(x)):
        raise ValueError("Decision vector contains NaN or infinite values")
    lower, upper = config.bounds()
    outside = np.flatnonzero((x < lower) | (x > upper))
    if outside.size:
        raise ValueError(f"{outside.size} values are outside ESA's bounds (first at index {outside[0]})")


def create_submission(x, config, path, name="", description=""):
    """Check x and write it as an ESA submission file. Returns the path."""
    check_vector(x, config)
    entry = {
        "decisionVector": [float(value) for value in x],
        "problem": config.problem_id,
        "challenge": CHALLENGE_ID,
        "name": name,
        "description": description,
    }
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps([entry], indent=2))
    return path


def read_submission(path):
    """Read a submission file. Returns (decision vector, problem id)."""
    entries = json.loads(Path(path).read_text())
    if not isinstance(entries, list) or len(entries) != 1:
        raise ValueError("A submission file must contain a list with exactly one entry")
    entry = entries[0]
    return np.array(entry["decisionVector"], dtype=float), entry["problem"]
