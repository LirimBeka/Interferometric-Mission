"""Common result format for all optimisation methods."""

from dataclasses import dataclass, field

import numpy as np


@dataclass
class OptimizationResult:
    method: str                 # name of the method, e.g. "random"
    x: np.ndarray               # best decision vector found
    value: float                # objective value of x (lower is better)
    n_evaluations: int          # how many times the objective was called
    seconds: float              # running time
    history: list = field(default_factory=list)   # best value after each iteration
    settings: dict = field(default_factory=dict)  # parameters used, e.g. seed

    def summary(self):
        """Short dictionary with the main numbers (used for printing and saving)."""
        return {
            "method": self.method,
            "value": float(self.value),
            "n_evaluations": int(self.n_evaluations),
            "seconds": round(float(self.seconds), 2),
            "settings": self.settings,
        }
