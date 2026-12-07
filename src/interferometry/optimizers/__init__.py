"""
Optimisation methods for the SpOC-3 objective.

Every method returns an OptimizationResult, so results from different
methods can be saved and compared in the same way.
"""

from .result import OptimizationResult
from .random_search import random_search
from .differential_evolution import differential_evolution
from .bounds import search_bounds

__all__ = ["OptimizationResult", "random_search", "differential_evolution", "search_bounds"]
