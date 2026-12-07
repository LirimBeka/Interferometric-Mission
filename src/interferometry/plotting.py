"""
Figures for the report:
  - the mothership orbit in the Earth-Moon system
  - a formation on the grid at the three observation times, on all three planes
  - the progress of the optimisers (best value against number of evaluations)

All figures are saved as PNG files; nothing is shown on screen, so the code
also works without a display.
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")                     # draw to files only
import matplotlib.pyplot as plt           # noqa: E402
import numpy as np                        # noqa: E402

from .grid import PLANES, to_cells, project            # noqa: E402
from .grid_parametrization import GridParametrization  # noqa: E402
from .optimizers import random_search, differential_evolution, search_bounds  # noqa: E402
from .orbit import propagate_trajectory                # noqa: E402

TIME_LABELS = ["t = 0", "t = T", "t = 2T"]


def _save(figure, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(figure)
    return path


def plot_orbit(config, mu, path):
    """Mothership orbit over one period, seen from above (x-y) and from the side (x-z)."""
    _, states = propagate_trajectory(config.mothership_state, config.period, mu, n_points=600)
    figure, axes = plt.subplots(1, 2, figsize=(11, 5))
    for ax, (i, j, label) in zip(axes, [(0, 1, "y"), (0, 2, "z")]):
        ax.plot(states[:, i], states[:, j], color="tab:blue", label=f"{config.orbit} orbit")
        ax.plot(states[0, i], states[0, j], "o", color="tab:blue", label="start (t = 0)")
        ax.plot(-mu, 0, "o", color="tab:green", markersize=10, label="Earth")
        ax.plot(1 - mu, 0, "o", color="gray", markersize=6, label="Moon")
        ax.set_xlabel("x (Earth-Moon distances)")
        ax.set_ylabel(f"{label} (Earth-Moon distances)")
        ax.set_aspect("equal", adjustable="datalim")
        ax.grid(alpha=0.3)
    axes[0].set_title("Seen from above (x-y)")
    axes[1].set_title("Seen from the side (x-z)")
    axes[0].legend(loc="best", fontsize=8)
    figure.suptitle(f"Mothership orbit: {config.name} problem ({config.problem_id})")
    return _save(figure, path)


def plot_formation(objective, x, path):
    """
    Occupied grid squares at each observation time (rows) and on each plane
    (columns). The title of each panel gives its fill factor.
    """
    config = objective.config
    size = config.grid_size
    positions = objective.propagator.relative_positions(x)
    details = objective.details(x)

    figure, axes = plt.subplots(3, 3, figsize=(11, 11))
    for k in range(3):
        cells = to_cells(positions[k], size, objective.inflation_at(k))
        on_grid = len(cells)
        for col, plane in enumerate(PLANES):
            ax = axes[k, col]
            image = np.zeros((size, size))
            for a, b in project(cells, plane):
                image[b, a] = 1                     # row = second axis, column = first axis
            ax.imshow(image, origin="lower", cmap="Blues", vmin=0, vmax=1.4)
            ax.set_xticks(np.arange(-0.5, size, 1), minor=True)
            ax.set_yticks(np.arange(-0.5, size, 1), minor=True)
            ax.grid(which="minor", color="lightgray", linewidth=0.5)
            ax.tick_params(which="both", bottom=False, left=False, labelbottom=False, labelleft=False)
            # The mothership is at position 0, the corner between squares size//2 - 1 and size//2
            centre = size // 2 - 0.5
            ax.plot(centre, centre, "x", color="tab:red", markersize=8)
            ax.set_title(f"{TIME_LABELS[k]}, {plane}: {details[k][plane]:.4f}", fontsize=9)
            if col == 0:
                ax.set_ylabel(f"{on_grid} of {config.n_sats} satellites on the grid", fontsize=8)
    value = objective(x)
    figure.suptitle(f"Formation of the {config.name} problem, objective value {value:.6f} "
                    f"(best possible {objective.best_possible:.6f})\n"
                    "blue = occupied square, red x = mothership", fontsize=11)
    return _save(figure, path)


def convergence_runs(objective, n_evaluations, seed=0):
    """
    Run random search, DE and grid-de with the same budget.
    Returns {method: (evaluations, best value so far)}.
    """
    runs = {}

    rs = random_search(objective, n_evaluations, seed=seed, velocity_scale=0.1, record_every=100)
    evaluations = np.minimum(np.arange(1, len(rs.history) + 1) * 100, n_evaluations)
    runs["random"] = (evaluations, np.array(rs.history))

    lower, upper = search_bounds(objective.config, 0.1)
    de = differential_evolution(objective, lower, upper, n_evaluations, seed=seed)
    pop = de.settings["population_size"]
    runs["de"] = (np.arange(1, len(de.history) + 1) * pop, np.array(de.history))

    grid = GridParametrization(objective)
    lower, upper = grid.bounds()
    gde = differential_evolution(grid, lower, upper, n_evaluations, seed=seed)
    # Positive values mean "velocities outside ESA's bounds": no valid formation yet, shown as 0
    runs["grid-de"] = (np.arange(1, len(gde.history) + 1) * pop, np.minimum(np.array(gde.history), 0.0))

    return runs


def plot_convergence(runs, best_possible, title, path):
    """Best value found so far against the number of evaluations, one line per method."""
    figure, ax = plt.subplots(figsize=(8, 5))
    for method, (evaluations, values) in runs.items():
        ax.plot(evaluations, values, label=method, linewidth=2)
    ax.axhline(best_possible, color="gray", linestyle="--", label="best possible")
    ax.set_xlabel("objective evaluations")
    ax.set_ylabel("best objective value so far (lower is better)")
    ax.set_title(title)
    ax.grid(alpha=0.3)
    ax.legend()
    return _save(figure, path)
