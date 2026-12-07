"""
Final experiments: run grid-de with several seeds per problem, keep every
run's summary and the best solution of each problem.

Output (in results/):
    runs/<problem>_seed<k>.json     summary of every single run
    solutions/<problem>_best.npy    best decision vector of each problem
    solutions/<problem>_best.json   its summary
    summary.json                    all runs and the best value per problem

Example:
    python run_experiments.py --problems medium hard --seeds 0 1 2 --evaluations 100000
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from interferometry.config import MU, get_problem                          # noqa: E402
from interferometry.grid_parametrization import GridParametrization        # noqa: E402
from interferometry.objective import Objective                             # noqa: E402
from interferometry.optimizers import differential_evolution               # noqa: E402


def run_once(problem, seed, evaluations):
    """One grid-de run. Returns (decision vector, summary dict)."""
    config = get_problem(problem)
    objective = Objective(config, MU)
    grid = GridParametrization(objective, times=(0, 2))
    lower, upper = grid.bounds()
    result = differential_evolution(grid, lower, upper, evaluations, seed=seed,
                                    target=objective.best_possible)
    x = grid.to_vector(result.x)
    value = objective(x)
    summary = {
        "problem": config.name,
        "problem_id": config.problem_id,
        "method": "grid-de",
        "seed": seed,
        "value": value,
        "best_possible": objective.best_possible,
        "sums_per_time": objective.sums_per_time(x),
        "n_evaluations": result.n_evaluations,
        "seconds": round(result.seconds, 1),
    }
    return x, summary


def main(argv=None):
    parser = argparse.ArgumentParser(description="Run the final grid-de experiments")
    parser.add_argument("--problems", nargs="+", default=["easy", "medium", "hard"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--evaluations", type=int, default=100000)
    parser.add_argument("--results-dir", default="results")
    args = parser.parse_args(argv)

    results_dir = Path(args.results_dir)
    (results_dir / "runs").mkdir(parents=True, exist_ok=True)
    (results_dir / "solutions").mkdir(parents=True, exist_ok=True)

    all_runs = []
    for problem in args.problems:
        best_x, best_summary = None, None
        for seed in args.seeds:
            x, summary = run_once(problem, seed, args.evaluations)
            print(f"{problem:6s} seed {seed}: {summary['value']:.6f} "
                  f"({summary['n_evaluations']} evaluations, {summary['seconds']} s)", flush=True)
            (results_dir / "runs" / f"{problem}_seed{seed}.json").write_text(json.dumps(summary, indent=2))
            all_runs.append(summary)
            if best_summary is None or summary["value"] < best_summary["value"]:
                best_x, best_summary = x, summary

        np.save(results_dir / "solutions" / f"{problem}_best.npy", best_x)
        (results_dir / "solutions" / f"{problem}_best.json").write_text(json.dumps(best_summary, indent=2))

    # Combine with runs already stored (e.g. from an earlier call for other problems)
    stored = [json.loads(p.read_text()) for p in sorted((results_dir / "runs").glob("*.json"))]
    best = {}
    for run in stored:
        if run["problem"] not in best or run["value"] < best[run["problem"]]["value"]:
            best[run["problem"]] = run
    overview = {"best": {name: run["value"] for name, run in best.items()}, "runs": stored}
    (results_dir / "summary.json").write_text(json.dumps(overview, indent=2))
    print("\nBest per problem:", {k: round(v, 6) for k, v in overview["best"].items()})


if __name__ == "__main__":
    main()
