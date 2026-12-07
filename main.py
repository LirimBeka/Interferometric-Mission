"""
Command line for the SpOC-3 Interferometric Mission project.

Examples
--------
Score a saved solution:
    python main.py evaluate --problem easy --solution results/solutions/easy_random.npy

Run an optimiser and save the best solution:
    python main.py optimize --problem easy --method random --evaluations 20000
    python main.py optimize --problem easy --method de --evaluations 60000
    python main.py optimize --problem medium --method grid-de --evaluations 20000

Write an ESA submission file for a solution:
    python main.py submit --problem medium --solution results/solutions/medium_best.npy

Make the figures for a problem:
    python main.py plot --problem medium --solution results/solutions/medium_best.npy
"""

import argparse
import sys
from pathlib import Path

# Make the package in src/ importable without installing it
sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from interferometry.config import MU, get_problem          # noqa: E402
from interferometry.objective import Objective              # noqa: E402
from interferometry.grid_parametrization import GridParametrization  # noqa: E402
from interferometry.optimizers import (                     # noqa: E402
    random_search,
    differential_evolution,
    search_bounds,
)
from interferometry.results import save_result, load_vector  # noqa: E402
from interferometry.submission import create_submission    # noqa: E402

TIME_LABELS = ["t = 0", "t = T", "t = 2T"]


def print_report(objective, x):
    """Print the score and the fill factor of every plane at every time."""
    details = objective.details(x)
    print(f"{'':8s} {'XY':>8s} {'XZ':>8s} {'YZ':>8s} {'sum':>8s}")
    for label, factors in zip(TIME_LABELS, details):
        total = sum(factors.values())
        print(f"{label:8s} {factors['XY']:8.4f} {factors['XZ']:8.4f} {factors['YZ']:8.4f} {total:8.4f}")
    print(f"\nObjective value: {objective(x):.6f}   (best possible: {objective.best_possible:.6f})")


def command_evaluate(args):
    config = get_problem(args.problem)
    objective = Objective(config, MU)
    x = load_vector(args.solution)
    print(f"Problem: {config.name} ({config.problem_id})\n")
    print_report(objective, x)


def command_optimize(args):
    config = get_problem(args.problem)
    objective = Objective(config, MU)
    print(f"Problem: {config.name} ({config.problem_id}), method: {args.method}")

    if args.method == "random":
        result = random_search(objective, args.evaluations, seed=args.seed,
                               velocity_scale=args.velocity_scale)
    elif args.method == "de":
        lower, upper = search_bounds(config, args.velocity_scale)
        result = differential_evolution(
            objective, lower, upper, args.evaluations,
            population_size=args.population, mutation=args.mutation,
            crossover=args.crossover, seed=args.seed, target=objective.best_possible,
        )
        result.settings["velocity_scale"] = args.velocity_scale
    elif args.method == "grid-de":
        grid = GridParametrization(objective, times=(0, 2))
        lower, upper = grid.bounds()
        result = differential_evolution(
            grid, lower, upper, args.evaluations,
            population_size=args.population, mutation=args.mutation,
            crossover=args.crossover, seed=args.seed, target=objective.best_possible,
        )
        result.method = "grid-de"
        result.x = grid.to_vector(result.x)          # back to ESA's decision vector
        result.value = objective(result.x)
        result.settings["times"] = list(grid.times)
    else:
        raise ValueError(f"Unknown method: {args.method}")

    print(f"Finished: {result.n_evaluations} evaluations in {result.seconds:.1f} s\n")
    print_report(objective, result.x)
    vector_path, summary_path = save_result(result, config, args.results_dir)
    print(f"\nSaved: {vector_path} and {summary_path}")


def command_submit(args):
    config = get_problem(args.problem)
    objective = Objective(config, MU)
    x = load_vector(args.solution)
    value = objective(x)
    output = args.output or f"results/submissions/{config.problem_id}.json"
    description = args.description or f"objective value {value:.6f}"
    path = create_submission(x, config, output, name=args.name, description=description)
    print(f"Problem: {config.name} ({config.problem_id}), objective value {value:.6f}")
    print(f"Submission written to {path}")


def command_plot(args):
    # Imported here so that the other commands do not need matplotlib
    from interferometry.plotting import plot_orbit, plot_formation, convergence_runs, plot_convergence

    config = get_problem(args.problem)
    objective = Objective(config, MU)
    folder = Path(args.output_dir)
    written = [
        plot_orbit(config, MU, folder / f"{config.name}_orbit.png"),
        plot_formation(objective, load_vector(args.solution), folder / f"{config.name}_formation.png"),
    ]
    if args.convergence_evaluations > 0:
        print(f"Running the three methods with {args.convergence_evaluations} evaluations each...")
        runs = convergence_runs(objective, args.convergence_evaluations, seed=args.seed)
        title = f"Optimiser progress, {config.name} problem (seed {args.seed})"
        written.append(plot_convergence(runs, objective.best_possible, title,
                                        folder / f"{config.name}_convergence.png"))
    for path in written:
        print(f"Saved {path}")


def build_parser():
    parser = argparse.ArgumentParser(description="ESA SpOC-3 Interferometric Mission")
    commands = parser.add_subparsers(dest="command", required=True)

    evaluate = commands.add_parser("evaluate", help="score a saved solution")
    evaluate.add_argument("--problem", required=True, help="easy, medium, hard or an ESA problem id")
    evaluate.add_argument("--solution", required=True, help="path to a .npy decision vector")
    evaluate.set_defaults(func=command_evaluate)

    optimize = commands.add_parser("optimize", help="run an optimiser and save the best solution")
    optimize.add_argument("--problem", required=True, help="easy, medium, hard or an ESA problem id")
    optimize.add_argument("--method", default="grid-de", choices=["random", "de", "grid-de"])
    optimize.add_argument("--evaluations", type=int, default=10000)
    optimize.add_argument("--seed", type=int, default=0)
    optimize.add_argument("--velocity-scale", type=float, default=0.1,
                          help="search velocities in [-10, 10] times this value (default 0.1)")
    optimize.add_argument("--population", type=int, default=50, help="DE population size")
    optimize.add_argument("--mutation", type=float, default=0.5, help="DE mutation factor F")
    optimize.add_argument("--crossover", type=float, default=0.9, help="DE crossover rate CR")
    optimize.add_argument("--results-dir", default="results")
    optimize.set_defaults(func=command_optimize)

    submit = commands.add_parser("submit", help="write an ESA submission file for a solution")
    submit.add_argument("--problem", required=True, help="easy, medium, hard or an ESA problem id")
    submit.add_argument("--solution", required=True, help="path to a .npy decision vector")
    submit.add_argument("--output", default=None,
                        help="output file (default: results/submissions/<problem id>.json)")
    submit.add_argument("--name", default="", help="title shown on the platform")
    submit.add_argument("--description", default="", help="description (default: the objective value)")
    submit.set_defaults(func=command_submit)

    plot = commands.add_parser("plot", help="make the figures for a problem and a solution")
    plot.add_argument("--problem", required=True, help="easy, medium, hard or an ESA problem id")
    plot.add_argument("--solution", required=True, help="path to a .npy decision vector")
    plot.add_argument("--convergence-evaluations", type=int, default=10000,
                      help="budget per method for the progress figure (0 = skip it)")
    plot.add_argument("--seed", type=int, default=0)
    plot.add_argument("--output-dir", default="results/figures")
    plot.set_defaults(func=command_plot)

    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
