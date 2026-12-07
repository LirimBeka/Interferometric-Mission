"""
Differential Evolution (DE), variant DE/rand/1/bin.

A population of candidate solutions improves over generations. For every
member ("target") of the population, a new candidate ("trial") is built:

  1. Mutation:   pick three other members a, b, c and form
                     mutant = a + F * (b - c)
                 The difference (b - c) gives a step size and direction that
                 adapts automatically to how spread out the population is.
  2. Crossover:  the trial takes each value from the mutant with probability
                 CR, otherwise from the target. At least one value always
                 comes from the mutant, so the trial is never a copy.
  3. Bounds:     a value that leaves the search box is placed at a random
                 point between the target's value and the crossed bound
                 ("bounce back"), so it stays valid and keeps some variety.
  4. Selection:  the trial replaces the target if it is at least as good
                 (lower or equal objective value).

Accepting equal values matters here: the fill factor only changes when a
satellite moves into another grid square, so many neighbouring solutions
have exactly the same score. Accepting ties lets the population keep moving
across these flat areas instead of getting stuck.
"""

import time

import numpy as np

from .result import OptimizationResult


def differential_evolution(objective, lower, upper, n_evaluations, population_size=50,
                           mutation=0.5, crossover=0.9, seed=0, initial=None, target=None):
    """
    Minimise objective(x) with x between lower and upper.

    objective       : callable returning a number (lower is better)
    lower, upper    : arrays with the bounds of every variable
    n_evaluations   : total budget of objective calls (including the first population)
    population_size : number of members, at least 4
    mutation        : F, the step factor in a + F * (b - c), usually 0.4 - 0.9
    crossover       : CR, probability of taking a value from the mutant
    seed            : seed of the random number generator
    initial         : optional array of starting members (rows); the rest is random
    target          : optional value; stop as soon as a member reaches it
                      (e.g. the best possible value of the problem)
    """
    lower = np.asarray(lower, dtype=float)
    upper = np.asarray(upper, dtype=float)
    n_vars = lower.size
    if population_size < 4:
        raise ValueError("population_size must be at least 4")
    if n_evaluations < population_size:
        raise ValueError("n_evaluations must be at least population_size")

    rng = np.random.default_rng(seed)
    start = time.perf_counter()

    # First population: given starting members (if any), then random ones
    population = rng.uniform(lower, upper, size=(population_size, n_vars))
    if initial is not None:
        initial = np.clip(np.atleast_2d(initial), lower, upper)[:population_size]
        population[:len(initial)] = initial
    values = np.array([objective(member) for member in population])
    used = population_size
    history = [values.min()]

    def reached_target():
        return target is not None and values.min() <= target

    while used + population_size <= n_evaluations and not reached_target():
        for i in range(population_size):
            # 1. Mutation with three different members, all different from i
            others = [j for j in range(population_size) if j != i]
            a, b, c = population[rng.choice(others, size=3, replace=False)]
            mutant = a + mutation * (b - c)

            # 2. Binomial crossover
            take_mutant = rng.random(n_vars) < crossover
            take_mutant[rng.integers(n_vars)] = True
            trial = np.where(take_mutant, mutant, population[i])

            # 3. Bounce back inside the bounds
            below = trial < lower
            above = trial > upper
            trial[below] = population[i][below] - rng.random(below.sum()) * (population[i][below] - lower[below])
            trial[above] = population[i][above] + rng.random(above.sum()) * (upper[above] - population[i][above])

            # 4. Selection (ties are accepted)
            trial_value = objective(trial)
            used += 1
            if trial_value <= values[i]:
                population[i] = trial
                values[i] = trial_value
            if reached_target():
                break
        history.append(values.min())

    best = int(np.argmin(values))
    return OptimizationResult(
        method="de",
        x=population[best].copy(),
        value=float(values[best]),
        n_evaluations=used,
        seconds=time.perf_counter() - start,
        history=history,
        settings={"population_size": population_size, "mutation": mutation,
                  "crossover": crossover, "seed": seed},
    )
