# Interferometric Mission (ESA SpOC-3)

University project based on Challenge 2 of ESA's Space Optimisation
Competition 2024 (SpOC-3): the *Interferometric Mission*.

A group of small satellites flies in formation around a "mothership" in the
Earth–Moon system. Together they act as one large telescope (an
interferometer). The task is to choose the starting position and velocity of
every satellite, relative to the mothership, so that the formation forms as
many different baselines (difference vectors between satellites) as possible
at three moments: at the start, after one orbit and after two orbits.

Official challenge description: https://github.com/esa/SpOC3

## Results

| Problem | ESA problem id | Satellites | Grid | Our best | Best possible |
|---|---|---|---|---|---|
| Easy | `tiny-observatory-in-dro` | 5 | 11 × 11 | **-0.142857** | -0.142857 |
| Medium | `large-observatory-in-dro` | 40 | 21 × 21 | **-1.330756** | -2.785842 |
| Hard | `large-observatory-in-halo` | 40 | 21 × 21 | **-1.029744** | -2.785842 |

Lower is better. The easy problem is solved to the theoretical optimum: the
five satellites form a perfect Golomb pattern on all three planes at all three
observation times. The best solutions are in `results/solutions/` and as
ready-to-upload ESA submission files in `results/submissions/`.

## Contents

1. [The problem](#the-problem)
2. [Method](#method)
3. [Design decisions](#design-decisions)
4. [Experiments](#experiments)
5. [Limitations and possible improvements](#limitations-and-possible-improvements)
6. [Project structure](#project-structure)
7. [Installation and usage](#installation-and-usage)
8. [Tests](#tests)

## The problem

**Mothership.** The mothership follows a periodic orbit in the Circular
Restricted Three-Body Problem (CR3BP) of the Earth–Moon system: a Distant
Retrograde Orbit (DRO, period 2.6905) for the easy and medium problems, and a
halo orbit (period 2.3835) for the hard problem. Units are nondimensional:
length 1 is the Earth–Moon distance, and one revolution of the Moon takes 2π.

**Decision vector.** For N satellites, ESA's decision vector holds the
relative positions and velocities at t = 0, grouped by variable:

    x = [dx_1..dx_N, dy_1..dy_N, dz_1..dz_N, dvx_1..dvx_N, dvy_1..dvy_N, dvz_1..dvz_N]

Positions lie in [-1, 1] (the edges of the observation grid) and velocities in
[-10, 10]. The physical offsets are these values times 10⁻⁴.

**Scoring.** At t = 0, T and 2T (T = period):
1. positions are divided by 1.23 at t = T and 2T (the grid is relaxed);
2. satellites outside the box (-1, 1) in any coordinate are dropped;
3. the others are placed in grid squares and projected onto the XY, XZ and
   YZ planes (satellites in the same square count once);
4. on each plane the fill factor is the number of unique difference vectors
   between occupied squares (including the zero vector), divided by
   (2·grid − 1)².

With S_i the sum of the three plane fill factors at time i, the objective is

    f = −min(S_1, S_2, S_3)

so a formation is only as good as its worst moment. ESA's README writes "max"
in this formula, but ESA's evaluation code uses the minimum, and the code is
what scores submissions.

**Best possible value.** With N satellites there are at most 1 + N(N−1)
unique differences (zero plus every ordered pair). For the easy problem this
gives 21 of 21² = 441 possible ones, so at most 3 · 21/441 = 0.142857 over
three planes. Reaching it requires a Golomb pattern: no difference may occur
twice. For 40 satellites the bound is 3 · 1561/1681 = 2.785842, which is
probably not reachable on a 21 × 21 grid.

## Method

```
decision vector x
  → relative states of the satellites            (encoding.py)
  → mothership orbit + state transition matrix   (dynamics.py, orbit.py)
  → satellite positions at t = 0, T, 2T          (formation.py)
  → grid squares, planes, fill factors           (grid.py)
  → f = −min over times of the sum over planes   (objective.py)
  → optimisation                                 (optimizers/, grid_parametrization.py)
```

**Dynamics.** `dynamics.py` contains the CR3BP equations of motion in the
rotating frame (gravity of Earth and Moon, centrifugal and Coriolis terms),
their 6 × 6 Jacobian A, and the equation of the State Transition Matrix (STM)
Φ: dΦ/dt = A·Φ, Φ(0) = I.

**Mothership orbit.** `orbit.py` integrates the mothership state together
with Φ (42 values) with SciPy's DOP853 method at tolerance 10⁻¹². After one
period both orbits return to their start to within about 10⁻¹².

**Formation.** The satellites are 10⁻⁴ Earth–Moon distances from the
mothership, so their relative motion is linear:

    offset(t) = Φ(t) · offset(0)

One orbit integration gives Φ(T) and Φ(2T) for all satellites; after that,
one evaluation of the objective takes about 0.3–0.5 ms.

**Grid and objective.** `grid.py` follows ESA's rules exactly, including the
cell formula `int(p · grid/2 + grid//2)`. ESA counts unique differences as the
non-zero entries of a 2D autocorrelation; we count the unique differences
directly with whole numbers, which gives the same result without rounding.

**Optimisers.**
- `random`: random search, used as a baseline.
- `de`: our own differential evolution (DE/rand/1/bin, F = 0.5, CR = 0.9,
  population 50) on ESA's decision vector.
- `grid-de` (default): the same differential evolution, but searching in
  grid positions instead of positions and velocities (see below).

**Grid-position search (`grid_parametrization.py`).** The score depends only
on where the satellites are on the grid at 0, T and 2T. Because the motion is
linear, a satellite's grid positions at two observation times are an
invertible linear function L of its 6 starting values. The optimiser
therefore chooses the grid positions at t = 0 and t = 2T directly (6 values
per satellite, all in [-1, 1]), and the starting position and velocity are
computed with L⁻¹. Those satellites are on the grid at two of the three times
by construction. Candidates whose computed velocities exceed ±10 receive a
positive value equal to the size of the violation, so they are always worse
than any valid formation and the search is guided back to valid velocities.

## Design decisions

| Decision | Reason |
|---|---|
| Use the STM (linear) model for the satellites | It is the model ESA's scoring uses. Compared with a full nonlinear simulation, it differs by less than 0.01 grid units for satellites that stay on the grid; the difference grows with the square of the offset (measured ratio 4.00 when halving all offsets). |
| Reproduce ESA's cell formula, including its quirks | `int()` truncates towards zero, so cell 0 is 1.5 cells wide, the last cell half a cell, and the mothership sits on a cell corner. Copying this keeps our scores identical to ESA's. |
| Minimise and accept equal values in DE | The objective is flat over large areas (it only changes when a satellite changes square). Accepting ties lets the population move across flat areas. |
| "Bounce back" at the bounds | A value that leaves the box is placed between the parent value and the bound, so solutions stay valid without piling up on the edge. |
| Search in grid positions | Only about 35 % of satellites from random decision vectors stay on the grid at all three times; in grid positions every candidate is on the grid at two of the three times. |
| Fix t = 0 and t = 2T in `grid-de` | Chosen by measurement (table below). |
| Not "returning" satellites | Making each satellite come back to its starting point after every period is only possible along one direction (the mothership's direction of motion), which would put all satellites on one line. |
| Search velocities in [-1, 1] in `de` | Velocities near ±10 move satellites off the grid within one period; [-1, 1] (velocity scale 0.1) gave the best `de` results. |

## Experiments

### Comparison of the methods

20,000 evaluations, seed 0:

| Problem | random | de | grid-de | best possible |
|---|---|---|---|---|
| easy | -0.0476 | -0.1383 | **-0.1429** (after 2,717 evaluations) | -0.1429 |
| medium | -0.0375 | -0.0970 | **-0.8049** | -2.7858 |
| hard | -0.0232 | -0.0375 | **-0.8560** | -2.7858 |

![Optimiser progress on the medium problem](results/figures/medium_convergence.png)

### Choice of the two fixed times in grid-de

20,000 evaluations, seed 0:

| Fixed times | medium | hard |
|---|---|---|
| t = 0 and T | -0.3242 | -0.3171 |
| t = 0 and 2T | -0.8049 | **-0.8560** |
| t = T and 2T | **-0.8786** | -0.4634 |

t = 0 and 2T is used because it works well on both problems.

### Final runs

`grid-de`, 100,000 evaluations per run (`python run_experiments.py`):

| Problem | seed 0 | seed 1 | seed 2 | best |
|---|---|---|---|---|
| easy | -0.142857 | -0.142857 | -0.142857 | **-0.142857** |
| medium | -1.308150 | -1.273647 | -1.330756 | **-1.330756** |
| hard | -0.988102 | -0.990482 | -1.029744 | **-1.029744** |

- Every easy run reaches the optimum, after 1,135 to 2,717 evaluations.
- The three times of the best medium solution are nearly balanced
  (S = 1.331, 1.440, 1.333).
- On the hard problem the weakest panel is the XZ plane at t = T (0.146).
- With 300,000 evaluations (seed 2), medium reaches -1.573468 and hard
  -1.102320, so both are still improving at the end of the budget.

![Best easy formation at the three observation times](results/figures/easy_formation.png)

### Stability of the two orbits

The eigenvalues of Φ(T) explain why the hard problem is harder. For the DRO
all eigenvalues have size 1 (stable: small offsets do not grow). For the halo
orbit one eigenvalue is 1.19, so offsets in that direction grow by 19 % per
period.

![Halo orbit of the hard problem](results/figures/hard_orbit.png)

## Limitations and possible improvements

- **Medium and hard are not converged.** Longer runs still improve the score
  (see above). Larger budgets, restarts from the best solution, or
  self-adapting DE settings (e.g. SHADE) are natural next steps.
- **No local search.** Moving one satellite at a time to a better grid square
  would fit the discrete nature of the score well and could refine the DE
  results.
- **The weakest time is not targeted.** `grid-de` fixes two times; the third
  (t = T) is often the weakest. Alternating which two times are fixed during
  the search may help.
- **The choice of fixed times is empirical.** We measured that t = 0 and 2T
  works best but have no full explanation for it.
- **Not checked against ESA's own code end to end.** ESA's evaluation code
  needs the `heyoka` library (version 3.2.0 according to ESA). Our physics is
  checked against finite differences and full simulations, and our fill
  factor against an independent implementation of ESA's autocorrelation
  method on 200 random formations. Uploading the submission files to
  https://optimize.esa.int would give ESA's own score as a final check.
- **Results may differ slightly between machines.** Tiny floating-point
  differences can move a satellite into a neighbouring square and change the
  path of the optimiser. The committed `.npy` files are the reference.

## Project structure

```
interferometric-mission/
├── main.py                     command line: optimize, evaluate, submit, plot
├── run_experiments.py          final experiments (several seeds per problem)
├── requirements.txt
├── src/interferometry/
│   ├── config.py               official problem settings
│   ├── encoding.py             decision vector <-> satellite states
│   ├── dynamics.py             CR3BP equations, Jacobian, STM equation
│   ├── orbit.py                mothership orbit with STM
│   ├── formation.py            satellite positions at t = 0, T, 2T
│   ├── grid.py                 grid squares, planes, fill factor
│   ├── objective.py            official objective function
│   ├── grid_parametrization.py search in grid positions
│   ├── optimizers/             random search, differential evolution
│   ├── results.py              saving and loading solutions
│   ├── submission.py           ESA submission files
│   └── plotting.py             figures
├── tests/                      106 tests (pytest)
└── results/
    ├── runs/                   summary of every final run
    ├── solutions/              best decision vector per problem
    ├── submissions/            ESA submission files
    ├── figures/                orbits, formations, optimiser progress
    └── summary.json
```

## Installation and usage

Python 3.10 or newer (tested with Python 3.13).

```bash
python -m venv .venv
# Windows:   .venv\Scripts\activate
# Mac/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

`--problem` accepts `easy`, `medium`, `hard` or the official ESA problem id.

**Optimise** (saves to `results/solutions/<problem>_<method>.npy` and `.json`):

```bash
python main.py optimize --problem medium --method grid-de --evaluations 20000
python main.py optimize --problem easy --method de --evaluations 60000
python main.py optimize --problem easy --method random --evaluations 20000
```

Options: `--seed`, `--population`, `--mutation`, `--crossover`, and for
`de` and `random` `--velocity-scale` (velocities searched in
[-10, 10] × this value, default 0.1).

**Evaluate** a saved solution (fill factor of every plane at every time):

```bash
python main.py evaluate --problem medium --solution results/solutions/medium_best.npy
```

**Reproduce the final results** (about 5 minutes per problem):

```bash
python run_experiments.py --problems easy medium hard --seeds 0 1 2 --evaluations 100000
```

**Submission file** for ESA's Optimize platform
(saved as `results/submissions/<problem id>.json`, upload at
https://optimize.esa.int/submit):

```bash
python main.py submit --problem medium --solution results/solutions/medium_best.npy
```

**Figures** (saved in `results/figures/`; the committed figures used
`--convergence-evaluations 20000`):

```bash
python main.py plot --problem medium --solution results/solutions/medium_best.npy
```

## Tests

```bash
python -m pytest
```

The 106 tests check, among other things:
- the problem settings against ESA's official values;
- the Jacobian and the STM against finite differences, the Jacobi constant
  along the DRO, det Φ = 1, and that both orbits are periodic;
- the STM model against a full nonlinear simulation of every satellite;
- the fill factor on hand-checked examples, on a perfect Golomb formation
  (21/441), and against an independent implementation of ESA's
  autocorrelation method;
- the objective (worst time, inflation only at T and 2T, limits);
- the optimisers (simple test functions, bounds, budget, reproducibility,
  better than random search);
- the grid-position search (satellites land exactly on the chosen squares);
- submission files (ESA format, exact storage of the vector, invalid
  vectors rejected) and the command line.
