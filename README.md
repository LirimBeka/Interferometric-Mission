# Interferometric Mission (ESA SpOC-3)

University project based on Challenge 2 of ESA's Space Optimisation
Competition 2024 (SpOC-3): the *Interferometric Mission*.

A group of small satellites flies in formation around a "mothership" in the
Earth–Moon system. Together they act as one large telescope (an
interferometer). The task is to choose the starting position and velocity of
every satellite, relative to the mothership, so that the formation forms as
many different baselines (distances between satellites) as possible at three
moments: at the start, after one orbit and after two orbits.

| Problem | Mothership orbit | Satellites | Grid |
|---|---|---|---|
| Easy (`tiny-observatory-in-dro`) | Distant Retrograde Orbit | 5 | 11 × 11 |
| Medium (`large-observatory-in-dro`) | Distant Retrograde Orbit | 40 | 21 × 21 |
| Hard (`large-observatory-in-halo`) | Halo orbit | 40 | 21 × 21 |

Official challenge description: https://github.com/esa/SpOC3

## Status

Work in progress.

Done so far:
- official problem settings for the three problems
- Earth–Moon equations of motion (CR3BP) and the state transition matrix
- propagation of the mothership orbit
- motion of the satellite formation relative to the mothership
- observation grid and fill factor (ESA scoring rules)
- the official objective function
- command line, random search baseline, saving results
- differential evolution optimiser
- search in grid positions at two observation times (`grid-de`)
- final experiments and best solutions (`results/`)
- submission files in ESA's format (`results/submissions/`)
- figures: orbits, formations, optimiser progress (`results/figures/`)

## Setup

```bash
python -m venv .venv
# Windows:   .venv\Scripts\activate
# Mac/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

## Usage

Run an optimiser and save the best solution in `results/solutions/`:

```bash
python main.py optimize --problem medium --method grid-de --evaluations 20000
python main.py optimize --problem easy --method de --evaluations 60000
python main.py optimize --problem easy --method random --evaluations 20000
```

Methods:
- `grid-de` (default): differential evolution on the grid positions of the
  satellites at t = 0 and t = 2T; starting velocities are computed from them.
- `de`: differential evolution directly on ESA's decision vector.
  Velocities are searched in [-10, 10] × `--velocity-scale` (default 0.1).
- `random`: random search, used as a baseline.

## Method comparison

20,000 evaluations, seed 0 (lower is better):

| Problem | random | de | grid-de | best possible |
|---|---|---|---|---|
| easy | -0.0476 | -0.1383 | **-0.1429** (after 2,717 evaluations) | -0.1429 |
| medium | -0.0375 | -0.0970 | **-0.8049** | -2.7858 |
| hard | -0.0232 | -0.0375 | **-0.8560** | -2.7858 |

Choice of the two fixed times for `grid-de` (20,000 evaluations, seed 0):

| Fixed times | medium | hard |
|---|---|---|
| t = 0 and T | -0.3242 | -0.3171 |
| t = 0 and 2T | -0.8049 | **-0.8560** |
| t = T and 2T | **-0.8786** | -0.4634 |

t = 0 and 2T is used because it works well on both problems.

Score a saved solution:

```bash
python main.py evaluate --problem easy --solution results/solutions/easy_random.npy
```

`--problem` accepts `easy`, `medium`, `hard` or the official ESA problem id.

## Final results

`grid-de`, 100,000 evaluations per run, seeds 0, 1 and 2
(`python run_experiments.py`, about 5 minutes per problem on a laptop):

| Problem | seed 0 | seed 1 | seed 2 | best | best possible |
|---|---|---|---|---|---|
| easy | -0.142857 | -0.142857 | -0.142857 | **-0.142857** | -0.142857 |
| medium | -1.308150 | -1.273647 | -1.330756 | **-1.330756** | -2.785842 |
| hard | -0.988102 | -0.990482 | -1.029744 | **-1.029744** | -2.785842 |

- easy reaches the best possible score in every run (after 1,135 to 2,717 evaluations).
- medium and hard are still improving at the end of the budget: with 300,000
  evaluations (seed 2) medium reaches -1.573468 and hard -1.102320.
- hard is the most difficult problem: the halo orbit is unstable, and the
  weakest plane is usually XZ at t = T.

The best decision vectors are in `results/solutions/<problem>_best.npy`;
`results/summary.json` lists every run. Check a solution with:

```bash
python main.py evaluate --problem medium --solution results/solutions/medium_best.npy
```

## Figures

```bash
python main.py plot --problem medium --solution results/solutions/medium_best.npy
```

writes three figures to `results/figures/`:
- `<problem>_orbit.png`: the mothership orbit over one period
- `<problem>_formation.png`: occupied grid squares at t = 0, T and 2T on the
  XY, XZ and YZ planes, with the fill factor of every panel
- `<problem>_convergence.png`: best value against evaluations for random
  search, DE and grid-de (same budget, `--convergence-evaluations`, default 10,000)

The committed figures were made with `--convergence-evaluations 20000`.

## Submitting to ESA's Optimize platform

Write a submission file for a solution:

```bash
python main.py submit --problem medium --solution results/solutions/medium_best.npy
```

The file is saved as `results/submissions/<problem id>.json` and can be
uploaded at https://optimize.esa.int/submit. Submissions for the best
solutions of all three problems are already in `results/submissions/`.

## Running the tests

```bash
python -m pytest
```
