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

## Setup

```bash
python -m venv .venv
# Windows:   .venv\Scripts\activate
# Mac/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

## Running the tests

```bash
python -m pytest
```
