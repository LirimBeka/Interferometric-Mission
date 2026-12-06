"""
Conversion between ESA's decision vector and a table of satellite states.

ESA's decision vector groups the values by variable, not by satellite:

    x = [dx_1..dx_N, dy_1..dy_N, dz_1..dz_N, dvx_1..dvx_N, dvy_1..dvy_N, dvz_1..dvz_N]

For the calculations it is easier to have one row per satellite:

    states[i] = [dx_i, dy_i, dz_i, dvx_i, dvy_i, dvz_i]

All values are relative to the mothership.
"""

import numpy as np


def decode(x, n_sats):
    """
    Turn a decision vector into an (n_sats, 6) array of relative states.

    x is split into 6 blocks of length n_sats (one block per variable).
    reshape(6, n_sats) puts each block in its own row; transposing (.T)
    then gives one row per satellite.
    """
    x = np.asarray(x, dtype=float)
    if x.ndim != 1 or x.size != 6 * n_sats:
        raise ValueError(f"Decision vector must have length {6 * n_sats}, got shape {x.shape}")
    return x.reshape(6, n_sats).T


def encode(states):
    """
    Turn an (n_sats, 6) array of relative states back into a decision vector.
    This is the exact inverse of decode().
    """
    states = np.asarray(states, dtype=float)
    if states.ndim != 2 or states.shape[1] != 6:
        raise ValueError(f"States must have shape (n_sats, 6), got {states.shape}")
    return states.T.ravel()
