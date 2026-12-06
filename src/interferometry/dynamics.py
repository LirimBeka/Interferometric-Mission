"""
Equations of motion of the Circular Restricted Three-Body Problem (CR3BP)
for the Earth-Moon system, and the equations of the State Transition Matrix.

Frame and units
---------------
The frame rotates with the Earth and the Moon, so both stay fixed on the x-axis:
    Earth at (-mu, 0, 0)        Moon at (1 - mu, 0, 0)
The origin is the Earth-Moon centre of mass. Distances are in Earth-Moon
distances and time is scaled so that one rotation of the frame takes 2*pi.

A state is a vector of 6 numbers: [x, y, z, vx, vy, vz].
"""

import numpy as np


def _distances(position, mu):
    """Distances r1 (to the Earth) and r2 (to the Moon) from a position [x, y, z]."""
    x, y, z = position
    r1 = np.sqrt((x + mu) ** 2 + y ** 2 + z ** 2)
    r2 = np.sqrt((x - 1 + mu) ** 2 + y ** 2 + z ** 2)
    return r1, r2


def equations_of_motion(t, state, mu):
    """
    Time derivative of a state in the CR3BP.

    Returns [vx, vy, vz, ax, ay, az]. The accelerations contain:
      - gravity of the Earth and of the Moon
      - the Coriolis terms (2*vy and -2*vx), because the frame rotates
      - the centrifugal terms (x and y), because the frame rotates

    The argument t is not used (the equations do not depend on time), but
    numerical integrators such as scipy's solve_ivp always pass it.
    """
    x, y, z, vx, vy, vz = state
    r1, r2 = _distances((x, y, z), mu)
    r1_3 = r1 ** 3
    r2_3 = r2 ** 3

    ax = 2 * vy + x - (1 - mu) * (x + mu) / r1_3 - mu * (x - 1 + mu) / r2_3
    ay = -2 * vx + y - (1 - mu) * y / r1_3 - mu * y / r2_3
    az = -(1 - mu) * z / r1_3 - mu * z / r2_3

    return np.array([vx, vy, vz, ax, ay, az])


def jacobian(state, mu):
    """
    6x6 Jacobian matrix A = d(derivative)/d(state) at a given state.

    It tells how the derivative changes when the state changes a little.
    Its structure is:

        A = | 0     I     |      0 = 3x3 zeros, I = 3x3 identity
            | U_rr  Omega |      U_rr  = second derivatives of the potential
                                 Omega = Coriolis part (constant)
    """
    x, y, z = state[:3]
    r1, r2 = _distances((x, y, z), mu)

    # Position relative to the Earth (d1) and to the Moon (d2)
    d1 = np.array([x + mu, y, z])
    d2 = np.array([x - 1 + mu, y, z])

    # Second derivatives of the gravity terms:
    # d/dr ( -m * d / |d|^3 ) = m * (3 d d^T / |d|^5 - I / |d|^3)
    identity = np.eye(3)
    gravity_earth = (1 - mu) * (3 * np.outer(d1, d1) / r1 ** 5 - identity / r1 ** 3)
    gravity_moon = mu * (3 * np.outer(d2, d2) / r2 ** 5 - identity / r2 ** 3)

    # Centrifugal part: x and y appear directly in ax and ay
    centrifugal = np.diag([1.0, 1.0, 0.0])

    u_rr = centrifugal + gravity_earth + gravity_moon

    # Coriolis part: ax depends on +2*vy, ay depends on -2*vx
    omega = np.array([[0.0, 2.0, 0.0],
                      [-2.0, 0.0, 0.0],
                      [0.0, 0.0, 0.0]])

    a = np.zeros((6, 6))
    a[:3, 3:] = identity
    a[3:, :3] = u_rr
    a[3:, 3:] = omega
    return a


def state_and_stm_equations(t, y, mu):
    """
    Derivative of the state together with the State Transition Matrix (STM).

    y has 42 numbers: the 6 state values followed by the 36 values of the
    6x6 STM (row by row). The STM, called Phi, describes how a small change
    in the starting state grows over time:

        small change at time t  =  Phi(t) @ small change at time 0

    It starts as the identity matrix and changes as  dPhi/dt = A @ Phi,
    where A is the Jacobian at the current state.
    """
    state = y[:6]
    phi = y[6:].reshape(6, 6)

    d_state = equations_of_motion(t, state, mu)
    d_phi = jacobian(state, mu) @ phi

    return np.concatenate([d_state, d_phi.ravel()])


def jacobi_constant(state, mu):
    """
    Jacobi constant C = 2*U - v^2, with U = (x^2 + y^2)/2 + (1-mu)/r1 + mu/r2.

    In the CR3BP this value never changes along a trajectory (it plays the
    role of energy), so it is a good check for the equations and for the
    accuracy of the numerical integration.
    """
    x, y, z, vx, vy, vz = state
    r1, r2 = _distances((x, y, z), mu)
    potential = 0.5 * (x ** 2 + y ** 2) + (1 - mu) / r1 + mu / r2
    return 2 * potential - (vx ** 2 + vy ** 2 + vz ** 2)
