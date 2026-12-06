"""
interferometry: tools to model, score and optimise the satellite formation
of the ESA SpOC-3 Interferometric Mission.

Modules:
    config      problem settings for the easy, medium and hard problems
    encoding    conversion between ESA's decision vector and satellite states
    dynamics    Earth-Moon equations of motion, Jacobian, state transition matrix
    orbit       propagation of the mothership orbit
    formation   motion of the satellites relative to the mothership
    grid        grid projection and fill factor
    objective   the official ESA objective function
"""

__version__ = "0.1.0"
