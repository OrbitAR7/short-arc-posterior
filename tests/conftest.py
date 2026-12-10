"""Shared test orbits and helpers. Units: km, s, rad."""

import numpy as np
import pytest

from short_arc_posterior.constants import MU_EARTH, R_EARTH
from short_arc_posterior.coordinates import keplerian_to_cartesian

DEG = np.pi / 180.0

#: Classical elements (a km, e, i, raan, argp, M) of the reference orbits used across the tests.
ORBITS = {
    "leo": (R_EARTH + 550.0, 0.001, 53.0 * DEG, 40.0 * DEG, 10.0 * DEG, 25.0 * DEG),
    "gto": (24_400.0, 0.73, 27.0 * DEG, 100.0 * DEG, 180.0 * DEG, 60.0 * DEG),
    "geo": (42_164.0, 0.0002, 0.05 * DEG, 75.0 * DEG, 30.0 * DEG, 200.0 * DEG),
    "polar": (R_EARTH + 800.0, 0.02, 89.9 * DEG, 250.0 * DEG, 300.0 * DEG, 5.0 * DEG),
    "retro": (R_EARTH + 1200.0, 0.1, 120.0 * DEG, 10.0 * DEG, 70.0 * DEG, 330.0 * DEG),
}


def state(name):
    """Position and velocity of a named reference orbit."""
    return keplerian_to_cartesian(*ORBITS[name])


def period(name):
    a = ORBITS[name][0]
    return 2.0 * np.pi * np.sqrt(a ** 3 / MU_EARTH)


def hyperbolic_state():
    """A hyperbolic flyby with e = 1.5 and perigee radius 9000 km."""
    rp, e = 9000.0, 1.5
    vp = np.sqrt(MU_EARTH * (1.0 + e) / rp)
    return np.array([rp, 0.0, 0.0]), np.array([0.0, vp * np.cos(0.5), vp * np.sin(0.5)])


def central_difference(fun, x, steps):
    """Jacobian of fun at x by central differences with per-component steps."""
    x = np.asarray(x, dtype=float)
    cols = []
    for j, h in enumerate(steps):
        xp = x.copy()
        xm = x.copy()
        xp[j] += h
        xm[j] -= h
        cols.append((np.asarray(fun(xp)) - np.asarray(fun(xm))) / (2.0 * h))
    return np.stack(cols, axis=-1)


@pytest.fixture
def rng():
    return np.random.default_rng(20261210)
