"""Two-body plus J2 propagation and its variational equations."""

import numpy as np
import pytest

from short_arc_posterior import j2, kepler
from short_arc_posterior.constants import J2_EARTH, MU_EARTH, R_EARTH

from conftest import central_difference, period, state


def potential(r):
    """Point mass plus J2 potential, km^2/s^2 (acceleration = -grad)."""
    rn = np.linalg.norm(r)
    return -MU_EARTH / rn + MU_EARTH * J2_EARTH * R_EARTH ** 2 / (2 * rn ** 3) * (3 * r[2] ** 2 / rn ** 2 - 1)


def test_acceleration_is_minus_gradient_of_potential():
    # Independent check of the J2 acceleration formula against the potential it comes from.
    for name in ("leo", "gto", "polar"):
        r, _ = state(name)
        grad = central_difference(lambda x: np.array([potential(x)]), r, np.full(3, 1e-3))[0]
        assert np.allclose(j2.acceleration(r), -grad, rtol=1e-8, atol=0)


def test_gradient_matches_finite_differences():
    for name in ("leo", "gto", "polar", "retro"):
        r, _ = state(name)
        num = central_difference(j2.acceleration, r, np.full(3, 1e-3))
        ana = j2.acceleration_gradient(r)
        assert np.max(np.abs(ana - num)) <= 1e-7 * np.max(np.abs(ana))


def test_zero_j2_reduces_to_kepler():
    r0, v0 = state("gto")
    ts = np.array([600.0, 0.5 * period("gto"), 1.2 * period("gto")])
    r, v = j2.propagate(r0, v0, ts, j2=0.0)
    rk, vk = kepler.propagate(r0, v0, ts)
    assert np.max(np.linalg.norm(r - rk, axis=1) / np.linalg.norm(rk, axis=1)) < 1e-9


def test_energy_and_polar_angular_momentum_are_conserved():
    r0, v0 = state("leo")
    ts = np.linspace(0, 86_400.0, 13)
    r, v = j2.propagate(r0, v0, ts)
    energy = np.array([0.5 * vi @ vi + potential(ri) for ri, vi in zip(r, v)])
    assert np.max(np.abs(energy / energy[0] - 1)) < 1e-10
    hz = np.cross(r, v)[:, 2]
    assert np.max(np.abs(hz / hz[0] - 1)) < 1e-10
    # J2 does change the orbit: the node regresses, so h is not conserved in direction
    h = np.cross(r, v)
    assert np.linalg.norm(h[-1] / np.linalg.norm(h[-1]) - h[0] / np.linalg.norm(h[0])) > 1e-3


def test_stm_matches_finite_differences_and_is_symplectic():
    # Finite differences of an integrated trajectory carry integrator noise (rtol 1e-12)
    # divided by the step, so this check uses larger steps and a 1e-6 tolerance.
    r0, v0 = state("leo")
    ts = np.array([-1500.0, -300.0])
    x0 = np.concatenate([r0, v0])
    _, _, phi = j2.propagate(r0, v0, ts, stm=True)
    steps = np.concatenate([np.full(3, 1e-2), np.full(3, 1e-5)])
    num = central_difference(lambda x: np.hstack(j2.propagate(x[:3], x[3:], ts)), x0, steps)
    jm = np.block([[np.zeros((3, 3)), np.eye(3)], [-np.eye(3), np.zeros((3, 3))]])
    for k in range(ts.size):
        assert np.max(np.abs(phi[k] - num[k])) <= 1e-6 * np.max(np.abs(phi[k]))
        assert np.max(np.abs(phi[k].T @ jm @ phi[k] - jm)) < 1e-9 * np.max(np.abs(phi[k])) ** 2


def test_unsorted_times_and_mixed_signs():
    r0, v0 = state("geo")
    ts = np.array([3000.0, 100.0, 0.0, 9000.0])
    r, _ = j2.propagate(r0, v0, ts)
    for k, t in enumerate(ts):
        rs, _ = j2.propagate(r0, v0, [t])
        assert np.allclose(r[k], rs[0], rtol=1e-11, atol=1e-9)
    with pytest.raises(ValueError):
        j2.propagate(r0, v0, [-10.0, 10.0])
