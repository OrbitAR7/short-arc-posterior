"""Universal-variable Kepler propagation and its analytic state transition matrix."""

import numpy as np
import pytest
from scipy.integrate import solve_ivp

from short_arc_posterior.constants import MU_EARTH
from short_arc_posterior.kepler import KeplerError, propagate, stumpff

from conftest import central_difference, hyperbolic_state, period, state

J = np.block([[np.zeros((3, 3)), np.eye(3)], [-np.eye(3), np.zeros((3, 3))]])


def reference(r0, v0, ts):
    """DOP853 at rtol 1e-13: three orders tighter than the 1e-10 comparison it is used for."""
    def rhs(_t, y):
        return np.concatenate([y[3:], -MU_EARTH * y[:3] / np.linalg.norm(y[:3]) ** 3])
    span = ts[np.argmax(np.abs(ts))]
    order = np.argsort(np.abs(ts))
    sol = solve_ivp(rhs, (0.0, span), np.concatenate([r0, v0]), t_eval=ts[order], method="DOP853",
                    rtol=1e-13, atol=1e-13)
    out = np.empty((ts.size, 6))
    out[order] = sol.y.T
    return out


CASES = ["leo", "gto", "geo", "hyperbolic"]


def case_state(name):
    if name == "hyperbolic":
        return hyperbolic_state(), 20_000.0
    return state(name), period(name)


@pytest.mark.parametrize("name", CASES)
@pytest.mark.parametrize("sign", [1.0, -1.0])
def test_matches_numerical_integration(name, sign):
    # Brief: Kepler propagation matches a high-precision integration to 1e-10 relative.
    (r0, v0), p = case_state(name)
    ts = sign * np.array([0.013, 0.25, 0.5, 0.77, 1.0, 1.6]) * p
    r, v = propagate(r0, v0, ts)
    ref = reference(r0, v0, ts)
    rel = np.linalg.norm(r - ref[:, :3], axis=1) / np.linalg.norm(ref[:, :3], axis=1)
    assert np.max(rel) < 1e-10


def test_near_parabolic_conserves_integrals_and_composes():
    # At e = 0.99 the integrator, not the Kepler solution, limits a direct comparison
    # (DOP853 drifts in energy by ~6e-12 per period). Check exact properties instead.
    rp, e = 1000.0 + 6378.137, 0.99
    vp = np.sqrt(MU_EARTH * (1 + e) / rp)
    r0, v0 = np.array([rp, 0, 0.0]), np.array([0, vp * np.cos(0.4), vp * np.sin(0.4)])
    a = rp / (1 - e)
    ts = np.linspace(-1.3, 2.1, 35) * 2 * np.pi * np.sqrt(a ** 3 / MU_EARTH)
    r, v = propagate(r0, v0, ts)
    energy = np.sum(v * v, 1) / 2 - MU_EARTH / np.linalg.norm(r, axis=1)
    e0 = v0 @ v0 / 2 - MU_EARTH / rp
    assert np.max(np.abs(energy / e0 - 1)) < 1e-12
    h = np.cross(r, v)
    assert np.max(np.linalg.norm(h - np.cross(r0, v0), axis=1)) < 1e-12 * np.linalg.norm(np.cross(r0, v0))
    # propagating in two legs equals one leg
    for t in ts[::5]:
        r1, v1 = propagate(r0, v0, 0.37 * t)
        r2, _ = propagate(r1[0], v1[0], 0.63 * t)
        rd, _ = propagate(r0, v0, t)
        assert np.linalg.norm(r2 - rd) < 1e-11 * np.linalg.norm(rd)


def test_zero_time_is_identity():
    r0, v0 = state("gto")
    r, v, phi = propagate(r0, v0, [0.0], stm=True)
    assert np.array_equal(r[0], r0) and np.array_equal(v[0], v0)
    assert np.allclose(phi[0], np.eye(6), atol=1e-15)


@pytest.mark.parametrize("name", CASES)
def test_stm_matches_finite_differences(name):
    # Brief: partials match finite differences to 1e-7 (relative to the largest entry).
    (r0, v0), p = case_state(name)
    ts = np.array([-0.3, 0.05, 0.4, 1.3]) * p
    x0 = np.concatenate([r0, v0])
    _, _, phi = propagate(r0, v0, ts, stm=True)
    # Relative step 1e-5: truncation error scales as step^2 and is ~4e-9 here; at 1e-4 it is ~4e-7
    # over 1.3 periods, which would test the difference formula rather than the STM.
    steps = np.concatenate([np.full(3, 1e-5 * np.linalg.norm(r0)), np.full(3, 1e-5 * np.linalg.norm(v0))])

    def f(x):
        r, v = propagate(x[:3], x[3:], ts)
        return np.hstack([r, v])

    numeric = central_difference(f, x0, steps)
    for k in range(ts.size):
        assert np.max(np.abs(phi[k] - numeric[k])) <= 1e-7 * np.max(np.abs(phi[k]))


@pytest.mark.parametrize("name", ["leo", "gto", "geo"])
def test_stm_matches_variational_equations(name):
    from short_arc_posterior import j2
    (r0, v0), p = case_state(name)
    ts = np.array([0.2, 0.9, 1.4]) * p
    _, _, phi = propagate(r0, v0, ts, stm=True)
    _, _, phi_num = j2.propagate(r0, v0, ts, j2=0.0, stm=True)
    for k in range(ts.size):
        assert np.max(np.abs(phi[k] - phi_num[k])) <= 1e-8 * np.max(np.abs(phi[k]))


@pytest.mark.parametrize("name", CASES)
def test_stm_is_symplectic_and_composes(name):
    (r0, v0), p = case_state(name)
    t = 0.83 * p
    _, _, phi = propagate(r0, v0, [t], stm=True)
    phi = phi[0]
    scale = np.max(np.abs(phi)) ** 2
    assert np.max(np.abs(phi.T @ J @ phi - J)) < 1e-14 * scale
    assert abs(np.linalg.det(phi) - 1.0) < 1e-10
    r1, v1, p1 = propagate(r0, v0, [0.3 * t], stm=True)
    _, _, p2 = propagate(r1[0], v1[0], [0.7 * t], stm=True)
    assert np.max(np.abs(p2[0] @ p1[0] - phi)) < 1e-12 * np.max(np.abs(phi))


def test_stumpff_series_joins_closed_form():
    # The series is used for |psi| < 1; values and derivatives must agree across the switch.
    for edge in (1.0, -1.0):
        below = stumpff(np.array([edge * (1 - 1e-13)]))
        above = stumpff(np.array([edge * (1 + 1e-13)]))
        for b, a in zip(below, above):
            assert abs(b[0] - a[0]) < 1e-13 * max(1.0, abs(a[0]))
    psi = np.array([-30.0, -2.0, -0.5, 0.0, 1e-6, 0.3, 2.0, 50.0, 400.0])
    c2, c3, dc2, dc3 = stumpff(psi)
    h = 1e-6
    p2, p3, _, _ = stumpff(psi + h)
    m2, m3, _, _ = stumpff(psi - h)
    assert np.allclose(dc2, (p2 - m2) / (2 * h), rtol=1e-6, atol=1e-12)
    assert np.allclose(dc3, (p3 - m3) / (2 * h), rtol=1e-6, atol=1e-12)
    assert np.isclose(c2[3], 0.5) and np.isclose(c3[3], 1 / 6)


def test_rectilinear_orbit_is_rejected():
    with pytest.raises(KeplerError):
        propagate(np.array([7000.0, 0, 0]), np.array([1.0, 0, 0]), [100.0])


def test_batch_of_states_matches_one_at_a_time():
    names = ["leo", "gto", "geo"]
    r0 = np.array([state(n)[0] for n in names] + [hyperbolic_state()[0]])
    v0 = np.array([state(n)[1] for n in names] + [hyperbolic_state()[1]])
    ts = np.array([-5000.0, 0.0, 120.0, 30_000.0])
    r, v, phi = propagate(r0, v0, ts, stm=True)
    assert r.shape == (4, 4, 3) and phi.shape == (4, 4, 6, 6)
    for k in range(4):
        rk, vk, pk = propagate(r0[k], v0[k], ts, stm=True)
        assert np.array_equal(r[k], rk) and np.array_equal(v[k], vk) and np.array_equal(phi[k], pk)


def test_strongly_hyperbolic_long_propagation_converges():
    """Far out on a strongly hyperbolic orbit the Stumpff functions overflow; the solver must
    still bracket the root and conserve energy."""
    rp, e = 7000.0, 50.0
    vp = np.sqrt(MU_EARTH * (1.0 + e) / rp)
    r0, v0 = np.array([rp, 0.0, 0.0]), np.array([0.0, vp, 0.0])
    dt = np.array([-2e6, -1e4, 1e4, 2e6])
    r, v = propagate(r0, v0, dt)
    energy = 0.5 * np.sum(v * v, axis=1) - MU_EARTH / np.linalg.norm(r, axis=1)
    e0 = 0.5 * vp ** 2 - MU_EARTH / rp
    np.testing.assert_allclose(energy, e0, rtol=1e-9)
