"""Attributable, Cartesian and equinoctial coordinates: round trips, Jacobians, determinants."""

import numpy as np
import pytest

from short_arc_posterior import coordinates as co
from short_arc_posterior.site import GENERIC_SITE

from conftest import ORBITS, central_difference, state

NAMES = list(ORBITS)


def rel(a, b):
    return np.linalg.norm(np.asarray(a) - np.asarray(b)) / np.linalg.norm(b)


@pytest.mark.parametrize("name", NAMES)
def test_attributable_round_trip(name):
    # Brief: coordinate round trips to 1e-12.
    r, v = state(name)
    for t in (0.0, 3600.0, 40_000.0):
        rs, vs = GENERIC_SITE.state(t)
        att = co.cartesian_to_attributable(r, v, rs, vs)
        r2, v2 = co.attributable_to_cartesian(att, rs, vs)
        assert rel(r2, r) < 1e-12 and rel(v2, v) < 1e-12
        att2 = co.cartesian_to_attributable(r2, v2, rs, vs)
        assert np.allclose(att2, att, rtol=1e-12, atol=1e-15)


@pytest.mark.parametrize("name", NAMES)
def test_attributable_jacobian_and_determinant(name):
    r, v = state(name)
    rs, vs = GENERIC_SITE.state(1234.0)
    att = co.cartesian_to_attributable(r, v, rs, vs)
    jac = co.attributable_jacobian(att)
    steps = np.array([1e-6, 1e-6, 1e-9, 1e-9, 1e-3 * att[4], 1e-6])
    num = central_difference(lambda x: np.concatenate(co.attributable_to_cartesian(x, rs, vs)), att, steps)
    assert np.max(np.abs(jac - num)) <= 1e-7 * np.max(np.abs(jac))
    sign, logdet = np.linalg.slogdet(jac)
    assert abs(logdet - co.attributable_log_det(att)) < 1e-10


@pytest.mark.parametrize("name", NAMES)
def test_equinoctial_round_trip(name):
    r, v = state(name)
    el = co.cartesian_to_equinoctial(r, v)
    r2, v2 = co.equinoctial_to_cartesian(el)
    assert rel(r2, r) < 1e-12 and rel(v2, v) < 1e-12
    el2 = co.cartesian_to_equinoctial(r2, v2)
    diff = el2 - el
    diff[5] = (diff[5] + np.pi) % (2 * np.pi) - np.pi
    assert np.max(np.abs(diff) / np.maximum(np.abs(el), 1.0)) < 1e-12


@pytest.mark.parametrize("name", NAMES)
def test_equinoctial_matches_classical_elements(name):
    # Independent path: equinoctial elements written from the classical ones by definition.
    a, e, i, raan, argp, m = ORBITS[name]
    el = np.array([a, e * np.sin(argp + raan), e * np.cos(argp + raan),
                   np.tan(i / 2) * np.sin(raan), np.tan(i / 2) * np.cos(raan), m + argp + raan])
    r_eq, v_eq = co.equinoctial_to_cartesian(el)
    r_kep, v_kep = state(name)
    assert rel(r_eq, r_kep) < 1e-12 and rel(v_eq, v_kep) < 1e-12


@pytest.mark.parametrize("name", NAMES)
def test_equinoctial_jacobian_and_determinant(name):
    r, v = state(name)
    el = co.cartesian_to_equinoctial(r, v)
    jac = co.equinoctial_jacobian(el)
    steps = 1e-6 * np.maximum(np.abs(el), 1e-2)
    num = central_difference(lambda x: np.concatenate(co.equinoctial_to_cartesian(x)), el, steps)
    assert np.max(np.abs(jac - num)) <= 1e-7 * np.max(np.abs(jac))
    _, logdet = np.linalg.slogdet(jac)
    assert abs(logdet - co.equinoctial_log_det(el)) < 1e-9


def test_unbound_state_is_rejected():
    r = np.array([7000.0, 0, 0])
    with pytest.raises(ValueError):
        co.cartesian_to_equinoctial(r, np.array([0, 12.0, 0]))
    with pytest.raises(ValueError):
        co.keplerian_to_cartesian(7000.0, 1.2, 0, 0, 0, 0)


def test_attributable_functions_accept_batches():
    rs, vs = GENERIC_SITE.state(0.0)
    atts = np.array([co.cartesian_to_attributable(*state(n), rs, vs) for n in NAMES])
    r, v = co.attributable_to_cartesian(atts, rs, vs)
    jac = co.attributable_jacobian(atts)
    ld = co.attributable_log_det(atts)
    for k, att in enumerate(atts):
        rk, vk = co.attributable_to_cartesian(att, rs, vs)
        assert np.allclose(r[k], rk, rtol=1e-15) and np.allclose(v[k], vk, rtol=1e-15)
        assert np.allclose(jac[k], co.attributable_jacobian(att), rtol=1e-15, atol=0)
        assert ld[k] == co.attributable_log_det(att)


def test_equinoctial_single_near_parabolic_and_jacobian():
    """The single-state conversion (used by the complex-step Jacobian) converges up to e = 0.9999."""
    from short_arc_posterior.coordinates import (cartesian_to_equinoctial, equinoctial_jacobian,
                                                 equinoctial_to_cartesian)

    for e, om, lam in [(0.9999, 0.3, 0.05), (0.999, 2.0, 6.2), (0.95, -1.0, 3.1)]:
        el = np.array([20_000.0, e * np.sin(om), e * np.cos(om), 0.2, -0.1, lam])
        r, v = equinoctial_to_cartesian(el)
        back = cartesian_to_equinoctial(r, v)
        d = back - el
        d[5] = (d[5] + np.pi) % (2 * np.pi) - np.pi
        assert np.max(np.abs(d[1:])) < 1e-8 and abs(d[0] / el[0]) < 1e-8
        assert np.all(np.isfinite(equinoctial_jacobian(el)))
