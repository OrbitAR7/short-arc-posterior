import numpy as np
import pytest

from short_arc_posterior.admissible import (CLASSES, R_GEO, bounding_box, energy_closed_form,
                                            orbit_size_shape, rhodot_interval)
from short_arc_posterior.constants import MU_EARTH, OMEGA_EARTH
from short_arc_posterior.coordinates import attributable_to_cartesian, cartesian_to_attributable
from short_arc_posterior.scenarios import TRUTHS
from short_arc_posterior.site import GENERIC_SITE


def test_geostationary_radius():
    assert abs(R_GEO - 42164.17) < 0.01
    assert abs(np.sqrt(MU_EARTH / R_GEO ** 3) - OMEGA_EARTH) < 1e-18


def test_closed_form_energy_matches_cartesian(rng):
    rs, vs = GENERIC_SITE.state(500.0)
    for _ in range(200):
        att = np.array([rng.uniform(0, 2 * np.pi), rng.uniform(-1.2, 1.2), rng.normal() * 1e-4,
                        rng.normal() * 1e-4, rng.uniform(200, 80_000), rng.normal() * 3])
        r, v = attributable_to_cartesian(att, rs, vs)
        e_cart = 0.5 * v @ v - MU_EARTH / np.linalg.norm(r)
        assert abs(energy_closed_form(att, rs, vs) - e_cart) <= 1e-12 * max(1.0, abs(e_cart))


@pytest.mark.parametrize("name", ["leo", "gto", "geo"])
def test_rhodot_interval_is_the_semimajor_axis_boundary(name):
    # Just inside the closed-form interval a <= a_max; just outside a > a_max or unbound.
    rs, vs = GENERIC_SITE.state(0.0)
    r, v = TRUTHS[name].state()
    att = cartesian_to_attributable(r, v, rs, vs)
    a_bound = CLASSES[name].a_max
    rho = np.linspace(0.3, 1.5, 25) * att[4]
    lo, hi = rhodot_interval(att[:4], rs, vs, rho, a_bound)
    for k in np.flatnonzero(np.isfinite(lo)):
        for edge, sign in ((lo[k], +1), (hi[k], -1)):
            eps = 1e-7 * max(1.0, abs(edge))
            inside = np.concatenate([att[:4], [rho[k], edge + sign * eps]])
            outside = np.concatenate([att[:4], [rho[k], edge - sign * eps]])
            a_in, _, _ = orbit_size_shape(*attributable_to_cartesian(inside, rs, vs))
            a_out, _, _ = orbit_size_shape(*attributable_to_cartesian(outside, rs, vs))
            assert 0 < a_in <= a_bound
            assert a_out > a_bound or a_out < 0


@pytest.mark.parametrize("name", ["leo", "gto", "geo"])
def test_truths_lie_in_their_own_class_only(name):
    rs, vs = GENERIC_SITE.state(0.0)
    att = cartesian_to_attributable(*TRUTHS[name].state(), rs, vs)
    for cls, region in CLASSES.items():
        assert bool(region.contains(att, rs, vs)) == (cls in (name, "any"))
    lo, hi, _, _ = bounding_box(att[:4], rs, vs, CLASSES[name])
    assert lo < att[4] < hi


def test_sky_limits():
    from dataclasses import replace

    from short_arc_posterior.admissible import sky_elevation
    from short_arc_posterior.constants import DEG

    rs, vs = GENERIC_SITE.state(0.0)
    up = rs / np.linalg.norm(rs)
    zen_alpha = np.arctan2(up[1], up[0])
    zen_delta = np.arcsin(up[2])
    assert sky_elevation(zen_alpha, zen_delta, rs) == pytest.approx(0.5 * np.pi, abs=1e-12)
    assert sky_elevation(zen_alpha + np.pi, -zen_delta, rs) == pytest.approx(-0.5 * np.pi, abs=1e-12)

    r, v = TRUTHS["geo"].state()
    x = cartesian_to_attributable(r, v, rs, vs)
    base = CLASSES["geo"]
    assert base.contains(x, rs, vs) and not base.proper
    el = sky_elevation(x[0], x[1], rs)
    assert replace(base, el_min=el - 1e-6).contains(x, rs, vs)
    assert not replace(base, el_min=el + 1e-6).contains(x, rs, vs)
    assert replace(base, dec_max=abs(x[1]) + 1e-9).contains(x, rs, vs)
    assert not replace(base, dec_max=abs(x[1]) - 1e-9).contains(x, rs, vs)
    assert replace(base, dec_max=60.0 * DEG).proper
