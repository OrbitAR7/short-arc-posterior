import numpy as np
import pytest

from short_arc_posterior.constants import ARCSEC
from short_arc_posterior.coordinates import cartesian_to_attributable
from short_arc_posterior.measurement import angle_residuals
from short_arc_posterior.observations import fit_attributable, simulate, tracklet_times, true_angles
from short_arc_posterior.scenarios import TRUTHS
from short_arc_posterior.site import GENERIC_SITE, elevation


def test_tracklet_times():
    t = tracklet_times(100.0, 60.0, 7)
    assert np.isclose(t[0], 70.0) and np.isclose(t[-1], 130.0) and np.allclose(np.diff(t), 10.0)
    with pytest.raises(ValueError):
        tracklet_times(0.0, 10.0, 1)


@pytest.mark.parametrize("name", ["leo", "gto", "geo"])
def test_truths_have_their_elements_and_are_visible(name):
    truth = TRUTHS[name]
    r, v = truth.state()
    mu = 398600.4418
    a = 1 / (2 / np.linalg.norm(r) - v @ v / mu)
    h = np.cross(r, v)
    e = np.linalg.norm(np.cross(v, h) / mu - r / np.linalg.norm(r))
    assert abs(a / truth.a - 1) < 1e-12 and abs(e - truth.e) < 1e-12
    assert abs(np.arccos(h[2] / np.linalg.norm(h)) - truth.inc) < 1e-12
    assert elevation(GENERIC_SITE, r, 0.0) > np.radians(45.0)


def test_noise_has_the_stated_distribution():
    # Standardized residuals (arc length / sigma) should be N(0, 1) in both directions.
    r, v = TRUTHS["geo"].state()
    times = tracklet_times(0.0, 120.0, 20)
    ra0, dec0 = true_angles(r, v, 0.0, times, GENERIC_SITE)
    rng = np.random.default_rng(11)
    res = []
    for _ in range(500):
        obs = simulate(r, v, 0.0, [times], GENERIC_SITE, 2.0 * ARCSEC, rng)
        dra, ddec = angle_residuals(obs.ra, obs.dec, ra0, dec0)
        res.append(np.concatenate([dra, ddec]) / (2.0 * ARCSEC))
    res = np.concatenate(res)
    n = res.size
    assert abs(res.mean()) < 4.0 / np.sqrt(n)            # 4-sigma band for the mean
    assert abs(res.var() - 1.0) < 4.0 * np.sqrt(2.0 / n)  # 4-sigma band for the variance


def test_noise_free_attributable_fit():
    # On a noise-free two-minute GEO tracklet the quadratic fit recovers the attributable to well
    # under the 1 arcsec noise level (the residual error is the neglected third-order term).
    r, v = TRUTHS["geo"].state()
    obs = simulate(r, v, 0.0, [tracklet_times(0.0, 120.0, 10)], GENERIC_SITE, 0.0, np.random.default_rng(0))
    rs, vs = GENERIC_SITE.state(0.0)
    truth = cartesian_to_attributable(r, v, rs, vs)
    att = fit_attributable(obs)
    assert np.all(np.abs(att[:2] - truth[:2]) < 1e-3 * ARCSEC)
    assert np.all(np.abs(att[2:] - truth[2:4]) < 1e-3 * ARCSEC)


def test_two_tracklets_are_labelled():
    r, v = TRUTHS["gto"].state()
    obs = simulate(r, v, 0.0, [tracklet_times(0.0, 60.0, 5), tracklet_times(7200.0, 60.0, 4)],
                   GENERIC_SITE, ARCSEC, np.random.default_rng(1))
    assert obs.n == 9 and list(obs.tracklet) == [0] * 5 + [1] * 4
