"""Exact prior draws, ranks and the χ² test of simulation-based calibration."""

from dataclasses import replace

import numpy as np
import pytest
from scipy import stats

from short_arc_posterior import calibration as C
from short_arc_posterior import posterior as P
from short_arc_posterior.admissible import CLASSES
from short_arc_posterior.constants import ARCSEC, DEG
from short_arc_posterior.coordinates import attributable_to_cartesian, cartesian_to_attributable
from short_arc_posterior.site import GENERIC_SITE

RS, VS = GENERIC_SITE.state(0.0)


def sky(cls):
    return replace(CLASSES[cls], dec_max=60.0 * DEG, el_min=15.0 * DEG)


def test_batch_conversion_matches_single(rng):
    x = np.column_stack([rng.uniform(0, 2 * np.pi, 50), rng.uniform(-1.2, 1.2, 50),
                         rng.normal(0, 1e-3, 50), rng.normal(0, 1e-3, 50),
                         rng.uniform(300, 40_000, 50), rng.normal(0, 3, 50)])
    r, v = attributable_to_cartesian(x, RS, VS)
    got = C.cartesian_to_attributable_batch(r, v, RS, VS)
    want = np.array([cartesian_to_attributable(r[i], v[i], RS, VS) for i in range(50)])
    np.testing.assert_allclose(got, want, rtol=1e-12, atol=1e-15)


@pytest.mark.parametrize("cls", ["leo", "gto", "geo"])
def test_prior_draws_lie_in_region_and_bounds(cls, rng):
    region = sky(cls)
    x = C.sample_prior(region, RS, VS, 100, rng, batch=100_000)
    assert x.shape == (100, 6)
    assert np.all(region.contains(x, RS, VS))
    b = C.prior_bounds(region, RS)
    assert np.all((x[:, 4] >= b.rho_lo) & (x[:, 4] <= b.rho_hi))
    _, v = attributable_to_cartesian(x, RS, VS)
    speed = np.linalg.norm(v, axis=1)
    assert np.all((speed >= b.v_lo) & (speed <= b.v_hi))


def test_improper_prior_raises(rng):
    with pytest.raises(ValueError, match="improper"):
        C.sample_prior(CLASSES["geo"], RS, VS, 1, rng)
    with pytest.raises(ValueError, match="site's radius"):
        C.prior_bounds(replace(sky("leo"), rp_min=100.0), RS)


@pytest.mark.slow
def test_prior_draws_match_brute_force_rejection():
    """Uniform proposals in a box in x, kept if admissible, against the fast sampler (LEO class)."""
    region = sky("leo")
    b = C.prior_bounds(region, RS)
    vmax = b.v_hi + np.linalg.norm(VS)
    rng = np.random.default_rng(1)
    kept = []
    for _ in range(300):
        n = 1_000_000
        x = np.column_stack([rng.random(n) * 2 * np.pi, (2 * rng.random(n) - 1) * region.dec_max,
                             (2 * rng.random(n) - 1) * vmax / (b.rho_lo * np.cos(region.dec_max)),
                             (2 * rng.random(n) - 1) * vmax / b.rho_lo,
                             b.rho_lo + rng.random(n) * (b.rho_hi - b.rho_lo), (2 * rng.random(n) - 1) * vmax])
        kept.append(x[region.contains(x, RS, VS)])
    brute = np.concatenate(kept)
    assert brute.shape[0] > 800
    fast = C.sample_prior(region, RS, VS, brute.shape[0], np.random.default_rng(2))
    for i in range(6):
        assert stats.ks_2samp(brute[:, i], fast[:, i]).pvalue > 0.001 / 6


def test_ranks_and_wrapping():
    truth = np.array([0.001, 0.5, 0, 0, 10.0, 1.0])
    draws = np.tile(truth, (5, 1))
    draws[:, 0] = [2 * np.pi - 0.01, 0.0, 0.0005, 0.002, 0.003]   # the first is just below truth on the circle
    draws[:, 4] = [9, 11, 12, 8, 13]
    r = C.ranks(truth, draws)
    assert r[0] == 3 and r[4] == 2 and r[1] == 0


def test_thin_evenly():
    s = np.arange(2 * 10 * 1, dtype=float).reshape(2, 10, 1)
    t = C.thin_evenly(s, 5)
    assert t.shape == (5, 1) and t[0, 0] == 0 and t[-1, 0] == 19
    with pytest.raises(ValueError):
        C.thin_evenly(s, 21)


def test_chi2_of_ranks(rng):
    uniform = rng.integers(0, 100, (2000, 3))
    _, chi2, p = C.rank_chi2(uniform, 99, 10)
    assert np.all(p > 1e-3)
    skewed = np.minimum(rng.integers(0, 100, (2000, 1)), rng.integers(0, 100, (2000, 1)))
    assert C.rank_chi2(skewed, 99, 10)[2][0] < 1e-10
    with pytest.raises(ValueError):
        C.rank_chi2(uniform, 98, 10)


def test_calibration_detects_an_overconfident_posterior(rng):
    """Conjugate normal model θ ~ N(0, 1), y | θ ~ N(θ, 1): posterior N(y/2, 1/2). Exact draws
    give uniform ranks; draws with 0.7 times the posterior sd do not."""
    n_rep, n_keep = 1000, 99

    def run(sd_factor):
        out = []
        for _ in range(n_rep):
            theta = rng.standard_normal()
            y = theta + rng.standard_normal()
            draws = y / 2 + sd_factor * np.sqrt(0.5) * rng.standard_normal((n_keep, 1))
            out.append(np.sum(draws[:, 0] < theta))
        return C.rank_chi2(np.array(out)[:, None], n_keep, 10)[2][0]

    assert run(1.0) > 0.001
    assert run(0.7) < 1e-6


def test_replicate_runs():
    region = sky("geo")
    x = C.sample_prior(region, RS, VS, 1, np.random.default_rng(3))[0]
    out = C.run_replicate(x, region, 120.0, 10, ARCSEC, "dram", P.SamplerSettings(warmup=100, draws=200),
                          np.random.default_rng(4), n_keep=99)
    assert out["ranks"].shape == (6,) and np.all((out["ranks"] >= 0) & (out["ranks"] <= 99))
    assert out["n_evals"] > 0 and np.isfinite(out["rhat_max"])
