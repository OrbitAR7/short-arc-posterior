"""The orbit posterior as a sampler target: densities, starting points, runs and the comparison."""

import numpy as np
import pytest
from dataclasses import replace

from scenario_helpers import problem
from short_arc_posterior import posterior as P
from short_arc_posterior.admissible import CLASSES
from short_arc_posterior.calibration import sample_prior
from short_arc_posterior.constants import ARCSEC, DEG
from short_arc_posterior.coordinates import attributable_to_cartesian
from short_arc_posterior.likelihood import Likelihood
from short_arc_posterior.observations import fit_attributable, simulate, tracklet_times
from short_arc_posterior.reference import Band, ReferencePosterior
from short_arc_posterior.samplers import SamplerError
from short_arc_posterior.site import GENERIC_SITE


@pytest.fixture(scope="module")
def geo():
    lik, truth, att4, region, box = problem("geo", 120.0)
    return P.OrbitPosterior(lik, region), truth, att4, box


def test_densities(geo):
    post, truth, _, _ = geo
    x = np.array([truth, truth + [0, 0, 0, 0, 5000.0, 0]])   # the second is far outside the GEO class
    np.testing.assert_allclose(post.log_prob(x)[0], post.lik.log_likelihood(truth[None])[0])
    assert post.log_prob(x)[1] == -np.inf
    np.testing.assert_array_equal(post.log_prior(x), [0.0, -np.inf])


def test_likelihood_is_not_evaluated_outside_the_region(geo):
    post, truth, _, _ = geo
    seen = []

    class Spy:
        def __getattr__(self, name):
            return getattr(post.lik, name)

        def log_likelihood(self, x):
            seen.append(x.copy())
            return post.lik.log_likelihood(x)

    spy = P.OrbitPosterior(Spy(), post.region)
    spy.log_prob(np.array([truth, truth + [0, 0, 0, 0, 5000.0, 0]]))
    assert len(seen) == 1 and seen[0].shape == (1, 6)


def test_standardizer_round_trip(rng):
    std = P.Standardizer(center=np.arange(6.0), scale=np.array([1e-6, 1e-6, 1e-8, 1e-8, 100.0, 0.1]))
    x = std.center + std.scale * rng.standard_normal((5, 6))
    np.testing.assert_allclose(std.to_x(std.to_u(x)), x, rtol=1e-14)
    f = std.wrap(lambda xx: xx[:, 4])
    np.testing.assert_allclose(f(std.to_u(x)), x[:, 4])


def test_starting_points_are_admissible(geo, rng):
    post, truth, att4, box = geo
    x = P.starting_points(post, att4, 24, rng, rho_range=box)
    assert x.shape == (24, 6)
    assert np.all(np.isfinite(post.log_prob(x)))
    assert np.all(np.abs(x[:, 4] - truth[4]) < 3000.0)


@pytest.mark.slow
def test_tempering_widens_the_starting_points():
    """Where the data rather than the class bounds set the range (GEO 600 s, general region),
    a lower temper spreads the starts wider. (On the three study cases the class region confines
    the range, so the starts cannot spread much beyond the posterior there.)"""
    lik, _, att4, region, _ = problem("geo", 600.0, cls="any")
    post = P.OrbitPosterior(lik, region)
    sd = [P.starting_points(post, att4, 60, np.random.default_rng(0), n_grid=150, temper=t)[:, 4].std()
          for t in (1.0, 0.1)]
    assert sd[1] > 1.4 * sd[0]


def test_starting_points_on_a_long_arc_of_a_nearby_object():
    """A GTO object near perigee crosses degrees of sky in 120 s, so the polynomial attributable
    is far off; the second pass must still place starting points inside the class region."""
    rs, vs = GENERIC_SITE.state(0.0)
    region = replace(CLASSES["gto"], dec_max=60 * DEG, el_min=15 * DEG)
    x_true = sample_prior(region, rs, vs, 1, np.random.default_rng(3))[0]
    r, v = attributable_to_cartesian(x_true, rs, vs)
    obs = simulate(r, v, 0.0, [tracklet_times(0.0, 120.0, 10)], GENERIC_SITE, ARCSEC, np.random.default_rng(4))
    att4 = fit_attributable(obs)
    assert abs(att4[0] - x_true[0]) > 0.01         # the polynomial is off by more than half a degree
    post = P.OrbitPosterior(Likelihood(obs), region)
    x = P.starting_points(post, att4, 8, np.random.default_rng(5))
    assert np.all(np.isfinite(post.log_prob(x)))


def test_no_admissible_start_raises(geo, rng):
    post, _, att4, box = geo
    empty = P.OrbitPosterior(post.lik, replace(CLASSES["leo"]))
    with pytest.raises(SamplerError):
        P.starting_points(empty, att4, 4, rng, rho_range=box, max_rounds=2)


@pytest.fixture(scope="module")
def geo_starts(geo):
    post, truth, att4, box = geo
    return P.starting_points(post, att4, 16, np.random.default_rng(3), rho_range=box)


@pytest.mark.parametrize("sampler", ["dram", "stretch", "tempering"])
def test_sample_posterior_runs(geo, geo_starts, sampler, rng):
    post, truth, att4, box = geo
    settings = P.SamplerSettings(warmup=100, draws=300, walkers=16, temps=2)
    ch = P.sample_posterior(post, att4, sampler, rng, settings, starts=geo_starts)
    n_chains = 16 if sampler == "stretch" else 4
    assert ch.samples.shape == (n_chains, 300, 6)
    assert np.all(np.isfinite(post.log_prob(ch.flat)))
    np.testing.assert_allclose(ch.log_prob, post.log_prob(ch.flat).reshape(n_chains, 300), rtol=1e-12)
    assert ch.info["starts"].shape == (n_chains, 6)
    with pytest.raises(ValueError, match="unknown sampler"):
        P.sample_posterior(post, att4, "nuts", rng, settings, starts=geo_starts)
    with pytest.raises(SamplerError, match="starts"):
        P.sample_posterior(post, att4, sampler, rng, settings, starts=geo_starts[:3])


def synthetic_reference():
    """A reference with one straight band and Gaussian cell masses: ρ ~ N(100, 5²) on a band
    ρ̇ ∈ [ρ/100 − 1, ρ/100 + 1] with z ~ N(0.5, 0.1²) across it."""
    rho = np.linspace(70.0, 130.0, 61)
    band = Band(rho=rho, lo=rho / 100 - 1, hi=rho / 100 + 1)
    r_edges = np.linspace(70.0, 130.0, 241)
    z_edges = np.linspace(0.0, 1.0, 201)
    rl, zl = np.meshgrid(r_edges[:-1], z_edges[:-1], indexing="ij")
    rh, zh = np.meshgrid(r_edges[1:], z_edges[1:], indexing="ij")
    mid_r, mid_z = 0.5 * (rl + rh), 0.5 * (zl + zh)
    prob = np.exp(-0.5 * ((mid_r - 100) / 5) ** 2 - 0.5 * ((mid_z - 0.5) / 0.1) ** 2).ravel()
    return ReferencePosterior(cell_lo=np.column_stack([rl.ravel(), zl.ravel()]),
                              cell_hi=np.column_stack([rh.ravel(), zh.ravel()]),
                              band_id=np.zeros(prob.size, dtype=int), bands=[band], prob=prob / prob.sum(),
                              log_z=0.0, n_evals=0)


def test_marginal_agreement_accepts_exact_draws_and_rejects_shifted(rng):
    ref = synthetic_reference()
    rr, _ = ref.sample(4 * 5000, rng)
    samples = np.zeros((4, 5000, 6))
    samples[..., 4:] = rr.reshape(4, 5000, 2)
    ag = P.marginal_agreement(samples, ref)
    assert ag.max_abs_z < 4.0
    np.testing.assert_allclose(ag.ref_mean, [100.0, 1.0], atol=0.05)
    shifted = samples.copy()
    shifted[..., 4] += 0.5        # 0.1 sd
    assert P.marginal_agreement(shifted, ref).max_abs_z > 6.0
    wide = samples.copy()
    wide[..., 5] = 1.0 + 1.1 * (wide[..., 5] - 1.0)
    assert P.marginal_agreement(wide, ref).max_abs_z > 6.0
