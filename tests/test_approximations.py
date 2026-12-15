"""Approximations: least squares and Laplace, the admissible-region mixture, importance sampling, KL.

Acceptance test (slow): on a long, well-observed arc (LEO, 300 s, 30 angles) the Laplace
approximation matches the reference posterior in every coordinate set.
"""

from functools import lru_cache

import numpy as np
import pytest
from scipy import stats

from scenario_helpers import problem
from short_arc_posterior import approximations as A
from short_arc_posterior.admissible import CLASSES, Region
from short_arc_posterior.constants import ARCSEC
from short_arc_posterior.coordinates import (attributable_to_cartesian, cartesian_to_equinoctial,
                                             cartesian_to_equinoctial_batch, equinoctial_to_cartesian,
                                             equinoctial_to_cartesian_batch)
from short_arc_posterior.likelihood import Likelihood
from short_arc_posterior.observations import simulate, tracklet_times
from short_arc_posterior.reference import build_reference, conditional_fit, sample_states
from short_arc_posterior.scenarios import TRUTHS
from short_arc_posterior.site import GENERIC_SITE


# --- Batched equinoctial conversions -----------------------------------------------------------

def test_batched_equinoctial_matches_single(rng):
    el = np.column_stack([rng.uniform(7000, 45_000, 40), rng.uniform(-0.5, 0.5, 40),
                          rng.uniform(-0.5, 0.5, 40), rng.uniform(-1, 1, 40), rng.uniform(-1, 1, 40),
                          rng.uniform(0, 2 * np.pi, 40)])
    r, v = equinoctial_to_cartesian_batch(el)
    for i in range(40):
        ri, vi = equinoctial_to_cartesian(el[i])
        np.testing.assert_allclose(r[i], ri, rtol=1e-12, atol=1e-9)
        np.testing.assert_allclose(v[i], vi, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(cartesian_to_equinoctial_batch(r[i:i + 1], v[i:i + 1])[0],
                                   cartesian_to_equinoctial(r[i], v[i]), rtol=1e-12, atol=1e-12)


def test_batched_equinoctial_near_parabolic_and_invalid(rng):
    """The bracketed solve converges up to e = 0.9999; rows with no bound orbit are NaN."""
    n = 2000
    e = rng.uniform(0.9, 0.9999, n)
    om = rng.uniform(0, 2 * np.pi, n)
    el = np.column_stack([rng.uniform(7000, 45_000, n), e * np.sin(om), e * np.cos(om),
                          rng.uniform(-1, 1, n), rng.uniform(-1, 1, n), rng.uniform(0, 2 * np.pi, n)])
    r, v = equinoctial_to_cartesian_batch(el)
    back = cartesian_to_equinoctial_batch(r, v)
    d = back - el
    d[:, 5] = (d[:, 5] + np.pi) % (2 * np.pi) - np.pi
    assert np.max(np.abs(d[:, 1:]) / np.maximum(1.0, np.abs(el[:, 1:]))) < 1e-8
    bad = el[:3].copy()
    bad[0, 0] = -1.0
    bad[1, 1:3] = 0.8
    rb, _ = equinoctial_to_cartesian_batch(bad)
    assert np.all(np.isnan(rb[:2])) and np.all(np.isfinite(rb[2]))
    rr = np.array([[7000.0, 0, 0]])
    assert np.all(np.isnan(cartesian_to_equinoctial_batch(rr, np.array([[0, 20.0, 0]]))))


# --- Least squares and Laplace -----------------------------------------------------------------

def long_arc(sigma=ARCSEC, seed=7):
    r, v = TRUTHS["leo"].state()
    obs = simulate(r, v, 0.0, [tracklet_times(0.0, 300.0, 30)], GENERIC_SITE, sigma, np.random.default_rng(seed))
    lik = Likelihood(obs)
    rs, vs = GENERIC_SITE.state(0.0)
    from short_arc_posterior.coordinates import cartesian_to_attributable
    return lik, cartesian_to_attributable(r, v, rs, vs)


def test_least_squares_recovers_noise_free_state():
    lik, truth = long_arc(sigma=1e-6 * ARCSEC)
    x0 = truth + [1e-5, -1e-5, 1e-6, -1e-6, 30.0, 0.05]   # well off: 30 km and 50 m/s
    fit = A.fit_least_squares(lik, x0)
    assert fit.converged
    d = fit.x - truth
    d[0] = (d[0] + np.pi) % (2 * np.pi) - np.pi
    sd = np.sqrt(np.einsum("ij,ij->i", *(2 * [A._inverse_factor(fit.hess)])))
    assert np.all(np.abs(d) < 5.0 * sd)


def test_least_squares_reports_non_convergence():
    lik, truth = long_arc()
    fit = A.fit_least_squares(lik, truth, max_iter=1)
    assert not fit.converged and fit.iterations == 1
    with pytest.raises(ValueError, match="propagated"):
        A.fit_least_squares(lik, truth * np.nan)


def test_inverse_factor_is_accurate_for_ill_conditioned_hessians(rng):
    scales = np.array([1e-6, 1e-6, 1e-8, 1e-8, 30.0, 3e-3])
    corr = np.full((6, 6), 0.6) + 0.4 * np.eye(6)
    cov = corr * np.outer(scales, scales)
    h = np.linalg.inv(cov)
    lx = A._inverse_factor(h)
    np.testing.assert_allclose(lx @ lx.T / np.outer(scales, scales), corr, atol=1e-8)


@pytest.fixture(scope="module")
def fitted():
    lik, truth = long_arc()
    fit = A.fit_least_squares(lik, A.initial_guess(lik, CLASSES["leo"], truth[:4]))
    assert fit.converged
    return lik, truth, fit


@pytest.mark.parametrize("coords", A.COORDINATES)
def test_laplace_linear_regime_is_the_same_in_every_coordinate_set(fitted, coords, rng):
    """Shrunk by 1e-5, each Gaussian is mapped linearly, so in x it is N(x̂, H⁻¹) whatever q."""
    lik, _, fit = fitted
    lap = A.Laplace.from_fit(fit, coords, lik.ref_pos, lik.ref_vel)
    small = A.Laplace(coords, lap.mean, 1e-5 * lap.factor, lap.site_pos, lap.site_vel)
    x = small.sample_x(20_000, rng)
    d = x - fit.x
    d[:, 0] = (d[:, 0] + np.pi) % (2 * np.pi) - np.pi
    lx = A._inverse_factor(fit.hess)
    want = 1e-5 * np.sqrt(np.einsum("ij,ij->i", lx, lx))
    np.testing.assert_allclose(d.std(axis=0) / want, 1.0, atol=0.03)
    m2 = small.mahalanobis2(x[:5000])
    assert abs(m2.mean() - 6.0) < 4 * np.sqrt(12.0 / 5000)


def test_laplace_mahalanobis_of_own_draws_is_chi2_6(fitted, rng):
    lik, _, fit = fitted
    lap = A.Laplace.from_fit(fit, "attributable", lik.ref_pos, lik.ref_vel)
    m2 = lap.mahalanobis2(lap.sample_x(5000, rng))
    assert stats.kstest(m2, stats.chi2(6).cdf).pvalue > 1e-3


def test_laplace_errors(fitted):
    lik, _, fit = fitted
    with pytest.raises(ValueError, match="unknown"):
        A.Laplace.from_fit(fit, "polar", lik.ref_pos, lik.ref_vel)
    unbound = A.LeastSquaresFit(x=fit.x * [1, 1, 1, 1, 1, 0] + [0, 0, 0, 0, 0, 30.0], hess=fit.hess,
                                cost=0.0, converged=True, iterations=1)
    with pytest.raises(ValueError, match="equinoctial"):
        A.Laplace.from_fit(unbound, "equinoctial", lik.ref_pos, lik.ref_vel)


# --- Admissible-region mixture -----------------------------------------------------------------

def test_mixture_is_uniform_on_the_admissible_set(rng):
    """Draws from the mixture have the (ρ, ρ̇) mean and covariance of the uniform density on the
    admissible set, computed on a fine lattice (the Gaussians blur its edge by half a cell)."""
    lik, truth, att4, region, box = problem("geo", 120.0)
    gm = A.admissible_mixture(lik, region, att4)
    assert abs(gm.weights.sum() - 1.0) < 1e-12
    rr = gm.sample_x(200_000, rng)[:, 4:]
    (r0, r1), (d0, d1) = A.admissible_extent(lik, region, att4)
    gr, gd = np.meshgrid(np.linspace(r0, r1, 800), np.linspace(d0, d1, 800), indexing="ij")
    pts = np.column_stack([np.tile(att4, (gr.size, 1)), gr.ravel(), gd.ravel()])
    u = pts[region.contains(pts, lik.ref_pos, lik.ref_vel), 4:]
    sd = u.std(axis=0)
    assert np.all(np.abs(rr.mean(axis=0) - u.mean(axis=0)) < 0.03 * sd)
    np.testing.assert_allclose(rr.std(axis=0) / sd, 1.0, atol=0.05)


def test_mixture_attributable_follows_the_conditional_fit(rng):
    """On a LEO tracklet the conditional attributable moves by many of its own standard deviations
    across one lattice cell. A mixture draw's attributable must still fit the data at the draw's
    (ρ, ρ̇): its squared Mahalanobis distance from the conditional fit there, under that fit's H,
    should be about χ²₄ (mean 4). Without the cross-covariance its median is about 2600 here."""
    lik, truth, att4, region, box = problem("leo", 40.0)
    gm = A.admissible_mixture(lik, region, att4)
    x = gm.sample_x(400, rng)
    fit = conditional_fit(lik, x[:, 4:], x[:, :4], Region())
    d = x[:, :4] - fit.x[:, :4]
    m2 = np.einsum("ni,nij,nj->n", d, fit.hess, d)
    # The linearization over half a cell adds a little; 4 ± 0.6 is about 3 standard errors of the
    # mean of 400 χ²₄ values (sd 2.83/√400 = 0.14), widened for that second-order term.
    assert abs(np.median(m2) - stats.chi2(4).median()) < 0.6 and abs(m2.mean() - 4.0) < 0.6


class LinearModel:
    """Whitened residuals e = (y − G x)/σ, for checking the mixture update exactly."""

    def __init__(self, g, y, sigma):
        self.g, self.y, self.sigma = g, y, sigma
        self.log_norm = -y.size * np.log(sigma * np.sqrt(2 * np.pi))

    def residuals(self, x):
        return (self.y - x @ self.g.T) / self.sigma

    def residuals_and_jacobian(self, x):
        return self.residuals(x), np.broadcast_to(-self.g / self.sigma, (x.shape[0],) + self.g.shape)


def test_mixture_update_is_exact_for_a_linear_model(rng):
    k, m = 3, 4
    g = rng.standard_normal((m, 6))
    y = rng.standard_normal(m)
    sigma = 0.5
    means = rng.standard_normal((k, 6))
    a = rng.standard_normal((k, 6, 6))
    covs = a @ np.swapaxes(a, 1, 2) + np.eye(6)
    w = np.array([0.2, 0.5, 0.3])
    out = A.update_mixture(A.GaussianMixture(w, means, covs), LinearModel(g, y, sigma))
    r = sigma ** 2 * np.eye(m)
    ev = []
    for i in range(k):
        s = g @ covs[i] @ g.T + r
        gain = covs[i] @ g.T @ np.linalg.inv(s)
        np.testing.assert_allclose(out.means[i], means[i] + gain @ (y - g @ means[i]), rtol=1e-8, atol=1e-10)
        np.testing.assert_allclose(out.covs[i], covs[i] - gain @ g @ covs[i], rtol=1e-8, atol=1e-10)
        ev.append(w[i] * stats.multivariate_normal(g @ means[i], s).pdf(y))
    np.testing.assert_allclose(out.weights, np.array(ev) / np.sum(ev), rtol=1e-8)


# --- KL on a grid ---------------------------------------------------------------------------------

def test_binned_kl(rng):
    from test_posterior import synthetic_reference

    ref = synthetic_reference()
    own, _ = ref.sample(200_000, rng)
    floor = A.binned_kl(ref, own)
    assert floor < 0.02
    shifted = own + [5.0, 0.0]          # one sd in ρ: KL of two unit-shifted Gaussians is 0.5
    assert abs(A.binned_kl(ref, shifted) - 0.5) < 0.05 + floor
    nan_half = own.copy()
    nan_half[::2] = np.nan               # half the draws have no state: q is halved, KL ≈ log 2
    assert abs(A.binned_kl(ref, nan_half) - np.log(2) - floor) < 0.02
    w = np.ones(own.shape[0])
    assert A.binned_kl(ref, own, weights=w) == pytest.approx(floor)


# --- Against the reference (slow) ----------------------------------------------------------------

@lru_cache(maxsize=None)
def long_arc_reference():
    lik, truth, att4, region, box = problem("leo", 300.0, n=30)
    return lik, att4, region, build_reference(lik, region, att4, box)


@pytest.mark.slow
@pytest.mark.parametrize("coords", A.COORDINATES)
def test_laplace_matches_reference_on_a_long_arc(coords):
    lik, att4, region, ref = long_arc_reference()
    fit = A.fit_least_squares(lik, A.initial_guess(lik, region, att4))
    assert fit.converged
    lap = A.Laplace.from_fit(fit, coords, lik.ref_pos, lik.ref_vel)
    rng = np.random.default_rng(1)
    rr = lap.sample_x(400_000, rng)[:, 4:]
    floor = A.binned_kl(ref, ref.sample(400_000, np.random.default_rng(2))[0])
    m, sd = ref.mean(), np.sqrt(np.diag(ref.cov()))
    assert np.all(np.abs(rr.mean(axis=0) - m) < 0.05 * sd)
    np.testing.assert_allclose(rr.std(axis=0) / sd, 1.0, atol=0.02)
    assert A.binned_kl(ref, rr) - floor < 0.005


@pytest.mark.slow
def test_importance_from_region_normalizer_matches_reference():
    lik, truth, att4, region, box = problem("gto", 120.0)
    ref = build_reference(lik, region, att4, box)
    out = A.importance_from_region(lik, region, att4, 50_000, np.random.default_rng(3))
    assert out["ess"] > 50
    assert abs(out["log_z"] - ref.log_z) < 4 * out["log_z_se"] + 0.01


def test_importance_from_region_mechanics(rng):
    # GTO: on GEO 120 s the admissible strips are too thin for a few thousand uniform draws to hit.
    lik, truth, att4, region, box = problem("gto", 120.0)
    out = A.importance_from_region(lik, region, att4, 3000, rng)
    w = out["weights"]
    assert abs(w.sum() - 1.0) < 1e-12 and np.all(w >= 0)
    screened_out = np.isnan(out["x"][:, 0])
    assert np.any(screened_out) and np.all(w[screened_out] == 0.0)
    kept = w > 0
    assert np.all(region.contains(out["x"][kept], lik.ref_pos, lik.ref_vel))
    assert np.isfinite(out["log_z"]) and 1.0 <= out["ess"] <= kept.sum()
    # A box with no admissible state gives zero weights and log Z = −inf.
    empty = A.importance_from_region(lik, region, att4, 200, rng, rho_range=(500.0, 600.0),
                                     rhodot_range=(-0.1, 0.1))
    assert empty["log_z"] == -np.inf and empty["ess"] == 0.0


def test_empty_region_errors():
    lik, truth, att4, region, box = problem("geo", 120.0)
    with pytest.raises(ValueError):
        A.admissible_mixture(lik, CLASSES["leo"], att4)


def test_moment_matched_gaussian_reproduces_its_draws(fitted, rng):
    """Draws from a Gaussian in q, moment-matched back in q, give the same Gaussian."""
    lik, _, fit = fitted
    for coords in A.COORDINATES:
        lap = A.Laplace.from_fit(fit, coords, lik.ref_pos, lik.ref_vel)
        x = lap.sample_x(40_000, rng)
        mm = A.Laplace.moment_matched(x, coords, lik.ref_pos, lik.ref_vel)
        d = mm.mean - lap.mean
        if coords in ("attributable", "equinoctial"):
            k = 0 if coords == "attributable" else 5
            d[k] = (d[k] + np.pi) % (2 * np.pi) - np.pi
        z = np.linalg.solve(lap.factor, d)
        assert np.max(np.abs(z)) < 0.05          # means agree within 0.05 sd in every direction
        w = np.linalg.solve(lap.factor, mm.factor)
        np.testing.assert_allclose(w @ w.T, np.eye(6), atol=0.05)


def test_mixture_log_density_matches_scipy(rng):
    k = 3
    means = rng.standard_normal((k, 6))
    a = rng.standard_normal((k, 6, 6))
    covs = a @ np.swapaxes(a, 1, 2) + 0.5 * np.eye(6)
    w = np.array([0.2, 0.5, 0.3])
    gm = A.GaussianMixture(w, means, covs)
    x = rng.standard_normal((40, 6)) * 0.5
    want = np.log(sum(w[i] * stats.multivariate_normal(means[i], covs[i]).pdf(x) for i in range(k)))
    np.testing.assert_allclose(gm.log_density(x, batch=7), want, rtol=1e-10)


# --- Densities in x and the six-dimensional KL -------------------------------------------------

@pytest.mark.parametrize("coords", ("cartesian", "equinoctial"))
def test_log_density_x_agrees_across_coordinates_in_the_linear_regime(fitted, coords, rng):
    """Shrunk by 1e-4, a Gaussian in any q maps almost linearly to N(x̂, H⁻¹) in x, so its density
    in x (with the Jacobian determinant) must equal the attributable one. The shrink factor
    balances two errors: the curvature of the map grows with it, and the rounding of x → q
    relative to the shrunk spread grows as its inverse (equinoctial: max error 1.5e-4 at 1e-4,
    2e-3 at 1e-5, 0.18 at 1e-7). 1e-3 in log density bounds both at 1e-4."""
    lik, _, fit = fitted
    base = A.Laplace.from_fit(fit, "attributable", lik.ref_pos, lik.ref_vel)
    lap = A.Laplace.from_fit(fit, coords, lik.ref_pos, lik.ref_vel)
    small_a = A.Laplace("attributable", base.mean, 1e-4 * base.factor, base.site_pos, base.site_vel)
    small_q = A.Laplace(coords, lap.mean, 1e-4 * lap.factor, lap.site_pos, lap.site_vel)
    x = small_a.sample_x(2000, rng)
    np.testing.assert_allclose(small_q.log_density_x(x), small_a.log_density_x(x), atol=1e-3)


def test_log_density_x_is_a_normalized_density(fitted, rng):
    """Importance check that the attributable Gaussian's density in x integrates to one:
    E_g[p_x / g_x] for p_x the Cartesian Gaussian's density in x, sampled from the attributable
    one. Both are N(x̂, H⁻¹) in the linear regime, so the mean ratio is 1."""
    lik, _, fit = fitted
    base = A.Laplace.from_fit(fit, "attributable", lik.ref_pos, lik.ref_vel)
    cart = A.Laplace.from_fit(fit, "cartesian", lik.ref_pos, lik.ref_vel)
    small_a = A.Laplace("attributable", base.mean, 1e-4 * base.factor, base.site_pos, base.site_vel)
    small_c = A.Laplace("cartesian", cart.mean, 1e-4 * cart.factor, cart.site_pos, cart.site_vel)
    x = small_a.sample_x(20_000, rng)
    ratio = np.exp(small_c.log_density_x(x) - small_a.log_density_x(x))
    assert abs(ratio.mean() - 1.0) < 0.01


@pytest.mark.slow
def test_kl_six_dimensional_on_a_long_arc():
    """On a long, well-observed arc the posterior is Gaussian: the moment-matched Gaussian in
    attributable or Cartesian coordinates is within 0.01 nats of it in six dimensions."""
    lik, att4, region, ref = long_arc_reference()
    rng = np.random.default_rng(3)
    x = sample_states(lik, ref, att4, 20_000, rng)
    y = sample_states(lik, ref, att4, 20_000, rng)
    for coords in ("attributable", "cartesian"):
        g = A.Laplace.moment_matched(x, coords, lik.ref_pos, lik.ref_vel)
        kl, se, frac = A.kl_six_dimensional(lik, region, ref.log_z, y, g)
        assert frac > 0.99
        assert abs(kl) < 0.01 + 4 * se
