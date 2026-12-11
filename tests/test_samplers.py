"""Samplers on targets with known answers.

Acceptance tests: each sampler recovers the mean and covariance of a 6-D
Gaussian and the moments of a banana target; parallel tempering recovers the
weights of a two-component mixture to 5%. Further tests check invariance of
each kernel directly, the delayed-rejection acceptance against detailed
balance, the stretch move against emcee, and the expected failure of the
single-temperature samplers between separated modes.
"""

import numpy as np
import pytest
from scipy import stats

from short_arc_posterior import diagnostics as D
from short_arc_posterior import samplers as S
from short_arc_posterior import targets as T


def moment_z(samples, mean, cov):
    """z-scores of the sample mean and of every covariance entry, from MCSEs of the chains."""
    c = samples - mean
    d = samples.shape[-1]
    z = [(c[:, :, i].mean()) / D.mcse_mean(c[:, :, i]) for i in range(d)]
    for i in range(d):
        for j in range(i, d):
            prod = c[:, :, i] * c[:, :, j]
            z.append((prod.mean() - cov[i, j]) / D.mcse_mean(prod))
    return np.array(z)


def iid_moment_z(x, mean, cov):
    """z-scores of mean and variance of each coordinate for independent draws x: (n, d)."""
    n = x.shape[0]
    c = x - mean
    zm = c.mean(axis=0) / np.sqrt(np.diag(cov) / n)
    zv = ((c ** 2).mean(axis=0) - np.diag(cov)) / (np.std(c ** 2, axis=0) / np.sqrt(n))
    return np.concatenate([zm, zv])


def run(name, target, rng, n_draws, warmup):
    d = target.dim
    if name == "dram":
        x0 = target.sample(4, rng)
        return S.dram(target.log_prob, x0, np.diag(np.diag(target.cov)) * 4.0, n_draws, warmup, rng)
    if name == "stretch":
        # 32 walkers: about twice the density evaluations of the DRAM run, which the stretch
        # move needs on the banana to bring R-hat down to the same level.
        return S.stretch(target.log_prob, target.sample(4 * d + 8, rng), n_draws // 2, warmup // 4, rng)
    if name == "pt":
        x0 = target.sample(4, rng)
        return S.parallel_tempering(x0, np.diag(np.diag(target.cov)) * 4.0, n_draws // 2, warmup // 2,
                                    rng, S.geometric_ladder(3, 0.3), log_prob=target.log_prob)
    raise KeyError(name)


# Ensemble walkers are correlated through the moves, so their split R-hat runs
# higher than that of independent chains of the same length.
RHAT_MAX = {"dram": 1.01, "pt": 1.01, "stretch": 1.03}


@pytest.mark.parametrize("name", ["dram", "stretch", "pt"])
def test_recovers_correlated_gaussian(name, rng):
    target = T.correlated_gaussian(6)
    ch = run(name, target, rng, 20_000, 5_000)
    z = moment_z(ch.samples, target.mean, target.cov)
    assert np.max(np.abs(z)) < 4.0, z
    s = D.summary(ch.samples)
    assert np.all(s["rhat"] < RHAT_MAX[name])
    assert np.all(s["ess_bulk"] > 400)


@pytest.mark.parametrize("name", ["dram", "stretch", "pt"])
def test_recovers_banana_moments(name, rng):
    target = T.Banana(6, b=0.03)
    ch = run(name, target, rng, 40_000, 8_000)
    z = moment_z(ch.samples, target.mean, target.cov)
    assert np.max(np.abs(z)) < 4.0, z
    s = D.summary(ch.samples)
    assert np.all(s["rhat"] < RHAT_MAX[name])
    assert np.all(s["ess_bulk"] > 300)


@pytest.mark.slow
@pytest.mark.parametrize("name", ["dram", "stretch", "pt"])
def test_recovers_strongly_twisted_banana(name, rng):
    target = T.Banana(6, b=0.1)
    ch = run(name, target, rng, 400_000, 40_000)
    z = moment_z(ch.samples, target.mean, target.cov)
    assert np.max(np.abs(z)) < 4.0, z
    assert np.all(D.summary(ch.samples)["ess_bulk"] > 300)


def mixture_start(target, rng, n):
    """Half the chains in each component."""
    return target.centers[np.arange(n) % 2] + rng.standard_normal((n, target.dim))


def test_parallel_tempering_recovers_mixture_weights(rng):
    target = T.Mixture(6, separation=10.0, w=0.3)
    x0 = mixture_start(target, rng, 4)
    ch = S.parallel_tempering(x0, np.eye(6), 40_000, 10_000, rng, S.geometric_ladder(8, 0.02),
                              log_prob=target.log_prob)
    in_first = 1.0 - target.mode_of(ch.samples).astype(float)
    w_hat = in_first.mean()
    assert abs(w_hat - target.w) < 0.05 * target.w
    assert abs(w_hat - target.w) < 4.0 * D.mcse_mean(in_first)
    assert np.all(ch.info["swap_rate"] > 0.2)
    assert D.rhat(ch.samples[:, :, 0]) < 1.01
    z = moment_z(ch.samples, target.mean, target.cov)
    assert np.max(np.abs(z)) < 4.0, z


def test_single_temperature_samplers_stay_in_their_modes(rng):
    """Without tempering the chains do not cross a 10σ gap, and R-hat says so."""
    target = T.Mixture(6, separation=10.0, w=0.3)
    ch = S.dram(target.log_prob, mixture_start(target, rng, 4), np.eye(6), 10_000, 2_000, rng)
    per_chain = target.mode_of(ch.samples).mean(axis=1)
    np.testing.assert_array_equal(per_chain, [0.0, 1.0, 0.0, 1.0])
    assert D.rhat(ch.samples[:, :, 0]) > 1.5
    ens = S.stretch(target.log_prob, mixture_start(target, rng, 32), 3_000, 500, rng)
    assert D.rhat(ens.samples[:, :, 0]) > 1.1


# --- Invariance of one kernel step, from exact draws ------------------------------------------

N_EXACT = 200_000


def test_dram_kernel_preserves_target(rng):
    """Fixed proposal, wide enough that most moves go through the second stage."""
    target = T.Banana(4, b=0.1)
    x0 = target.sample(N_EXACT, rng)
    ch = S.dram(target.log_prob, x0, 9.0 * target.cov, 5, 0, rng, adapt=False, dr_scale=0.5)
    assert ch.info["stage2_rate"].mean() > ch.info["stage1_rate"].mean()
    z = iid_moment_z(ch.samples[:, -1], target.mean, target.cov)
    assert np.max(np.abs(z)) < 4.5, z


def test_stretch_kernel_preserves_target(rng):
    target = T.Banana(4, b=0.1)
    ch = S.stretch(target.log_prob, target.sample(N_EXACT, rng), 5, 0, rng)
    z = iid_moment_z(ch.samples[:, -1], target.mean, target.cov)
    assert np.max(np.abs(z)) < 4.5, z


def test_tempering_kernel_preserves_target(rng):
    """Prior N(0, 3² I), likelihood N(x; 1, 0.5² I): every tempered target is Gaussian."""
    d, s0, s, y = 3, 3.0, 0.5, 1.0
    betas = S.geometric_ladder(4, 0.05)

    def log_prior(x):
        return -0.5 * np.sum(x ** 2, axis=1) / s0 ** 2

    def log_lik(x):
        return -0.5 * np.sum((x - y) ** 2, axis=1) / s ** 2

    prec = 1.0 / s0 ** 2 + betas / s ** 2
    mean, sd = betas * y / s ** 2 / prec, 1.0 / np.sqrt(prec)
    m = N_EXACT // 4
    x0 = mean[None, :, None] + sd[None, :, None] * rng.standard_normal((m, betas.size, d))
    ch = S.parallel_tempering(x0, np.eye(d) * sd[0] ** 2 * 9.0, 4, 0, rng, betas,
                              log_prior=log_prior, log_lik=log_lik, adapt=False)
    assert np.all(ch.info["swap_rate"] > 0.1)
    z = iid_moment_z(ch.samples[:, -1], np.full(d, mean[0]), np.eye(d) * sd[0] ** 2)
    assert np.max(np.abs(z)) < 4.5, z
    # The likelihood is recorded at every temperature; its mean at β matches the Gaussian value.
    lik = ch.info["log_lik_ladder"][:, -1]
    expected = -0.5 * d * (sd ** 2 + (mean - y) ** 2) / s ** 2
    np.testing.assert_allclose(lik.mean(axis=0), expected, rtol=0.02)


# --- Delayed rejection pieces -----------------------------------------------------------------

def test_second_stage_satisfies_detailed_balance(rng):
    """π(x) q1(x,y1) [1−α1(x,y1)] α2(x,y1,y2) = π(y2) q1(y2,y1) [1−α1(y2,y1)] α2(y2,y1,x)."""
    n = 2000
    lt_x, lt_y1, lt_y2 = rng.normal(0.0, 3.0, (3, n))
    lq_x, lq_y2 = rng.normal(0.0, 2.0, (2, n))

    def log_flux(a, y1, b, lq_a, lq_b):
        one_minus = S._log_one_minus_exp(np.minimum(y1 - a, 0.0))
        return a + lq_a + one_minus + S._dr_log_alpha(a, y1, b, lq_a, lq_b)

    fwd = log_flux(lt_x, lt_y1, lt_y2, lq_x, lq_y2)
    bwd = log_flux(lt_y2, lt_y1, lt_x, lq_y2, lq_x)
    both_finite = np.isfinite(fwd) & np.isfinite(bwd)
    np.testing.assert_allclose(fwd[both_finite], bwd[both_finite], atol=1e-10)
    # Zero flux in one direction means zero in the other.
    np.testing.assert_array_equal(np.isfinite(fwd), np.isfinite(bwd))
    assert both_finite.sum() > n // 4
    # A second-stage point outside the support is never accepted.
    assert np.all(S._dr_log_alpha(lt_x, lt_y1, np.full(n, -np.inf), lq_x, lq_y2) == -np.inf)
    assert np.all(S._dr_log_alpha(lt_x, lt_y1, lt_y2, lq_x, lq_y2) <= 0.0)


def test_gaussian_kernel_matches_scipy(rng):
    d = 4
    a = rng.standard_normal((d, d))
    cov = a @ a.T + d * np.eye(d)
    chol = np.linalg.cholesky(cov)
    diff = rng.standard_normal((50, d)) * 3.0
    got = S._log_gauss_kernel(np.broadcast_to(chol, (50, d, d)), diff)
    mvn = stats.multivariate_normal(np.zeros(d), cov)
    np.testing.assert_allclose(got, mvn.logpdf(diff) - mvn.logpdf(np.zeros(d)), rtol=1e-12)


# --- Cross-check against emcee ----------------------------------------------------------------

# emcee's autocorrelation estimate needs chains longer than 50 autocorrelation times.
@pytest.mark.parametrize("target, steps", [(T.correlated_gaussian(6), 10_000),
                                           (T.Banana(6, b=0.03), 20_000)],
                         ids=["gaussian", "banana"])
def test_stretch_matches_emcee(target, steps, rng):
    """Same algorithm, same a = 2: acceptance and autocorrelation time agree with emcee."""
    emcee = pytest.importorskip("emcee")
    n_walk, burn = 32, steps // 10
    w0 = target.sample(n_walk, rng)
    ours = S.stretch(target.log_prob, w0, steps, burn, rng)
    es = emcee.EnsembleSampler(n_walk, target.dim, target.log_prob, vectorize=True)
    es._random = np.random.mtrand.RandomState(int(rng.integers(2 ** 31)))
    es.run_mcmc(w0, steps + burn)
    theirs = es.get_chain()[burn:]
    assert abs(ours.accept_rate.mean() - es.acceptance_fraction.mean()) < 0.01
    tau_ours = emcee.autocorr.integrated_time(ours.samples.transpose(1, 0, 2))
    tau_theirs = emcee.autocorr.integrated_time(theirs)
    np.testing.assert_allclose(tau_ours, tau_theirs, rtol=0.25)


# --- Supports, adaptation, bookkeeping -----------------------------------------------------------

def half_normal(x):
    """x0 > 0 half-normal times a standard normal in x1; mean of x0 is √(2/π)."""
    return np.where(x[:, 0] > 0.0, -0.5 * np.sum(x ** 2, axis=1), -np.inf)


@pytest.mark.parametrize("name", ["dram", "stretch", "pt"])
def test_respects_support_boundary(name, rng):
    x0 = np.abs(rng.standard_normal((8, 2)))
    if name == "dram":
        ch = S.dram(half_normal, x0[:4], np.eye(2), 20_000, 2_000, rng)
    elif name == "stretch":
        ch = S.stretch(half_normal, x0, 10_000, 1_000, rng)
    else:
        ch = S.parallel_tempering(x0[:4], np.eye(2), 10_000, 2_000, rng, S.geometric_ladder(3, 0.3),
                                  log_prob=half_normal)
    assert np.all(ch.samples[:, :, 0] > 0.0)
    x = ch.samples[:, :, 0]
    assert abs(x.mean() - np.sqrt(2.0 / np.pi)) < 4.0 * D.mcse_mean(x)


def test_adapted_proposal_matches_target_covariance(rng):
    target = T.correlated_gaussian(6)
    ch = S.dram(target.log_prob, target.sample(4, rng), np.diag(np.diag(target.cov)) * 4.0,
                100, 20_000, rng)
    chol = ch.info["proposal_chol"][:, 0]
    prop = chol @ np.swapaxes(chol, -1, -2) / (2.4 ** 2 / 6)
    sd = np.sqrt(np.diag(target.cov))
    for p in prop:
        np.testing.assert_allclose(p / np.outer(sd, sd), target.cov / np.outer(sd, sd), atol=0.1)


def test_tempering_evaluates_likelihood_only_inside_prior(rng):
    calls = []

    def log_prior(x):
        return np.where(x[:, 0] > 0.0, 0.0, -np.inf) - 0.5 * np.sum(x ** 2, axis=1)

    def log_lik(x):
        calls.append(x.copy())
        return -0.5 * np.sum((x - 0.5) ** 2, axis=1)

    ch = S.parallel_tempering(np.full((2, 2), 0.5), np.eye(2), 200, 100, rng, [1.0, 0.5],
                              log_prior=log_prior, log_lik=log_lik)
    seen = np.concatenate(calls)
    assert np.all(seen[:, 0] > 0.0)
    assert ch.n_evals == seen.shape[0]


def test_shapes_thinning_and_counts(rng):
    target = T.Gaussian(np.zeros(2), np.eye(2))
    ch = S.dram(target.log_prob, target.sample(3, rng), np.eye(2), 1000, 500, rng, thin=10)
    assert ch.samples.shape == (3, 100, 2) and ch.log_prob.shape == (3, 100)
    np.testing.assert_allclose(ch.log_prob, target.log_prob(ch.flat).reshape(3, 100))
    assert 3 * 1501 <= ch.n_evals <= 2 * 3 * 1501
    assert ch.flat.shape == (300, 2)
    ens = S.stretch(target.log_prob, target.sample(4, rng), 100, 50, rng, thin=5)
    assert ens.samples.shape == (4, 20, 2)
    assert ens.n_evals == 4 * 151
    pt = S.parallel_tempering(target.sample(2, rng), np.eye(2), 60, 10, rng, [1.0, 0.5, 0.25],
                              log_prob=target.log_prob, thin=3)
    assert pt.samples.shape == (2, 20, 2)
    assert pt.info["log_lik_ladder"].shape == (2, 20, 3)
    assert pt.info["swap_rate"].shape == (2,)


def test_same_seed_same_draws():
    target = T.Banana(3)
    out = [S.dram(target.log_prob, np.zeros((2, 3)), np.eye(3), 200, 100,
                  np.random.default_rng(11)).samples for _ in range(2)]
    np.testing.assert_array_equal(out[0], out[1])


def test_geometric_ladder():
    b = S.geometric_ladder(5, 1e-4)
    np.testing.assert_allclose(b, [1.0, 0.1, 0.01, 1e-3, 1e-4])
    np.testing.assert_array_equal(S.geometric_ladder(1, 0.5), [1.0])
    for args in [(0, 0.5), (3, 0.0), (3, 1.5)]:
        with pytest.raises(ValueError):
            S.geometric_ladder(*args)


def test_invalid_inputs_raise(rng):
    g = T.Gaussian(np.zeros(2), np.eye(2))
    with pytest.raises(S.SamplerError, match="outside the support"):
        S.dram(half_normal, -np.ones((2, 2)), np.eye(2), 10, 0, rng)
    with pytest.raises(S.SamplerError, match="NaN"):
        S.dram(lambda x: np.full(x.shape[0], np.nan), np.zeros((2, 2)), np.eye(2), 10, 0, rng)
    with pytest.raises(S.SamplerError, match="shape"):
        S.dram(lambda x: np.zeros(1), np.zeros((2, 2)), np.eye(2), 10, 0, rng)
    with pytest.raises(ValueError, match="cov0"):
        S.dram(g.log_prob, np.zeros((2, 2)), np.eye(3), 10, 0, rng)
    with pytest.raises(ValueError, match="dr_scale"):
        S.dram(g.log_prob, np.zeros((2, 2)), np.eye(2), 10, 0, rng, dr_scale=1.0)
    with pytest.raises(ValueError, match="2 \\* dim"):
        S.stretch(g.log_prob, g.sample(3, rng), 10, 0, rng)
    with pytest.raises(ValueError, match="2 \\* dim"):
        S.stretch(g.log_prob, g.sample(5, rng), 10, 0, rng)
    with pytest.raises(S.SamplerError, match="span"):
        S.stretch(g.log_prob, np.column_stack([np.arange(4.0), np.zeros(4)]), 10, 0, rng)
    with pytest.raises(S.SamplerError, match="outside the support"):
        S.stretch(half_normal, -np.abs(g.sample(4, rng)), 10, 0, rng)
    with pytest.raises(ValueError, match="exceed 1"):
        S.stretch(g.log_prob, g.sample(4, rng), 10, 0, rng, a=1.0)
    with pytest.raises(ValueError, match="x0"):
        S.stretch(g.log_prob, np.zeros(4), 10, 0, rng)
    for betas in ([0.5, 0.2], [1.0, 1.0], [1.0, 0.0]):
        with pytest.raises(ValueError, match="betas"):
            S.parallel_tempering(np.zeros((2, 2)), np.eye(2), 10, 0, rng, betas, log_prob=g.log_prob)
    with pytest.raises(ValueError, match="x0"):
        S.parallel_tempering(np.zeros((2, 3, 2)), np.eye(2), 10, 0, rng, [1.0, 0.5],
                             log_prob=g.log_prob)
    with pytest.raises(ValueError, match="not both"):
        S.parallel_tempering(np.zeros((2, 2)), np.eye(2), 10, 0, rng, [1.0, 0.5],
                             log_prob=g.log_prob, log_lik=g.log_prob)
    with pytest.raises(ValueError, match="log_lik is required"):
        S.parallel_tempering(np.zeros((2, 2)), np.eye(2), 10, 0, rng, [1.0, 0.5],
                             log_prior=g.log_prob)
