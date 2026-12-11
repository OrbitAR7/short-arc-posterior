"""The test targets: stated moments and log densities agree with their exact samplers."""

import numpy as np
import pytest
from scipy import stats

from short_arc_posterior import targets as T

N = 400_000


@pytest.mark.parametrize("target", [T.correlated_gaussian(6), T.Banana(6, b=0.03),
                                    T.Banana(3, b=0.1), T.Mixture(6, 10.0, 0.3)],
                         ids=["gaussian", "banana", "banana-strong", "mixture"])
def test_stated_moments_match_exact_draws(target, rng):
    x = target.sample(N, rng)
    c = x - target.mean
    sd = np.sqrt(np.diag(target.cov))
    np.testing.assert_allclose(c.mean(axis=0) / sd, 0.0, atol=5.0 / np.sqrt(N))
    emp = np.cov(x.T)
    # Entries compared on the correlation scale; 0.02 is several standard errors at this N
    # for every target here, including the heavy-tailed second coordinate of the banana.
    np.testing.assert_allclose(emp / np.outer(sd, sd), target.cov / np.outer(sd, sd), atol=0.02)


def test_banana_density_is_the_mapped_gaussian(rng):
    b, s1 = 0.1, 10.0
    target = T.Banana(4, b=b, s1=s1)
    y = target.sample(100, rng)
    x = y.copy()
    x[:, 1] = y[:, 1] - b * (y[:, 0] ** 2 - s1 ** 2)
    base = stats.multivariate_normal(np.zeros(4), np.diag([s1 ** 2, 1.0, 1.0, 1.0]))
    diff = target.log_prob(y) - base.logpdf(x)
    np.testing.assert_allclose(diff, diff[0], atol=1e-10)


def test_mixture_density(rng):
    target = T.Mixture(3, 6.0, 0.25)
    x = rng.normal(0.0, 4.0, (100, 3))
    comps = [stats.multivariate_normal(c, np.eye(3)) for c in target.centers]
    dens = 0.25 * comps[0].pdf(x) + 0.75 * comps[1].pdf(x)
    diff = target.log_prob(x) - np.log(dens)
    np.testing.assert_allclose(diff, diff[0], atol=1e-10)
    np.testing.assert_array_equal(T.Mixture.mode_of(target.centers), [0, 1])


def test_gaussian_density(rng):
    target = T.correlated_gaussian(7)
    x = target.sample(50, rng)
    ref = stats.multivariate_normal(target.mean, target.cov).logpdf(x)
    diff = target.log_prob(x) - ref
    np.testing.assert_allclose(diff, diff[0], atol=1e-8)


def test_invalid_dimensions():
    with pytest.raises(ValueError):
        T.correlated_gaussian(5)
    with pytest.raises(ValueError):
        T.Banana(1)
