"""Convergence diagnostics against processes with known answers."""

import numpy as np
import pytest

from short_arc_posterior import diagnostics as D


def ar1(rng, phi, chains, draws):
    """Stationary AR(1) chains x_t = φ x_{t-1} + e_t; integrated autocorrelation time (1+φ)/(1−φ)."""
    x = np.empty((chains, draws))
    x[:, 0] = rng.standard_normal(chains) / np.sqrt(1.0 - phi ** 2)
    e = rng.standard_normal((chains, draws))
    for t in range(1, draws):
        x[:, t] = phi * x[:, t - 1] + e[:, t]
    return x


@pytest.mark.parametrize("phi", [0.0, 0.5, 0.9, -0.5])
def test_ess_matches_ar1(rng, phi):
    chains, draws = 4, 20_000
    expected = chains * draws * (1.0 - phi) / (1.0 + phi)
    est = np.mean([D.ess_basic(ar1(rng, phi, chains, draws)) for _ in range(4)])
    assert abs(est / expected - 1.0) < 0.06


def test_ess_bulk_and_tail_of_independent_draws(rng):
    x = rng.standard_normal((4, 5000))
    assert abs(D.ess_bulk(x) / x.size - 1.0) < 0.1
    assert abs(D.ess_tail(x) / x.size - 1.0) < 0.15
    assert abs(D.ess_mean(x) / x.size - 1.0) < 0.1


def test_ess_is_capped(rng):
    x = ar1(rng, -0.95, 4, 1000)
    assert D.ess_basic(x) <= x.size * np.log10(x.size)


def test_mcse_of_independent_draws(rng):
    x = rng.standard_normal((4, 5000)) * 3.0
    assert abs(D.mcse_mean(x) / (3.0 / np.sqrt(x.size)) - 1.0) < 0.1


def test_rhat_of_mixed_chains_is_near_one(rng):
    assert D.rhat(rng.standard_normal((4, 2000))) < 1.01


def test_rhat_flags_shifted_chain(rng):
    x = rng.standard_normal((4, 2000))
    x[0] += 1.0
    assert D.rhat(x) > 1.05


def test_rhat_flags_trend_within_chains(rng):
    x = rng.standard_normal((4, 2000)) + np.linspace(0.0, 2.0, 2000)
    assert D.rhat(x) > 1.05
    # Without splitting, the trend is invisible: every chain has the same mean.
    assert D.rhat_basic(x) < 1.01


def test_folded_rhat_flags_unequal_scales(rng):
    """Same location, different scales: the bulk value misses it, the folded one does not."""
    x = rng.standard_normal((4, 2000))
    x[0] *= 3.0
    bulk = D.rhat_basic(D.rank_normalize(D.split_chains(x)))
    assert bulk < 1.01
    assert D.rhat(x) > 1.05


def test_rhat_is_invariant_to_monotone_transforms(rng):
    x = rng.standard_normal((4, 500))
    x[1] += 0.3
    assert D.rhat(x) == pytest.approx(D.rhat(np.exp(3.0 * x)), rel=1e-12)


def test_rank_normalize():
    x = np.array([[3.0, 1.0, 2.0, 2.0]])
    z = D.rank_normalize(x)
    assert z.shape == x.shape
    assert z[0, 2] == z[0, 3]  # ties share the average rank
    assert z[0, 1] < z[0, 2] < z[0, 0]
    assert z[0, 1] == pytest.approx(-z[0, 0])


def test_split_chains_shape():
    x = np.arange(2 * 9, dtype=float).reshape(2, 9)
    s = D.split_chains(x)
    assert s.shape == (4, 4)
    np.testing.assert_array_equal(s[0], x[0, :4])
    np.testing.assert_array_equal(s[2], x[0, 4:8])


def test_summary(rng):
    draws = rng.standard_normal((4, 1000, 3)) + np.array([0.0, 1.0, 2.0])
    s = D.summary(draws, names=["a", "b", "c"])
    assert s["names"] == ["a", "b", "c"]
    np.testing.assert_allclose(s["mean"], [0.0, 1.0, 2.0], atol=0.1)
    assert np.all(s["rhat"] < 1.01)
    with pytest.raises(ValueError):
        D.summary(draws[0])


def test_invalid_draws_raise():
    with pytest.raises(ValueError, match="non-finite"):
        D.rhat(np.array([[0.0, 1.0, np.nan, 2.0, 3.0]] * 2))
    with pytest.raises(ValueError, match="at least 4"):
        D.ess_basic(np.zeros((2, 3)))
    with pytest.raises(ValueError, match="shape"):
        D.ess_basic(np.zeros(10))


def test_constant_chains():
    x = np.ones((2, 10))
    assert np.isnan(D.rhat_basic(x))
    assert np.isnan(D.ess_basic(x))
