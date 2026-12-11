"""Convergence diagnostics for MCMC output.

Rank-normalized split R-hat, bulk and tail effective sample size, and Monte
Carlo standard errors, following Vehtari, Gelman, Simpson, Carpenter and
Bürkner (2021). The effective sample size uses Geyer's initial monotone
sequence on the multi-chain autocorrelation, written as in the Stan reference
implementation that the paper describes.

Draws are arrays of shape (chains, draws) for one parameter, or
(chains, draws, dim) where a function says so. Walkers of an ensemble sampler
are treated as chains.
"""

from __future__ import annotations

import numpy as np
from scipy import stats

__all__ = [
    "split_chains",
    "rank_normalize",
    "rhat_basic",
    "rhat",
    "ess_basic",
    "ess_bulk",
    "ess_tail",
    "ess_mean",
    "mcse_mean",
    "summary",
]


def _as_chains(x):
    x = np.asarray(x, dtype=float)
    if x.ndim != 2:
        raise ValueError(f"expected draws of shape (chains, draws), got {x.shape}")
    if x.shape[1] < 4:
        raise ValueError("need at least 4 draws per chain")
    if not np.all(np.isfinite(x)):
        raise ValueError("draws contain non-finite values")
    return x


def split_chains(x):
    """Split each chain into its first and second half: (m, n) -> (2m, n // 2).

    With an odd number of draws the last draw is dropped.
    """
    x = _as_chains(x)
    half = x.shape[1] // 2
    return np.concatenate([x[:, :half], x[:, half: 2 * half]], axis=0)


def rank_normalize(x):
    """Normal scores of the pooled ranks, Vehtari et al. (2021) eq. (4.1), corrected form.

    z = Φ⁻¹((r − 3/8) / (S + 1/4)) with r the average rank among all S draws.
    """
    x = np.asarray(x, dtype=float)
    r = stats.rankdata(x, method="average").reshape(x.shape)
    return stats.norm.ppf((r - 0.375) / (x.size + 0.25))


def rhat_basic(x):
    """Potential scale reduction of the given chains (not split, not rank-normalized)."""
    x = _as_chains(x)
    n = x.shape[1]
    w = np.mean(np.var(x, axis=1, ddof=1))
    b_over_n = np.var(np.mean(x, axis=1), ddof=1)
    var_plus = (n - 1) / n * w + b_over_n
    if w == 0.0:
        return np.nan if var_plus == 0.0 else np.inf
    return float(np.sqrt(var_plus / w))


def rhat(x):
    """Rank-normalized split R-hat: the larger of the bulk and folded values."""
    s = split_chains(x)
    bulk = rhat_basic(rank_normalize(s))
    folded = rhat_basic(rank_normalize(np.abs(s - np.median(s))))
    return max(bulk, folded)


def _autocovariance(x):
    """Biased autocovariance of each chain at all lags, by FFT. x: (m, n) -> (m, n)."""
    m, n = x.shape
    y = x - x.mean(axis=1, keepdims=True)
    size = 1 << (2 * n - 1).bit_length()
    f = np.fft.rfft(y, n=size, axis=1)
    return np.fft.irfft(f * np.conj(f), n=size, axis=1)[:, :n] / n


def ess_basic(x):
    """Effective sample size of the given chains (not split, not rank-normalized).

    Multi-chain autocorrelation ρ_t = 1 − (W − mean_m γ_{m,t}) / var⁺, truncated by
    Geyer's initial positive sequence, made monotone, with the final odd-lag
    term of the Stan implementation. The result is capped at S log10 S.
    """
    x = _as_chains(x)
    m, n = x.shape
    acov = _autocovariance(x)
    chain_var = acov[:, 0] * n / (n - 1.0)
    mean_var = chain_var.mean()
    var_plus = mean_var * (n - 1.0) / n
    if m > 1:
        var_plus += np.var(x.mean(axis=1), ddof=1)
    if var_plus == 0.0:
        return np.nan
    mean_acov = acov.mean(axis=0)
    rho = np.zeros(n)
    rho[0] = 1.0
    rho_even = 1.0
    rho_odd = 1.0 - (mean_var - mean_acov[1]) / var_plus
    rho[1] = rho_odd
    t = 0
    while t < n - 5 and rho_even + rho_odd > 0.0:
        t += 2
        rho_even = 1.0 - (mean_var - mean_acov[t]) / var_plus
        rho_odd = 1.0 - (mean_var - mean_acov[t + 1]) / var_plus
        if rho_even + rho_odd >= 0.0:
            rho[t] = rho_even
            rho[t + 1] = rho_odd
    max_t = t
    if rho_even > 0.0:
        rho[max_t + 1] = rho_even
    for t in range(1, max_t - 2, 2):
        if rho[t + 1] + rho[t + 2] > rho[t - 1] + rho[t]:
            rho[t + 1] = 0.5 * (rho[t - 1] + rho[t])
            rho[t + 2] = rho[t + 1]
    total = m * n
    tau = -1.0 + 2.0 * rho[:max_t].sum() + rho[max_t + 1]
    return float(min(total / tau, total * np.log10(total)))


def ess_bulk(x):
    """Bulk effective sample size: basic ESS of the rank-normalized split chains."""
    return ess_basic(rank_normalize(split_chains(x)))


def ess_tail(x):
    """Tail effective sample size: the smaller ESS of the 5% and 95% quantile indicators."""
    s = split_chains(x)
    out = []
    for p in (0.05, 0.95):
        ind = (s <= np.quantile(s, p)).astype(float)
        out.append(ess_basic(ind))
    return float(min(out))


def ess_mean(x):
    """Effective sample size for the mean: basic ESS of the split chains."""
    return ess_basic(split_chains(x))


def mcse_mean(x):
    """Monte Carlo standard error of the posterior mean estimate."""
    x = _as_chains(x)
    return float(np.std(x, ddof=1) / np.sqrt(ess_mean(x)))


def summary(draws, names=None):
    """Per-parameter mean, sd, MCSE of the mean, R-hat, bulk and tail ESS.

    draws: (chains, draws, dim). Returns a dict of arrays keyed by statistic,
    plus "names".
    """
    draws = np.asarray(draws, dtype=float)
    if draws.ndim != 3:
        raise ValueError(f"expected (chains, draws, dim), got {draws.shape}")
    d = draws.shape[2]
    cols = [draws[:, :, i] for i in range(d)]
    return {
        "names": list(names) if names is not None else [f"x{i}" for i in range(d)],
        "mean": np.array([c.mean() for c in cols]),
        "sd": np.array([c.std(ddof=1) for c in cols]),
        "mcse_mean": np.array([mcse_mean(c) for c in cols]),
        "rhat": np.array([rhat(c) for c in cols]),
        "ess_bulk": np.array([ess_bulk(c) for c in cols]),
        "ess_tail": np.array([ess_tail(c) for c in cols]),
    }
