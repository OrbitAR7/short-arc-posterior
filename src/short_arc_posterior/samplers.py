"""MCMC samplers, written from their published descriptions.

- `dram`: delayed-rejection adaptive Metropolis (Haario, Laine, Mira and
  Saksman 2006), two stages, run as several independent chains.
- `parallel_tempering`: replica exchange (Geyer 1991) over DRAM, with swaps
  between neighbouring temperatures in the deterministic even-odd order
  (Syed et al. 2022).
- `stretch`: the affine-invariant ensemble sampler with the stretch move
  (Goodman and Weare 2010), updating the walkers in two halves as in
  Foreman-Mackey et al. (2013).

Every log density is vectorized: it takes points of shape (N, dim) and
returns N values, with -inf outside the support. NaN or +inf raises.
Adaptation happens only during warmup; the kept draws come from a fixed
Markov kernel. See docs/models.md §9.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

__all__ = [
    "SamplerError",
    "Chains",
    "geometric_ladder",
    "dram",
    "parallel_tempering",
    "stretch",
]


class SamplerError(RuntimeError):
    """A sampler was given an invalid start or met an invalid density value."""


@dataclass
class Chains:
    """Kept draws of a sampler.

    samples: (chains, draws, dim); log_prob: (chains, draws), the target log
    density at each draw; n_evals: density evaluations over the whole run,
    warmup included (for the split prior/likelihood form, likelihood
    evaluations); accept_rate: per chain, after warmup; info: sampler-specific
    statistics.
    """

    samples: np.ndarray
    log_prob: np.ndarray
    n_evals: int
    accept_rate: np.ndarray
    info: dict = field(default_factory=dict)

    @property
    def flat(self):
        """All draws pooled, shape (chains * draws, dim)."""
        return self.samples.reshape(-1, self.samples.shape[-1])


class _Density:
    """Evaluates (log prior, log likelihood) for a batch and counts evaluations."""

    def __init__(self, log_prob=None, log_prior=None, log_lik=None):
        if log_prob is not None:
            if log_prior is not None or log_lik is not None:
                raise ValueError("give either log_prob or log_prior and log_lik, not both")
            self.log_prior, self.log_lik = None, log_prob
        else:
            if log_lik is None:
                raise ValueError("log_lik is required when log_prob is not given")
            self.log_prior, self.log_lik = log_prior, log_lik
        self.n_evals = 0

    @staticmethod
    def _check(values, n, what):
        values = np.asarray(values, dtype=float)
        if values.shape != (n,):
            raise SamplerError(f"{what} returned shape {values.shape}, expected ({n},)")
        if np.any(np.isnan(values)) or np.any(values == np.inf):
            raise SamplerError(f"{what} returned NaN or +inf")
        return values

    def __call__(self, x):
        n = x.shape[0]
        if self.log_prior is None:
            prior = np.zeros(n)
        else:
            prior = self._check(self.log_prior(x), n, "log_prior")
        lik = np.full(n, -np.inf)
        ok = np.isfinite(prior)
        if np.any(ok):
            lik[ok] = self._check(self.log_lik(x[ok]), int(ok.sum()), "log_lik")
            self.n_evals += int(ok.sum())
        return prior, lik


def geometric_ladder(n_temps, beta_min):
    """Inverse temperatures 1 = β_0 > β_1 > ... > β_{K-1} = beta_min, evenly spaced in log β."""
    if n_temps < 1 or not 0.0 < beta_min <= 1.0:
        raise ValueError("need n_temps >= 1 and 0 < beta_min <= 1")
    if n_temps == 1:
        return np.array([1.0])
    return beta_min ** (np.arange(n_temps) / (n_temps - 1.0))


def _tempered(prior, lik, betas):
    """Tempered log target log p + β log L, with 0 · (-inf) taken as -inf."""
    with np.errstate(invalid="ignore"):
        out = prior + betas * lik
    return np.where(np.isfinite(lik), out, -np.inf)


def _log_one_minus_exp(a):
    """log(1 - e^a) for a <= 0, -inf at a = 0."""
    with np.errstate(divide="ignore"):
        return np.log(-np.expm1(np.minimum(a, 0.0)))


def _log_gauss_kernel(chol, diff):
    """-½ diffᵀ (L Lᵀ)⁻¹ diff for batches of Cholesky factors L: (N, d, d), diff: (N, d)."""
    w = np.linalg.solve(chol, diff[..., None])[..., 0]
    return -0.5 * np.sum(w ** 2, axis=-1)


def _dr_log_alpha(lt_x, lt_y1, lt_y2, lq_x_y1, lq_y2_y1):
    """Log acceptance of the second delayed-rejection stage (Haario et al. 2006; Mira 2001).

    α2(x, y1, y2) = min{1, π(y2) q1(y2, y1) [1 − α1(y2, y1)] / (π(x) q1(x, y1) [1 − α1(x, y1)])}
    for a symmetric second-stage proposal, with α1(a, b) = min{1, π(b)/π(a)}.
    lt_*: log π; lq_a_b: log q1(a → b) up to a constant shared by both.
    """
    with np.errstate(invalid="ignore"):
        back = lt_y1 - lt_y2
        fwd = lt_y1 - lt_x
    finite = np.isfinite(lt_y2)
    back = np.where(finite, back, 0.0)
    with np.errstate(invalid="ignore"):
        out = (lt_y2 + lq_y2_y1 + _log_one_minus_exp(back)
               - lt_x - lq_x_y1 - _log_one_minus_exp(fwd))
    out = np.where(np.isnan(out), -np.inf, out)
    return np.where(finite, np.minimum(out, 0.0), -np.inf)


class _Adapter:
    """Running mean and covariance for each (chain, temperature), Haario-style.

    The proposal covariance is s_d (C + ε diag(C₀)) with s_d = 2.4² / d.
    Warmup has two windows; the second restarts the estimate so the transient
    of the first is forgotten. Each window waits for `t0` states before its
    estimate replaces the previous proposal.
    """

    def __init__(self, shape, cov0, warmup, eps, t0):
        d = cov0.shape[0]
        self.sd = 2.4 ** 2 / d
        self.reg = eps * np.diag(np.diag(cov0))
        self.warmup = warmup
        self.t0 = t0
        self.window_start = warmup // 2
        self.chol = np.broadcast_to(np.linalg.cholesky(self.sd * cov0), shape + (d, d)).copy()
        self.n_factor_failures = 0
        self._reset(shape, d)

    def _reset(self, shape, d):
        self.count = 0
        self.mean = np.zeros(shape + (d,))
        self.m2 = np.zeros(shape + (d, d))

    def update(self, it, x):
        if it >= self.warmup:
            return
        if it == self.window_start:
            self._reset(x.shape[:-1], x.shape[-1])
        self.count += 1
        delta = x - self.mean
        self.mean += delta / self.count
        self.m2 += delta[..., :, None] * (x - self.mean)[..., None, :]
        if self.count >= self.t0:
            cov = self.m2 / (self.count - 1.0) + self.reg
            try:
                self.chol = np.linalg.cholesky(self.sd * cov)
            except np.linalg.LinAlgError:
                # Keep the previous proposal; the estimate is not yet positive definite.
                self.n_factor_failures += 1


def _check_start(x0, prior, lik, betas):
    log_t = _tempered(prior, lik, betas)
    if not np.all(np.isfinite(log_t)):
        bad = np.argwhere(~np.isfinite(log_t))
        raise SamplerError(f"starting points outside the support at indices {bad.tolist()}")
    return log_t


def _run_tempered_dram(density, x0, cov0, betas, n_draws, warmup, rng, dr_scale, adapt, eps,
                       thin, t0):
    """Core loop: DRAM at each of K inverse temperatures for m replicas, with swaps.

    x0: (m, K, d). Returns kept cold-chain draws and statistics.
    """
    m, k_temps, d = x0.shape
    betas = np.asarray(betas, dtype=float)
    cov0 = np.asarray(cov0, dtype=float)
    if cov0.shape != (d, d):
        raise ValueError(f"cov0 must be ({d}, {d})")
    if not 0.0 < dr_scale < 1.0:
        raise ValueError("dr_scale must be in (0, 1)")
    if t0 is None:
        t0 = max(2 * d, warmup // 20)
    x = x0.copy()
    prior, lik = density(x.reshape(-1, d))
    prior, lik = prior.reshape(m, k_temps), lik.reshape(m, k_temps)
    log_t = _check_start(x, prior, lik, betas)
    adapter = _Adapter((m, k_temps), cov0, warmup if adapt else 0, eps, t0)

    n_keep = n_draws // thin
    keep_x = np.empty((m, n_keep, d))
    keep_lp = np.empty((m, n_keep))
    keep_lik = np.empty((m, n_keep, k_temps))
    acc1 = np.zeros((m, k_temps))
    acc2 = np.zeros((m, k_temps))
    tried2 = np.zeros((m, k_temps))
    swap_try = np.zeros(max(k_temps - 1, 0))
    swap_acc = np.zeros(max(k_temps - 1, 0))
    n_total = warmup + n_draws
    j = 0
    for it in range(n_total):
        kept_phase = it >= warmup
        chol = adapter.chol
        # Stage one.
        z1 = rng.standard_normal((m, k_temps, d))
        y1 = x + np.einsum("mkij,mkj->mki", chol, z1)
        p1, l1 = density(y1.reshape(-1, d))
        p1, l1 = p1.reshape(m, k_temps), l1.reshape(m, k_temps)
        t1 = _tempered(p1, l1, betas)
        a1 = t1 - log_t
        accept = np.log(rng.random((m, k_temps))) < a1
        if kept_phase:
            acc1 += accept
        x[accept], prior[accept], lik[accept], log_t[accept] = (
            y1[accept], p1[accept], l1[accept], t1[accept])
        # Stage two for the rejected, with the proposal scaled by dr_scale.
        rej = ~accept
        if np.any(rej):
            xr, cr, y1r, t1r = x[rej], chol[rej], y1[rej], t1[rej]
            z2 = rng.standard_normal(xr.shape)
            y2 = xr + dr_scale * np.einsum("nij,nj->ni", cr, z2)
            p2, l2 = density(y2)
            t2 = _tempered(p2, l2, betas[np.nonzero(rej)[1]])
            log_a2 = _dr_log_alpha(log_t[rej], t1r, t2,
                                   _log_gauss_kernel(cr, y1r - xr), _log_gauss_kernel(cr, y1r - y2))
            ok2 = np.log(rng.random(log_a2.shape)) < log_a2
            idx = np.argwhere(rej)[ok2]
            if kept_phase:
                tried2 += rej
                np.add.at(acc2, (idx[:, 0], idx[:, 1]), 1.0)
            r, c = idx[:, 0], idx[:, 1]
            x[r, c], prior[r, c], lik[r, c], log_t[r, c] = y2[ok2], p2[ok2], l2[ok2], t2[ok2]
        # Swaps between neighbours, even pairs on even iterations and odd on odd.
        if k_temps > 1:
            lo = np.arange(it % 2, k_temps - 1, 2)
            if lo.size:
                hi = lo + 1
                log_s = (betas[lo] - betas[hi]) * (lik[:, hi] - lik[:, lo])
                do = np.log(rng.random(log_s.shape)) < log_s
                if kept_phase:
                    swap_try[lo] += m
                    swap_acc[lo] += do.sum(axis=0)
                rr, cc = np.nonzero(do)
                a_idx, b_idx = lo[cc], hi[cc]
                for arr in (x, prior, lik):
                    tmp = arr[rr, a_idx].copy()
                    arr[rr, a_idx] = arr[rr, b_idx]
                    arr[rr, b_idx] = tmp
                log_t = _tempered(prior, lik, betas)
        if adapt:
            adapter.update(it, x)
        if kept_phase and (it - warmup) % thin == thin - 1 and j < n_keep:
            keep_x[:, j] = x[:, 0]
            keep_lp[:, j] = log_t[:, 0]
            keep_lik[:, j] = lik
            j += 1
    rate = (acc1 + acc2) / max(n_draws, 1)
    info = {
        "betas": betas,
        "accept_rate_all": rate,
        "stage1_rate": acc1 / max(n_draws, 1),
        "stage2_rate": np.divide(acc2, tried2, out=np.zeros_like(acc2), where=tried2 > 0),
        "proposal_chol": adapter.chol.copy(),
        "adapt_factor_failures": adapter.n_factor_failures,
        "log_lik_ladder": keep_lik,
    }
    if k_temps > 1:
        info["swap_rate"] = np.divide(swap_acc, swap_try, out=np.zeros_like(swap_acc),
                                      where=swap_try > 0)
    return Chains(keep_x, keep_lp, density.n_evals, rate[:, 0], info)


def dram(log_prob, x0, cov0, n_draws, warmup, rng, *, dr_scale=0.2, adapt=True, eps=1e-6,
         thin=1, t0=None):
    """Delayed-rejection adaptive Metropolis on independent chains.

    log_prob: vectorized log density. x0: (chains, dim) starting points.
    cov0: (dim, dim) guess of the target covariance; the first proposal is
    2.4²/d · cov0. dr_scale: standard-deviation factor of the second-stage
    proposal relative to the first. With adapt=False the proposal stays at
    2.4²/d · cov0 throughout. Draws are kept after `warmup` iterations.
    """
    x0 = np.atleast_2d(np.asarray(x0, dtype=float))
    density = _Density(log_prob=log_prob)
    return _run_tempered_dram(density, x0[:, None, :], cov0, np.array([1.0]), n_draws, warmup,
                              rng, dr_scale, adapt, eps, thin, t0)


def parallel_tempering(x0, cov0, n_draws, warmup, rng, betas, *, log_prob=None, log_prior=None,
                       log_lik=None, dr_scale=0.2, adapt=True, eps=1e-6, thin=1, t0=None):
    """Parallel tempering over DRAM, for independent replicas.

    The tempered targets are p(x) L(x)^β with β from `betas` (β_0 = 1,
    decreasing, all > 0). Give log_prior and log_lik to temper only the
    likelihood, or log_prob to temper the whole density. x0: (replicas, dim),
    copied to every temperature, or (replicas, temps, dim). Each temperature
    adapts its own proposal. Returns the β = 1 draws; info["swap_rate"] holds
    the acceptance of swaps between neighbours and info["log_lik_ladder"] the
    log likelihood at every temperature, (replicas, draws, temps).
    """
    betas = np.asarray(betas, dtype=float)
    if betas.ndim != 1 or betas[0] != 1.0 or np.any(np.diff(betas) >= 0) or betas[-1] <= 0:
        raise ValueError("betas must start at 1, decrease strictly and stay positive")
    x0 = np.asarray(x0, dtype=float)
    if x0.ndim == 2:
        x0 = np.repeat(x0[:, None, :], betas.size, axis=1)
    if x0.ndim != 3 or x0.shape[1] != betas.size:
        raise ValueError("x0 must be (replicas, dim) or (replicas, temps, dim)")
    density = _Density(log_prob=log_prob, log_prior=log_prior, log_lik=log_lik)
    return _run_tempered_dram(density, x0, cov0, betas, n_draws, warmup, rng, dr_scale, adapt,
                              eps, thin, t0)


def _stretch_z(rng, a, n):
    """Draws from g(z) ∝ 1/√z on [1/a, a] by inversion."""
    return ((a - 1.0) * rng.random(n) + 1.0) ** 2 / a


def stretch(log_prob, x0, n_draws, warmup, rng, *, a=2.0, thin=1):
    """Affine-invariant ensemble sampler with the stretch move.

    x0: (walkers, dim), at least 2·dim walkers spanning all dimensions. Each
    iteration splits the walkers at random into two halves and moves each half
    with partners drawn from the other: Y = X_j + z (X_k − X_j), accepted with
    probability min(1, z^(d−1) π(Y)/π(X_k)). Walkers are returned as chains.
    """
    x = np.array(x0, dtype=float)
    if x.ndim != 2:
        raise ValueError("x0 must be (walkers, dim)")
    n_walk, d = x.shape
    if n_walk < 2 * d or n_walk % 2:
        raise ValueError("need an even number of walkers, at least 2 * dim")
    if np.linalg.matrix_rank(x - x.mean(axis=0)) < d:
        raise SamplerError("starting walkers do not span all dimensions")
    if a <= 1.0:
        raise ValueError("stretch scale a must exceed 1")
    density = _Density(log_prob=log_prob)
    _, lp = density(x)
    if not np.all(np.isfinite(lp)):
        raise SamplerError(f"starting walkers outside the support: {np.nonzero(~np.isfinite(lp))[0]}")
    n_keep = n_draws // thin
    keep_x = np.empty((n_walk, n_keep, d))
    keep_lp = np.empty((n_walk, n_keep))
    acc = np.zeros(n_walk)
    half = n_walk // 2
    j = 0
    for it in range(warmup + n_draws):
        perm = rng.permutation(n_walk)
        for s, other in ((perm[:half], perm[half:]), (perm[half:], perm[:half])):
            partner = x[other[rng.integers(0, other.size, s.size)]]
            z = _stretch_z(rng, a, s.size)
            y = partner + z[:, None] * (x[s] - partner)
            _, ly = density(y)
            log_r = (d - 1.0) * np.log(z) + ly - lp[s]
            ok = np.log(rng.random(s.size)) < log_r
            x[s[ok]], lp[s[ok]] = y[ok], ly[ok]
            if it >= warmup:
                acc[s] += ok
        if it >= warmup and (it - warmup) % thin == thin - 1 and j < n_keep:
            keep_x[:, j], keep_lp[:, j] = x, lp
            j += 1
    return Chains(keep_x, keep_lp, density.n_evals, acc / max(n_draws, 1), {"a": a})
