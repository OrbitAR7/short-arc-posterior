"""The six-dimensional orbit posterior as a target for the samplers.

The state is x = (alpha, delta, alpha_dot, delta_dot, rho, rho_dot) at the
observations' reference epoch. The posterior is

    pi(x) ∝ L(x) 1{x admissible},

flat in these coordinates on the region (`admissible`), the same target the
reference posterior integrates. The samplers work in standardized coordinates
u = (x - center) / scale; the map is linear, so the density in u differs by a
constant only.

Starting points come from a tempered profile of the likelihood along the
range axis, spread wider than the posterior so that R-hat can detect chains
that have not mixed. They use no information from the reference posterior.
See docs/models.md §10.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from . import samplers
from .admissible import Region, bounding_box
from .diagnostics import mcse_mean
from .likelihood import Likelihood
from .reference import ReferencePosterior, conditional_fit, frame_at

__all__ = [
    "OrbitPosterior",
    "Standardizer",
    "starting_points",
    "SamplerSettings",
    "sample_posterior",
    "marginal_agreement",
]

PARAMS = ("alpha", "delta", "alpha_dot", "delta_dot", "rho", "rho_dot")


class OrbitPosterior:
    """Prior, likelihood and posterior log densities for batches of states x (N, 6)."""

    def __init__(self, lik: Likelihood, region: Region):
        self.lik = lik
        self.region = region

    def log_prior(self, x):
        """0 inside the region, -inf outside (the prior is flat in x)."""
        inside = self.region.contains(x, self.lik.ref_pos, self.lik.ref_vel)
        return np.where(inside, 0.0, -np.inf)

    def log_lik(self, x):
        return self.lik.log_likelihood(x)

    def log_prob(self, x):
        """log L + log prior; the likelihood is evaluated only inside the region."""
        x = np.atleast_2d(x)
        out = self.log_prior(x)
        ok = np.isfinite(out)
        if np.any(ok):
            out[ok] = self.lik.log_likelihood(x[ok])
        return out


@dataclass(frozen=True)
class Standardizer:
    """x = center + scale * u, with per-coordinate scales."""

    center: np.ndarray
    scale: np.ndarray

    def to_x(self, u):
        return self.center + self.scale * np.asarray(u, dtype=float)

    def to_u(self, x):
        return (np.asarray(x, dtype=float) - self.center) / self.scale

    def wrap(self, fun):
        """A log density in x as one in u."""
        return lambda u: fun(self.to_x(u))


def starting_points(post: OrbitPosterior, att4, n: int, rng: np.random.Generator, rho_range=None,
                    n_grid: int = 400, k_sigma: float = 3.0, temper: float = 0.1,
                    max_rounds: int = 20) -> np.ndarray:
    """n admissible states with finite likelihood, spread over the posterior and beyond.

    1. On a grid of ranges, the profile fit gives the range-rate ridge ρ̇*(ρ), its conditional
       standard deviation s(ρ) and the profile log-likelihood ℓ(ρ). The band ρ̇* ± k s is cut
       to each class branch of the region (`reference.frame_at`).
    2. Grid cells are drawn with probability ∝ exp(temper · (ℓ − max ℓ)) × band width. With
       temper = 0.1 a Gaussian profile is widened by √10. Range is jittered across the cell and
       range rate drawn uniformly in the band.
    3. Candidates outside the region (checked with the attributable fitted at the nearest grid
       range, which costs no likelihood evaluation) are discarded; the bands follow only the
       bounds on a, and near an eccentricity bound few candidates survive. For each survivor the
       attributable is fitted at its (ρ, ρ̇) and perturbed by its conditional covariance; if the
       perturbation leaves the region the fitted attributable is kept instead.

    Step 1 runs twice. The first pass starts from `att4`, the polynomial attributable. The
    second places the class branches with the attributable that the first pass fitted at each
    range, because on long arcs of nearby objects the polynomial can be off by degrees, which
    misplaces the branches.
    """
    lik, region = post.lik, post.region
    att4 = np.asarray(att4, dtype=float)
    fixed_range = rho_range is not None

    def grid(a4):
        rr = rho_range if fixed_range else bounding_box(a4, lik.ref_pos, lik.ref_vel, region)[:2]
        return rr, np.linspace(rr[0], rr[1], n_grid)

    box, rho = grid(att4)
    fr = frame_at(lik, region, att4, rho, k_sigma=k_sigma)
    if not np.any(np.isfinite(fr.log_lik)):
        raise samplers.SamplerError("the profile fit failed at every range")
    best = fr.x[np.nanargmax(np.where(np.isfinite(fr.log_lik), fr.log_lik, np.nan)), :4]
    if not fixed_range:
        box, rho = grid(best)
        fr = frame_at(lik, region, best, rho, k_sigma=k_sigma)
    fitted = np.isfinite(fr.log_lik)
    att_k = np.where(fitted[:, None], fr.x[:, :4], best)
    fr = frame_at(lik, region, att_k, rho, x_init=fr.x, k_sigma=k_sigma)
    rho_range = box
    step = rho[1] - rho[0]
    cells, logw = [], []
    for b in range(len(fr.lo)):
        ok = np.isfinite(fr.lo[b]) & np.isfinite(fr.log_lik)
        for k in np.flatnonzero(ok):
            cells.append((b, k))
            logw.append(fr.log_lik[k])
    if not cells:
        raise samplers.SamplerError("no range has an admissible range rate and a finite likelihood")
    cells = np.array(cells)
    logw = np.array(logw)
    width = np.array([fr.hi[b][k] - fr.lo[b][k] for b, k in cells])
    logw = temper * (logw - logw.max()) + np.log(width)
    p = np.exp(logw - logw.max())
    p /= p.sum()
    out = []
    for _ in range(max_rounds):
        m = 200 * n
        pick = cells[rng.choice(len(cells), size=m, p=p)]
        b, k = pick[:, 0], pick[:, 1]
        r = np.clip(rho[k] + (rng.random(m) - 0.5) * step, rho_range[0], rho_range[1])
        lo = np.array([fr.lo[bb][kk] for bb, kk in zip(b, k)])
        hi = np.array([fr.hi[bb][kk] for bb, kk in zip(b, k)])
        rd = lo + rng.random(m) * (hi - lo)
        # Screen against the full region (eccentricity and perigee too, which the bands do not
        # follow) with the attributable fitted at the nearest grid range; no likelihood needed.
        cand = np.column_stack([fr.x[k, :4], r, rd])
        keep = np.flatnonzero(region.contains(cand, lik.ref_pos, lik.ref_vel))[:4 * n]
        if keep.size == 0:
            continue
        fit = conditional_fit(lik, cand[keep, 4:], cand[keep, :4], region)
        chol = np.linalg.cholesky(fit.hess)
        xi = rng.standard_normal((keep.size, 4))
        x = fit.x.copy()
        x[:, :4] += np.linalg.solve(np.swapaxes(chol, 1, 2), xi[..., None])[..., 0]
        lp = post.log_prob(x)
        # Where the perturbed attributable leaves the region, keep the fitted one if it is inside.
        bad = ~np.isfinite(lp)
        x[bad] = fit.x[bad]
        lp[bad] = post.log_prob(fit.x[bad]) if np.any(bad) else lp[bad]
        out.extend(x[np.isfinite(lp)])
        if len(out) >= n:
            return np.array(out[:n])
    raise samplers.SamplerError(f"found only {len(out)} admissible starting points of {n}")


@dataclass(frozen=True)
class SamplerSettings:
    """Run lengths and sizes. chains: DRAM chains and tempering replicas."""

    warmup: int = 10_000
    draws: int = 20_000
    chains: int = 4
    walkers: int = 32
    temps: int = 4
    beta_min: float = 0.1
    thin: int = 1


def _scales(post: OrbitPosterior, starts):
    """Center and scale from the starting points: attributable scales from (J_aᵀ J_a)⁻¹ of the
    residuals at the starts (the attributable's conditional covariance where the start fits the
    data), range and range-rate scales from the spread of the starts. No fit is needed, so this
    also works for starts that do not fit all the data (two-tracklet runs started from the first
    tracklet's posterior)."""
    _, jac = post.lik.residuals_and_jacobian(starts)
    j4 = jac[..., :4]
    cov4 = np.linalg.inv(np.einsum("nki,nkj->nij", j4, j4))
    sd4 = np.sqrt(np.median(np.einsum("nii->ni", cov4), axis=0))
    sd2 = starts[:, 4:].std(axis=0)
    scale = np.concatenate([sd4, np.maximum(sd2, 1e-9 * np.abs(starts[:, 4:]).mean(axis=0) + 1e-12)])
    return Standardizer(center=starts.mean(axis=0), scale=scale)


def sample_posterior(post: OrbitPosterior, att4, sampler: str, rng: np.random.Generator,
                     settings: SamplerSettings = SamplerSettings(), rho_range=None,
                     starts=None) -> samplers.Chains:
    """Run one of "dram", "stretch" or "tempering" on the posterior; draws returned in x.

    `starts` (at least as many rows as chains or walkers, and at least 12) replaces the starting
    points from `starting_points`, for example draws from a one-tracklet posterior when sampling
    a two-tracklet one. The info dict gains "starts" (x) and "standardizer".
    """
    n_start = settings.walkers if sampler == "stretch" else settings.chains
    if starts is None:
        starts = starting_points(post, att4, max(n_start, 12), rng, rho_range=rho_range)
    else:
        starts = np.asarray(starts, dtype=float)
        if starts.shape[0] < max(n_start, 12) or not np.all(np.isfinite(post.log_prob(starts))):
            raise samplers.SamplerError("starts must be at least max(chains, 12) states inside the region")
    std = _scales(post, starts)
    u0 = std.to_u(starts[:n_start])
    cov0 = 0.25 * np.eye(6)
    if sampler == "dram":
        ch = samplers.dram(std.wrap(post.log_prob), u0, cov0, settings.draws, settings.warmup, rng,
                           thin=settings.thin)
    elif sampler == "stretch":
        ch = samplers.stretch(std.wrap(post.log_prob), u0, settings.draws, settings.warmup, rng,
                              thin=settings.thin)
    elif sampler == "tempering":
        betas = samplers.geometric_ladder(settings.temps, settings.beta_min)
        ch = samplers.parallel_tempering(u0, cov0, settings.draws, settings.warmup, rng, betas,
                                         log_prior=std.wrap(post.log_prior),
                                         log_lik=std.wrap(post.log_lik), thin=settings.thin)
    else:
        raise ValueError(f"unknown sampler {sampler!r}")
    ch.samples = std.to_x(ch.samples)
    ch.info["starts"] = starts[:n_start]
    ch.info["standardizer"] = std
    return ch


@dataclass
class Agreement:
    """Sampler marginals of (ρ, ρ̇) against the reference, as z-scores in Monte Carlo errors."""

    bin_z: np.ndarray        # (2, n_bins): per bin, (sampler fraction − reference probability) / MCSE
    mean_z: np.ndarray       # (2,)
    var_z: np.ndarray        # (2,)
    ref_mean: np.ndarray
    ref_sd: np.ndarray
    mean: np.ndarray
    sd: np.ndarray
    extras: dict = field(default_factory=dict)

    @property
    def max_abs_z(self) -> float:
        return float(np.max(np.abs(np.concatenate([self.bin_z.ravel(), self.mean_z, self.var_z]))))


def _weighted_quantiles(x, w, q):
    order = np.argsort(x)
    c = np.cumsum(w[order])
    c /= c[-1]
    return np.interp(q, c, x[order])


def marginal_agreement(samples, ref: ReferencePosterior, n_bins: int = 10) -> Agreement:
    """Compare the (ρ, ρ̇) marginals of draws (chains, draws, 6) with the reference.

    Bins are the reference deciles (n_bins = 10). The reference probability of each bin is
    computed exactly for ρ and from 4 × 4 points per cell for ρ̇ (`ReferencePosterior.marginal`).
    Each sampler fraction is the mean of an indicator chain, with its MCSE from that chain's
    ESS. Means and variances are compared the same way.
    """
    pts, w = ref._points()
    ref_mean = w @ pts
    ref_var = w @ (pts - ref_mean) ** 2
    q = np.arange(1, n_bins) / n_bins
    bin_z = np.empty((2, n_bins))
    mean_z, var_z = np.empty(2), np.empty(2)
    for axis in range(2):
        col = samples[..., 4 + axis]
        inner = _weighted_quantiles(pts[:, axis], w, q)
        lo = min(col.min(), ref.cell_lo[:, 0].min() if axis == 0 else pts[:, 1].min()) - 1.0
        hi = max(col.max(), ref.cell_hi[:, 0].max() if axis == 0 else pts[:, 1].max()) + 1.0
        edges = np.concatenate([[lo], inner, [hi]])
        p_ref = ref.marginal(axis, edges)
        for k in range(n_bins):
            ind = ((col >= edges[k]) & (col < edges[k + 1])).astype(float)
            bin_z[axis, k] = (ind.mean() - p_ref[k]) / mcse_mean(ind)
        c = col - ref_mean[axis]
        mean_z[axis] = c.mean() / mcse_mean(c)
        var_z[axis] = ((c ** 2).mean() - ref_var[axis]) / mcse_mean(c ** 2)
    flat = samples[..., 4:].reshape(-1, 2)
    return Agreement(bin_z=bin_z, mean_z=mean_z, var_z=var_z, ref_mean=ref_mean,
                     ref_sd=np.sqrt(ref_var), mean=flat.mean(axis=0), sd=flat.std(axis=0))
