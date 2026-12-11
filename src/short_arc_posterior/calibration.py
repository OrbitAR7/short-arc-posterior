"""Simulation-based calibration of the samplers (Talts et al. 2018).

For each replicate: draw a state from the prior, simulate a tracklet from it,
run a sampler on the resulting posterior, keep L draws spread evenly through
the run, and record the rank of the true value among them for each
coordinate. If the sampler draws from the exact posterior, every rank is
uniform on {0, ..., L}. Ranks are pooled into bins and tested against the
uniform distribution by a χ² test.

Exact draws from the prior (`sample_prior`) use rejection. The prior is flat
in x = (α, δ, α̇, δ̇, ρ, ρ̇) on the region. At fixed (α, δ, ρ) the map from
(α̇, δ̇, ρ̇) to the inertial velocity v is linear with determinant ρ² cos δ, so
the prior density in (α, δ, ρ, v) is proportional to 1 / (ρ² cos δ) on the
region. Proposals are uniform in a box in (α, δ, ρ) and uniform in a shell of
velocities containing every admissible speed, and are accepted with
probability (ρ_lo² cos δ_max) / (ρ² cos δ) if admissible.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import stats

from .admissible import Region
from .constants import MU_EARTH
from .coordinates import _los_basis
from .measurement import wrap_pi

__all__ = ["prior_bounds", "sample_prior", "cartesian_to_attributable_batch", "ranks",
           "thin_evenly", "rank_chi2"]


@dataclass(frozen=True)
class PriorBounds:
    """Box in (ρ, |v|) containing the region, for one site position."""

    rho_lo: float
    rho_hi: float
    v_lo: float
    v_hi: float


def prior_bounds(region: Region, site_pos, mu: float = MU_EARTH) -> PriorBounds:
    """Range and speed bounds that contain every admissible state.

    Geocentric radius r lies between r_min = max(rp_min, a_min (1 − e_max)) and
    r_max = a_max (1 + e_max), so ρ ∈ [r_min − |R|, r_max + |R|]. The speed follows from the
    vis-viva equation, v² = μ (2/r − 1/a), at the extreme r and a.
    """
    rs = float(np.linalg.norm(site_pos))
    r_min = max(region.rp_min, region.a_min * (1.0 - region.e_max))
    r_max = region.a_max * (1.0 + region.e_max)
    rho_lo = r_min - rs
    if rho_lo <= 0.0:
        raise ValueError("the region allows states at or below the site's radius")
    v_hi = np.sqrt(mu * (2.0 / r_min - 1.0 / region.a_max))
    v2_lo = mu * (2.0 / r_max - 1.0 / region.a_min) if region.a_min > 0 else 0.0
    return PriorBounds(rho_lo, r_max + rs, np.sqrt(max(v2_lo, 0.0)), float(v_hi))


def cartesian_to_attributable_batch(r, v, site_pos, site_vel) -> np.ndarray:
    """Vectorized inverse of `coordinates.attributable_to_cartesian`; r, v: (N, 3) -> (N, 6)."""
    rho_vec = np.asarray(r, float) - np.asarray(site_pos, float)
    w = np.asarray(v, float) - np.asarray(site_vel, float)
    rho = np.linalg.norm(rho_vec, axis=1)
    al = np.mod(np.arctan2(rho_vec[:, 1], rho_vec[:, 0]), 2.0 * np.pi)
    de = np.arctan2(rho_vec[:, 2], np.hypot(rho_vec[:, 0], rho_vec[:, 1]))
    u, u_a, u_d, *_ = _los_basis(al, de)
    rhod = np.sum(u * w, axis=1)
    ald = np.sum(u_a * w, axis=1) / (rho * np.cos(de) ** 2)
    ded = np.sum(u_d * w, axis=1) / rho
    return np.column_stack([al, de, ald, ded, rho, rhod])


def sample_prior(region: Region, site_pos, site_vel, n: int, rng: np.random.Generator,
                 batch: int = 200_000, max_batches: int = 5_000) -> np.ndarray:
    """n exact draws from the prior flat in x on `region`, which must be proper.

    Returns (n, 6) states. Raises RuntimeError if max_batches proposals of size batch do not
    yield n draws.
    """
    if not region.proper:
        raise ValueError("the prior is improper without a declination limit (Region.dec_max)")
    site_pos = np.asarray(site_pos, float)
    b = prior_bounds(region, site_pos)
    cos_max = np.cos(region.dec_max)
    out = []
    count = 0
    for _ in range(max_batches):
        al = rng.random(batch) * 2.0 * np.pi
        de = (2.0 * rng.random(batch) - 1.0) * region.dec_max
        rho = b.rho_lo + rng.random(batch) * (b.rho_hi - b.rho_lo)
        keep = rng.random(batch) < (b.rho_lo ** 2 * cos_max) / (rho ** 2 * np.cos(de))
        al, de, rho = al[keep], de[keep], rho[keep]
        m = al.size
        speed = (b.v_lo ** 3 + rng.random(m) * (b.v_hi ** 3 - b.v_lo ** 3)) ** (1.0 / 3.0)
        direction = rng.standard_normal((m, 3))
        direction /= np.linalg.norm(direction, axis=1, keepdims=True)
        u = _los_basis(al, de)[0]
        r = site_pos + rho[:, None] * u
        x = cartesian_to_attributable_batch(r, speed[:, None] * direction, site_pos, site_vel)
        x = x[region.contains(x, site_pos, site_vel)]
        out.append(x)
        count += x.shape[0]
        if count >= n:
            return np.concatenate(out)[:n]
    raise RuntimeError(f"only {count} prior draws of {n} after {max_batches} batches")


def thin_evenly(samples, n_keep: int) -> np.ndarray:
    """n_keep draws spread evenly over the chains of samples (chains, draws, dim)."""
    flat = samples.reshape(-1, samples.shape[-1])
    if flat.shape[0] < n_keep:
        raise ValueError("fewer draws than requested")
    idx = np.round(np.linspace(0, flat.shape[0] - 1, n_keep)).astype(int)
    return flat[idx]


def ranks(truth, draws) -> np.ndarray:
    """Rank of the true value among the draws for each coordinate: #{draw < truth}.

    Right ascension (coordinate 0) is compared on the circle, through the wrapped difference.
    """
    diff = np.asarray(draws, float) - np.asarray(truth, float)
    diff[:, 0] = wrap_pi(diff[:, 0])
    return np.sum(diff < 0.0, axis=0)


def rank_chi2(rank_values, n_draws: int, n_bins: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """χ² test of uniform ranks on {0, ..., n_draws}, pooled into n_bins equal bins.

    n_draws + 1 must be divisible by n_bins. rank_values: (replicates, dim). Returns the bin
    counts (n_bins, dim), the χ² statistics (dim,) and their p-values (dim,).
    """
    if (n_draws + 1) % n_bins:
        raise ValueError("n_draws + 1 must be a multiple of n_bins")
    rank_values = np.atleast_2d(rank_values)
    per = (n_draws + 1) // n_bins
    counts = np.stack([np.bincount(col // per, minlength=n_bins) for col in rank_values.T], axis=1)
    expected = rank_values.shape[0] / n_bins
    chi2 = np.sum((counts - expected) ** 2 / expected, axis=0)
    return counts, chi2, stats.chi2.sf(chi2, n_bins - 1)


def run_replicate(x_true, region: Region, duration: float, n_obs: int, sigma: float, sampler: str,
                  settings, rng: np.random.Generator, n_keep: int = 99) -> dict:
    """One calibration replicate from a given prior draw x_true at t = 0 for the generic site.

    Simulates one tracklet of n_obs angles over `duration` s centred on t = 0, runs `sampler`
    with `settings` (`posterior.SamplerSettings`) and returns the ranks of x_true among n_keep
    evenly spaced draws, with the run's largest R-hat, smallest bulk ESS and evaluation count.
    """
    import time

    from .coordinates import attributable_to_cartesian
    from .diagnostics import summary
    from .likelihood import Likelihood
    from .observations import fit_attributable, simulate, tracklet_times
    from .posterior import OrbitPosterior, sample_posterior
    from .site import GENERIC_SITE

    t0 = time.perf_counter()
    rs, vs = GENERIC_SITE.state(0.0)
    r, v = attributable_to_cartesian(x_true, rs, vs)
    obs = simulate(r, v, 0.0, [tracklet_times(0.0, duration, n_obs)], GENERIC_SITE, sigma, rng)
    lik = Likelihood(obs)
    post = OrbitPosterior(lik, region)
    ch = sample_posterior(post, fit_attributable(obs), sampler, rng, settings)
    s = summary(ch.samples)
    return {
        "ranks": ranks(x_true, thin_evenly(ch.samples, n_keep)),
        "rhat_max": float(np.max(s["rhat"])),
        "ess_min": float(np.min(s["ess_bulk"])),
        "n_evals": int(ch.n_evals),
        "seconds": time.perf_counter() - t0,
    }
