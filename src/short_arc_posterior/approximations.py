"""Approximations of the orbit posterior, to compare with the reference.

- `fit_least_squares` and `Laplace`: batch least squares (Levenberg–Marquardt
  on the whitened angle residuals) and the Gaussian it implies, written in
  attributable, Cartesian or equinoctial coordinates. The fit itself is the
  maximum-likelihood state whatever the coordinates. What changes is the set
  in which the uncertainty is taken to be Gaussian: N(q̂, (J_qᵀ J_q)⁻¹) with
  J_q the residual Jacobian in coordinates q. The prior is ignored, as in
  ordinary batch orbit determination.
- `admissible_mixture` and `update_mixture`: the admissible region as a
  uniform density in (ρ, ρ̇), approximated by a Gaussian mixture (after DeMars
  and Jah 2013), with the attributable Gaussian from the tracklet; later
  tracklets update each component by a Gauss–Newton MAP step and reweight it by
  its Laplace evidence.
- `importance_from_region`: importance sampling with (ρ, ρ̇) uniform over the
  region's box and the attributable from its conditional fit.
- `binned_kl`: KL divergence from the reference to an approximation on a grid
  in (ρ, ρ̇).

All states are x = (α, δ, α̇, δ̇, ρ, ρ̇) at the reference epoch unless stated.
See docs/models.md §11.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .admissible import Region, bounding_box
from .coordinates import (attributable_jacobian, attributable_to_cartesian,
                          cartesian_to_attributable_batch, cartesian_to_equinoctial,
                          cartesian_to_equinoctial_batch, equinoctial_jacobian,
                          equinoctial_to_cartesian_batch)
from .likelihood import Likelihood
from .measurement import wrap_pi
from .reference import ReferencePosterior, conditional_fit, frame_at, prescreen

__all__ = [
    "COORDINATES",
    "LeastSquaresFit",
    "fit_least_squares",
    "initial_guess",
    "Laplace",
    "GaussianMixture",
    "admissible_extent",
    "admissible_mixture",
    "update_mixture",
    "importance_from_region",
    "binned_kl",
]

COORDINATES = ("attributable", "cartesian", "equinoctial")
LOG_2PI = np.log(2.0 * np.pi)


# ---------------------------------------------------------------------------------------------
# Batch least squares and the Laplace approximation
# ---------------------------------------------------------------------------------------------


@dataclass
class LeastSquaresFit:
    x: np.ndarray          # (6,) maximum-likelihood state
    hess: np.ndarray       # (6, 6) J^T J at x, in attributable coordinates
    cost: float            # ½ |e|² at x
    converged: bool
    iterations: int


def _cost(lik, x):
    try:
        e = lik.residuals(x[None])[0]
    except Exception:   # noqa: BLE001 - a state that cannot be propagated counts as infinitely bad
        return np.inf
    c = 0.5 * float(e @ e)
    return c if np.isfinite(c) else np.inf


def fit_least_squares(lik: Likelihood, x0, max_iter: int = 200, tol: float = 1e-12) -> LeastSquaresFit:
    """Levenberg–Marquardt on the whitened residuals, in attributable coordinates.

    Damping is relative to the diagonal of JᵀJ (Marquardt), so the very different scales of the
    six coordinates do not matter. Converged when the step changes the cost by less than tol
    relative and its length under JᵀJ is below tol. Returns converged=False rather than raising
    when it is not: failure of the fit on a too-short arc is itself a result.
    """
    x = np.asarray(x0, dtype=float).copy()
    cost = _cost(lik, x)
    if not np.isfinite(cost):
        raise ValueError("the starting state cannot be propagated")
    lam = 1e-3
    converged = False
    it = 0
    for it in range(1, max_iter + 1):
        e, jac = lik.residuals_and_jacobian(x[None])
        e, jac = e[0], jac[0]
        h = jac.T @ jac
        g = jac.T @ e
        improved = False
        for _ in range(30):
            step = -np.linalg.solve(h + lam * np.diag(np.diag(h)), g)
            trial = x + step
            c = _cost(lik, trial)
            if c < cost:
                improved = True
                break
            lam *= 10.0
        if not improved:
            converged = True   # no descent direction left: at a minimum to rounding
            break
        small = (cost - c) <= tol * max(cost, 1.0) and float(step @ h @ step) < tol
        x, cost = trial, c
        lam = max(lam / 10.0, 1e-12)
        if small:
            converged = True
            break
    e, jac = lik.residuals_and_jacobian(x[None])
    return LeastSquaresFit(x=x, hess=jac[0].T @ jac[0], cost=cost, converged=converged, iterations=it)


def initial_guess(lik: Likelihood, region: Region, att4, n_grid: int = 400) -> np.ndarray:
    """Starting state for least squares: the best point of a profile sweep over the region's box.

    The range and range rate come from the profile fit (`reference.frame_at`) at the range with
    the highest profile likelihood; the attributable is the one fitted there.
    """
    box = bounding_box(np.asarray(att4, float), lik.ref_pos, lik.ref_vel, region)
    rho = np.linspace(box[0], box[1], n_grid)
    fr = frame_at(lik, region, att4, rho)
    ok = np.isfinite(fr.log_lik)
    if not np.any(ok):
        raise ValueError("the profile fit failed at every range")
    return fr.x[np.flatnonzero(ok)[np.argmax(fr.log_lik[ok])]].copy()


def _to_q(x, coords, site_pos, site_vel):
    """States x (N, 6) in coordinate set `coords`; rows that have no image are NaN."""
    if coords == "attributable":
        return np.array(x, dtype=float)
    r, v = attributable_to_cartesian(x, site_pos, site_vel)
    if coords == "cartesian":
        return np.concatenate([r, v], axis=-1)
    if coords == "equinoctial":
        return cartesian_to_equinoctial_batch(np.atleast_2d(r), np.atleast_2d(v))
    raise ValueError(f"unknown coordinates {coords!r}")


def _from_q(q, coords, site_pos, site_vel):
    """Inverse of `_to_q`; rows without a state are NaN."""
    if coords == "attributable":
        return np.array(q, dtype=float)
    if coords == "cartesian":
        r, v = q[:, :3], q[:, 3:]
    elif coords == "equinoctial":
        r, v = equinoctial_to_cartesian_batch(q)
    else:
        raise ValueError(f"unknown coordinates {coords!r}")
    out = np.full(q.shape, np.nan)
    ok = np.all(np.isfinite(r), axis=1)
    out[ok] = cartesian_to_attributable_batch(r[ok], v[ok], site_pos, site_vel)
    return out


def _unwrap_about(angle):
    """Angles shifted by multiples of 2π to lie within π of their circular mean."""
    c = np.angle(np.mean(np.exp(1j * angle)))
    return c + wrap_pi(angle - c)


def _factor(cov):
    """L with L Lᵀ = cov, through the Cholesky factor of the correlation matrix."""
    sd = np.sqrt(np.diag(cov))
    return sd[:, None] * np.linalg.cholesky(cov / np.outer(sd, sd))


def _inverse_factor(h):
    """L with L Lᵀ = H⁻¹, through the Cholesky factor of the diagonally scaled H.

    With D = diag(H)^½ and D⁻¹ H D⁻¹ = R Rᵀ, H⁻¹ = (D⁻¹ R⁻ᵀ)(D⁻¹ R⁻ᵀ)ᵀ. The scaling matters: the
    variances of the six coordinates span about 16 orders of magnitude, and inverting or factoring
    H or H⁻¹ directly loses the small directions to rounding.
    """
    d = np.sqrt(np.diag(h))
    r = np.linalg.cholesky(h / np.outer(d, d))
    return np.linalg.solve(r.T, np.eye(h.shape[0])) / d[:, None]


@dataclass
class Laplace:
    """Gaussian N(mean, L Lᵀ) in coordinates `coords`, from a least-squares fit.

    The factor L is kept instead of the covariance: in equinoctial elements the covariance can
    have a condition number near 1e20, beyond double precision, while A L_x stays accurate.
    """

    coords: str
    mean: np.ndarray
    factor: np.ndarray
    site_pos: np.ndarray
    site_vel: np.ndarray

    @property
    def cov(self) -> np.ndarray:
        return self.factor @ self.factor.T

    @classmethod
    def from_fit(cls, fit: LeastSquaresFit, coords: str, site_pos, site_vel) -> "Laplace":
        """N(q̂, (J_qᵀ J_q)⁻¹) with factor A L_x, where A = ∂q/∂x at the fit and L_x L_xᵀ = (J_xᵀ J_x)⁻¹.

        Raises ValueError if the fitted state has no image in `coords` (an unbound fit has no
        equinoctial elements).
        """
        if coords not in COORDINATES:
            raise ValueError(f"unknown coordinates {coords!r}")
        mean = _to_q(fit.x[None], coords, site_pos, site_vel)[0]
        if not np.all(np.isfinite(mean)):
            raise ValueError(f"the fitted state has no {coords} elements")
        if coords == "attributable":
            a = np.eye(6)
        else:
            a = attributable_jacobian(fit.x)
            if coords == "equinoctial":
                r, v = attributable_to_cartesian(fit.x, site_pos, site_vel)
                a = np.linalg.solve(equinoctial_jacobian(cartesian_to_equinoctial(r, v)), a)
        return cls(coords, mean, a @ _inverse_factor(fit.hess), np.asarray(site_pos, float),
                   np.asarray(site_vel, float))

    @classmethod
    def moment_matched(cls, x_draws, coords: str, site_pos, site_vel) -> "Laplace":
        """The Gaussian in `coords` with the mean and covariance of the draws' images there.

        This is the best Gaussian in q for a given posterior, so its distance from the posterior
        measures how Gaussian the posterior is in those coordinates. For numerical stability the
        images are first whitened by A L_x, with L_x the factor of the draws' covariance in x and
        A = ∂q/∂x at their mean; the covariance is estimated in that frame and mapped back.
        Angles (right ascension, mean longitude) are unwrapped about their circular mean.
        """
        x = np.array(x_draws, dtype=float)
        x[:, 0] = _unwrap_about(x[:, 0])
        q = _to_q(x, coords, site_pos, site_vel)
        if not np.all(np.isfinite(q)):
            raise ValueError(f"some draws have no {coords} elements")
        if coords == "equinoctial":
            q[:, 5] = _unwrap_about(q[:, 5])
        xm = x.mean(axis=0)
        lx = _factor(np.cov(x.T))
        if coords == "attributable":
            a = np.eye(6)
        else:
            a = attributable_jacobian(xm)
            if coords == "equinoctial":
                r, v = attributable_to_cartesian(xm, site_pos, site_vel)
                a = np.linalg.solve(equinoctial_jacobian(cartesian_to_equinoctial(r, v)), a)
        frame = a @ lx
        qm = q.mean(axis=0)
        u = np.linalg.solve(frame, (q - qm).T).T
        return cls(coords, qm, frame @ np.linalg.cholesky(np.cov(u.T)), np.asarray(site_pos, float),
                   np.asarray(site_vel, float))

    def sample_x(self, n: int, rng: np.random.Generator) -> np.ndarray:
        """n draws mapped to x; draws with no state (unbound equinoctial elements) are NaN rows."""
        return _from_q(self.mean + rng.standard_normal((n, 6)) @ self.factor.T, self.coords,
                       self.site_pos, self.site_vel)

    def mahalanobis2(self, x) -> np.ndarray:
        """Squared Mahalanobis distance of states x (N, 6) in this Gaussian's coordinates.

        Right ascension (attributable) and mean longitude (equinoctial) differences are wrapped.
        """
        d = _to_q(np.atleast_2d(x), self.coords, self.site_pos, self.site_vel) - self.mean
        if self.coords == "attributable":
            d[:, 0] = wrap_pi(d[:, 0])
        elif self.coords == "equinoctial":
            d[:, 5] = wrap_pi(d[:, 5])
        z = np.linalg.solve(self.factor, d.T)
        return np.sum(z * z, axis=0)


# ---------------------------------------------------------------------------------------------
# Admissible-region Gaussian mixture
# ---------------------------------------------------------------------------------------------


@dataclass
class GaussianMixture:
    """Mixture of Gaussians in x: weights (K,), means (K, 6), covariances (K, 6, 6)."""

    weights: np.ndarray
    means: np.ndarray
    covs: np.ndarray

    def sample_x(self, n: int, rng: np.random.Generator) -> np.ndarray:
        k = rng.choice(self.weights.size, size=n, p=self.weights)
        chol = np.linalg.cholesky(self.covs)
        return self.means[k] + np.einsum("nij,nj->ni", chol[k], rng.standard_normal((n, 6)))

    def log_density(self, x, batch: int = 512) -> np.ndarray:
        """log of the mixture density at states x (N, 6); right ascension differences wrapped."""
        x = np.atleast_2d(np.asarray(x, dtype=float))
        chol = np.linalg.cholesky(self.covs)
        log_det = 2.0 * np.sum(np.log(np.einsum("kii->ki", chol)), axis=1)
        chol_inv = np.linalg.inv(chol)
        out = np.empty(x.shape[0])
        for s in range(0, x.shape[0], batch):
            d = x[s:s + batch, None, :] - self.means[None]
            d[..., 0] = wrap_pi(d[..., 0])
            z = np.einsum("kij,nkj->nki", chol_inv, d)
            lp = (np.log(self.weights)[None] - 0.5 * np.sum(z * z, axis=-1) - 0.5 * log_det[None]
                  - 3.0 * LOG_2PI)
            m = lp.max(axis=1, keepdims=True)
            out[s:s + batch] = (m + np.log(np.sum(np.exp(lp - m), axis=1, keepdims=True)))[:, 0]
        return out


def admissible_extent(lik: Likelihood, region: Region, att4, n: int = 400):
    """(ρ range, ρ̇ range) of the admissible set at attributable att4, from an n × n scan of the
    region's bounding box, widened by one scan cell on each side."""
    box = bounding_box(np.asarray(att4, float), lik.ref_pos, lik.ref_vel, region)
    r = np.linspace(box[0], box[1], n)
    d = np.linspace(box[2], box[3], n)
    gr, gd = np.meshgrid(r, d, indexing="ij")
    pts = np.column_stack([np.tile(att4, (gr.size, 1)), gr.ravel(), gd.ravel()])
    inside = region.contains(pts, lik.ref_pos, lik.ref_vel).reshape(n, n)
    if not np.any(inside):
        raise ValueError("the admissible region is empty at this attributable")
    ri = np.flatnonzero(inside.any(axis=1))
    di = np.flatnonzero(inside.any(axis=0))
    dr, dd = r[1] - r[0], d[1] - d[0]
    return ((max(box[0], r[ri[0]] - dr), min(box[1], r[ri[-1]] + dr)),
            (max(box[2], d[di[0]] - dd), min(box[3], d[di[-1]] + dd)))


def admissible_mixture(lik: Likelihood, region: Region, att4, n_rho: int = 40, n_rhodot: int = 40,
                       fine: int = 10, width: float = 0.5, rho_range=None, rhodot_range=None) -> GaussianMixture:
    """Uniform density on the admissible (ρ, ρ̇) set, as a mixture of Gaussians on a lattice.

    The lattice spans the admissible set's extent (`admissible_extent`), not the region's whole
    bounding box: with a class prior the set can be a thin strip of the box. The set is found on a
    lattice `fine` times finer than the components, at the attributable
    `att4` (a fixed attributable, as in DeMars and Jah 2013). Each component sits at a cell
    centre with standard deviations `width` times the cell size (0.5 keeps the ripple of a
    lattice of Gaussians near 1%) and weight proportional to the admissible area in its cell.
    Its attributable part is the conditional fit at the cell centre, with covariance H⁻¹,
    independent of (ρ, ρ̇).
    """
    att4 = np.asarray(att4, float)
    if rho_range is None or rhodot_range is None:
        rho_range, rhodot_range = admissible_extent(lik, region, att4)
    r_edges = np.linspace(*rho_range, n_rho + 1)
    d_edges = np.linspace(*rhodot_range, n_rhodot + 1)
    dr, dd = r_edges[1] - r_edges[0], d_edges[1] - d_edges[0]
    fr = (np.arange(n_rho * fine) + 0.5) / (n_rho * fine) * (rho_range[1] - rho_range[0]) + rho_range[0]
    fd = (np.arange(n_rhodot * fine) + 0.5) / (n_rhodot * fine) * (rhodot_range[1] - rhodot_range[0]) + rhodot_range[0]
    gr, gd = np.meshgrid(fr, fd, indexing="ij")
    pts = np.column_stack([np.tile(att4, (gr.size, 1)), gr.ravel(), gd.ravel()])
    inside = region.contains(pts, lik.ref_pos, lik.ref_vel).reshape(n_rho, fine, n_rhodot, fine)
    frac = inside.mean(axis=(1, 3))
    ii, jj = np.nonzero(frac > 0)
    if ii.size == 0:
        raise ValueError("the admissible region is empty on this lattice")
    centres = np.column_stack([0.5 * (r_edges[ii] + r_edges[ii + 1]), 0.5 * (d_edges[jj] + d_edges[jj + 1])])
    fit = conditional_fit(lik, centres, att4, Region())   # attributable only; region not used here
    k = centres.shape[0]
    covs = np.zeros((k, 6, 6))
    covs[:, :4, :4] = np.linalg.inv(fit.hess)
    covs[:, 4, 4] = (width * dr) ** 2
    covs[:, 5, 5] = (width * dd) ** 2
    weights = frac[ii, jj]
    return GaussianMixture(weights=weights / weights.sum(), means=fit.x, covs=covs)


def update_mixture(gm: GaussianMixture, lik, max_iter: int = 50, tol: float = 1e-12) -> GaussianMixture:
    """Condition each component on the observations in `lik` and reweight by its evidence.

    Per component: Gauss–Newton (step halving) for the MAP of ½|e(x)|² + ½ (x − m)ᵀ P⁻¹ (x − m),
    posterior covariance (JᵀJ + P⁻¹)⁻¹, and log evidence by the Laplace formula
    log L(x̂) + log N(x̂; m, P) + 3 log 2π + ½ log det Σ, which is exact for a linear model.
    """
    k = gm.weights.size
    x = gm.means.copy()
    prec = np.linalg.inv(gm.covs)

    def objective(xx):
        e = lik.residuals(xx)
        d = xx - gm.means
        return 0.5 * (np.einsum("nk,nk->n", e, e) + np.einsum("ni,nij,nj->n", d, prec, d))

    active = np.ones(k, dtype=bool)
    for _ in range(max_iter):
        idx = np.flatnonzero(active)
        if idx.size == 0:
            break
        e, jac = lik.residuals_and_jacobian(x[idx])
        h = np.einsum("nki,nkj->nij", jac, jac) + prec[idx]
        g = np.einsum("nki,nk->ni", jac, e) + np.einsum("nij,nj->ni", prec[idx], x[idx] - gm.means[idx])
        step = -np.linalg.solve(h, g[..., None])[..., 0]
        cur = objective(x)[idx]
        lam = np.ones(idx.size)
        for _ in range(30):
            trial = x.copy()
            trial[idx] += lam[:, None] * step
            worse = objective(trial)[idx] > cur * (1.0 + 1e-12) + 1e-12
            if not np.any(worse):
                break
            lam = np.where(worse, 0.5 * lam, lam)
        x[idx] += lam[:, None] * step
        done = lam ** 2 * np.einsum("ni,nij,nj->n", step, h, step) < tol
        active[idx[done]] = False
    e, jac = lik.residuals_and_jacobian(x)
    h = np.einsum("nki,nkj->nij", jac, jac) + prec
    post_cov = np.linalg.inv(h)
    d = x - gm.means
    log_lik = -0.5 * np.einsum("nk,nk->n", e, e) + lik.log_norm
    _, logdet_p = np.linalg.slogdet(gm.covs)
    _, logdet_s = np.linalg.slogdet(post_cov)
    log_prior = -0.5 * np.einsum("ni,nij,nj->n", d, prec, d) - 3.0 * LOG_2PI - 0.5 * logdet_p
    log_ev = log_lik + log_prior + 3.0 * LOG_2PI + 0.5 * logdet_s
    lw = np.log(gm.weights) + log_ev
    w = np.exp(lw - lw.max())
    return GaussianMixture(weights=w / w.sum(), means=x, covs=0.5 * (post_cov + np.swapaxes(post_cov, 1, 2)))


# ---------------------------------------------------------------------------------------------
# Importance sampling from the admissible region
# ---------------------------------------------------------------------------------------------


def importance_from_region(lik: Likelihood, region: Region, att4, n: int, rng: np.random.Generator,
                           rho_range=None, rhodot_range=None) -> dict:
    """Importance sampling of the posterior with a proposal built from the region alone.

    (ρ, ρ̇) uniform over the region's bounding box, then the attributable from N(â, H⁻¹) of
    its conditional fit at that (ρ, ρ̇). Target L(x) 1{admissible}, so the mean weight is the
    same normalizer as the reference's. Draws that fail the closed-form screen on a get weight 0
    without a fit (the reference makes the same cut). Returns the states (the attributable is NaN
    for screened-out draws), normalized weights, log Z and its standard error, and the effective
    sample size.
    """
    att4 = np.asarray(att4, float)
    if rho_range is None or rhodot_range is None:
        box = bounding_box(att4, lik.ref_pos, lik.ref_vel, region)
        rho_range = rho_range or box[:2]
        rhodot_range = rhodot_range or box[2:]
    rr = np.column_stack([rng.uniform(*rho_range, n), rng.uniform(*rhodot_range, n)])
    log_q1 = -np.log((rho_range[1] - rho_range[0]) * (rhodot_range[1] - rhodot_range[0]))
    # Only draws that pass the closed-form screen on a (class bounds widened by 2%, at att4) get
    # an attributable; the rest are taken as inadmissible, as in the reference posterior.
    screened = np.flatnonzero(prescreen(att4, rr, lik, region))
    x = np.full((n, 6), np.nan)
    x[:, 4:] = rr
    log_w = np.full(n, -np.inf)
    if screened.size:
        fit = conditional_fit(lik, rr[screened], att4, Region())
        chol = np.linalg.cholesky(fit.hess)
        xi = rng.standard_normal((screened.size, 4))
        xs = fit.x.copy()
        xs[:, :4] += np.linalg.solve(np.swapaxes(chol, 1, 2), xi[..., None])[..., 0]
        _, logdet = np.linalg.slogdet(fit.hess)
        log_q2 = -2.0 * LOG_2PI + 0.5 * logdet - 0.5 * np.sum(xi * xi, axis=1)
        inside = region.contains(xs, lik.ref_pos, lik.ref_vel)
        log_target = np.full(screened.size, -np.inf)
        log_target[inside] = lik.log_likelihood(xs[inside])
        x[screened] = xs
        log_w[screened] = log_target - log_q1 - log_q2
    if not np.any(np.isfinite(log_w)):
        return {"x": x, "weights": np.zeros(n), "log_z": -np.inf, "log_z_se": np.inf, "ess": 0.0}
    m = np.max(log_w)
    w = np.exp(log_w - m)
    mean_w = w.mean()
    wn = w / w.sum()
    return {
        "x": x,
        "weights": wn,
        "log_z": float(np.log(mean_w) + m),
        "log_z_se": float(w.std(ddof=1) / (mean_w * np.sqrt(n))),
        "ess": float(1.0 / np.sum(wn ** 2)),
    }


# ---------------------------------------------------------------------------------------------
# KL divergence on a grid
# ---------------------------------------------------------------------------------------------


def binned_kl(ref: ReferencePosterior, rr, weights=None, n_bins: int = 60, k_sd: float = 6.0) -> float:
    """KL(reference ‖ approximation) between (ρ, ρ̇) histograms on an n_bins × n_bins grid.

    The grid spans the reference mean ± k_sd standard deviations. Reference bin masses use its
    4 × 4 points per cell; approximation masses are the (weighted) fraction of its draws rr
    (N, 2) in each bin. Draws that fall outside the grid, or that have no state (NaN), count in
    the total but in no bin. Every approximation bin gets half a pseudo-draw added, so the result is
    finite. It is at most log(2N): beyond about that, the two have
    almost no mass in common. Binning can only lower a KL divergence, so this is a lower bound
    on the divergence between the continuous marginals, up to Monte Carlo error.
    """
    pts, pw = ref._points()
    mean = pw @ pts
    sd = np.sqrt(pw @ (pts - mean) ** 2)
    edges = [np.linspace(mean[i] - k_sd * sd[i], mean[i] + k_sd * sd[i], n_bins + 1) for i in range(2)]
    p, _, _ = np.histogram2d(pts[:, 0], pts[:, 1], bins=edges, weights=pw)
    p = p / p.sum()
    rr = np.asarray(rr, float)
    w = np.ones(rr.shape[0]) if weights is None else np.asarray(weights, float)
    ok = np.all(np.isfinite(rr), axis=1)
    w_total = w.sum()
    q, _, _ = np.histogram2d(rr[ok, 0], rr[ok, 1], bins=edges, weights=w[ok])
    w_bar = w_total / rr.shape[0]
    q = (q + 0.5 * w_bar) / (w_total + 0.5 * w_bar * q.size)
    sel = p > 0
    return float(np.sum(p[sel] * np.log(p[sel] / q[sel])))
