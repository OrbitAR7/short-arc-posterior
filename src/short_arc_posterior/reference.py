"""Reference posterior on (range, range rate), and an importance-sampling check of it.

Units: km, km/s, rad, s.

For each (rho, rho_dot) the attributable a = (alpha, delta, alpha_dot, delta_dot) is fitted by
Gauss-Newton, and the posterior is marginalized over a with the Laplace approximation:

    m(rho, rho_dot) = L(a_hat) (2 pi)^2 det(H)^(-1/2) P(admissible | rho, rho_dot),

with H = J_a^T J_a the Gauss-Newton Hessian of the whitened residuals with respect to a, and
P(admissible | rho, rho_dot) the probability that a ~ N(a_hat, H^-1) gives an admissible state.
The prior is uniform, so m is proportional to the marginal posterior density. For short arcs
the residuals are nearly linear in a over its posterior spread (arcseconds), which is when
the Laplace step is accurate; the importance-sampling check below measures how accurate it is.

P(admissible) matters near the region's boundary. A first version used the indicator at a_hat.
On a two-minute GEO tracklet with the GEO class prior that gave the same total mass (smoothing a
boundary by a narrow Gaussian moves mass across it without changing the total), but it cut the
(rho, rho_dot) marginal off sharply where the true marginal tapers. Importance sampling with that
grid as proposal then missed the states beyond the cut, and its evidence came out 1.7% low. Each
constraint function c (energy for the semi-major-axis bounds, eccentricity, perigee radius) is
linearized over the attributable's spread, c ~ N(c(a_hat), g^T H^-1 g) with g a central
difference using steps of one posterior standard deviation, and the per-constraint
probabilities are multiplied. The product is exact when one constraint is near its bound and
approximate where two are (corners of the region, which carry little mass).

m is integrated on bands that follow the posterior's geometry (see `build_reference`): for each
branch of the class prior's closed-form range-rate set, a band around the conditional mode of
rho_dot given rho, on the range intervals where the profile likelihood is within 50 nats of its
best value. Inside each band an adaptive quadtree in (rho, z) splits a cell when its midpoint and
corner-average mass estimates differ by more than tol times the current total. Cell corners lie
on an integer lattice so neighbouring cells share evaluations exactly. docs/models.md section 8
records why a fixed grid was not enough.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from scipy.special import log_ndtr, ndtr

from .admissible import Region, energy_closed_form, energy_coefficients, orbit_size_shape
from .constants import MU_EARTH
from .coordinates import attributable_to_cartesian
from .likelihood import Likelihood

LOG_2PI = np.log(2.0 * np.pi)


#: Version of the reference construction. Change it whenever a change to this module alters the
#: reference posterior it builds; the study scripts' cache of references is keyed on it.
REFERENCE_VERSION = "2026-12-12"


class ReferencePosteriorError(RuntimeError):
    """Raised when the reference posterior cannot be computed reliably."""


# ---------------------------------------------------------------------------------------------
# Conditional fit of the attributable
# ---------------------------------------------------------------------------------------------


@dataclass
class ConditionalFit:
    """Gauss-Newton fit of the attributable at fixed (rho, rho_dot), for N points."""

    x: np.ndarray            # (N, 6) states with the fitted attributable
    log_lik: np.ndarray      # (N,)
    hess: np.ndarray         # (N, 4, 4) Gauss-Newton Hessian in the attributable
    admissible: np.ndarray   # (N,) bool: the fitted state itself is admissible
    log_p_admissible: np.ndarray  # (N,) log probability of admissibility over the attributable

    @property
    def log_marginal(self) -> np.ndarray:
        """Laplace-marginal log density on (rho, rho_dot), including P(admissible)."""
        _, logdet = np.linalg.slogdet(self.hess)
        return self.log_lik + 2.0 * LOG_2PI - 0.5 * logdet + self.log_p_admissible


def _log_interval_prob(mean, sd, lo, hi):
    """log P(lo <= c <= hi) for c ~ N(mean, sd^2); lo or hi may be +-inf."""
    sd = np.maximum(sd, 1e-300)
    upper = (hi - mean) / sd
    lower = (lo - mean) / sd
    with np.errstate(divide="ignore"):
        # use the tail that keeps precision
        p = np.where(lower > 0.0,
                     ndtr(-lower) - ndtr(-upper),
                     ndtr(upper) - ndtr(lower))
        log_p = np.log(np.clip(p, 0.0, None))
    # one-sided cases far in the tail: use log_ndtr directly
    one_hi = np.isinf(lo) & np.isfinite(hi)
    one_lo = np.isinf(hi) & np.isfinite(lo)
    log_p = np.where(one_hi, log_ndtr(upper), log_p)
    log_p = np.where(one_lo, log_ndtr(-lower), log_p)
    return log_p


def log_prob_admissible(x, hess, region: Region, site_pos, site_vel, mu: float = MU_EARTH) -> np.ndarray:
    """log P(admissible) for attributable ~ N(x[:, :4], hess^-1) at fixed (rho, rho_dot); see module notes."""
    x = np.atleast_2d(x)
    cov = np.linalg.inv(hess)
    sd = np.sqrt(np.einsum("nii->ni", cov))

    def constraints(xx):
        r, v = attributable_to_cartesian(xx, site_pos, site_vel)
        energy = 0.5 * np.sum(v * v, axis=-1) - mu / np.linalg.norm(r, axis=-1)
        _, e, rp = orbit_size_shape(r, v, mu)
        return np.stack([energy, e, rp], axis=-1)

    c0 = constraints(x)
    grad = np.empty(c0.shape + (4,))
    for k in range(4):
        step = np.zeros_like(x)
        step[:, k] = sd[:, k]
        grad[..., k] = (constraints(x + step) - constraints(x - step)) / (2.0 * sd[:, k, None])
    c_sd = np.sqrt(np.einsum("nci,nij,ncj->nc", grad, cov, grad))
    inf = np.inf
    e_hi = -mu / (2.0 * region.a_max)                                # E <= e_hi  <=>  a <= a_max
    e_lo = -mu / (2.0 * region.a_min) if region.a_min > 0 else -inf  # E >= e_lo  <=>  a >= a_min
    out = _log_interval_prob(c0[:, 0], c_sd[:, 0], e_lo, e_hi)
    ecc_lo = region.e_min if region.e_min > 0 else -inf
    ecc_hi = region.e_max if region.e_max < 1 else inf
    if np.isfinite(ecc_lo) or np.isfinite(ecc_hi):
        out = out + _log_interval_prob(c0[:, 1], c_sd[:, 1], ecc_lo, ecc_hi)
    out = out + _log_interval_prob(c0[:, 2], c_sd[:, 2], region.rp_min, inf)
    return out


def conditional_fit(lik: Likelihood, rr, att4_init, region: Region, max_iter: int = 40,
                    tol: float = 1e-12) -> ConditionalFit:
    """Fit the attributable at each (rho, rho_dot) in rr (N, 2), starting from att4_init (4,) or (N, 4).

    Gauss-Newton with step halving when the cost rises. Converged when the step's squared
    Mahalanobis length under H is below tol. Raises ReferencePosteriorError if an admissible point
    fails to converge.
    """
    rr = np.atleast_2d(np.asarray(rr, dtype=float))
    n = rr.shape[0]
    x = np.concatenate([np.broadcast_to(np.asarray(att4_init, float), (n, 4)), rr], axis=1)
    active = np.ones(n, dtype=bool)
    failed = np.zeros(n, dtype=bool)
    for _ in range(max_iter):
        idx = np.flatnonzero(active & ~failed)
        if idx.size == 0:
            break
        e, jac = lik.residuals_and_jacobian(x[idx])
        j4 = jac[..., :4]
        h = np.einsum("nki,nkj->nij", j4, j4)
        g = np.einsum("nki,nk->ni", j4, e)
        with np.errstate(invalid="ignore"):
            step = -np.linalg.solve(h, g[..., None])[..., 0]
        bad = ~np.all(np.isfinite(step), axis=1)
        if np.any(bad):
            # A singular or non-finite normal matrix: stop iterating these points; they stay
            # active, so an admissible one raises below and an inadmissible one gets zero mass.
            failed[idx[bad]] = True
            step[bad] = 0.0
        cost = 0.5 * np.einsum("nk,nk->n", e, e)
        lam = np.ones(idx.size)
        for _ in range(30):
            trial = x[idx].copy()
            trial[:, :4] += lam[:, None] * step
            et = lik.residuals(trial)
            with np.errstate(invalid="ignore"):
                worse = ~(0.5 * np.einsum("nk,nk->n", et, et) <= cost * (1.0 + 1e-12) + 1e-12)
            if not np.any(worse):
                break
            lam = np.where(worse, 0.5 * lam, lam)
        lam = np.where(worse, 0.0, lam)   # no step that lowers the cost was found: stay put
        x[idx, :4] += lam[:, None] * step
        with np.errstate(invalid="ignore"):
            dm = lam ** 2 * np.einsum("ni,nij,nj->n", step, h, step)
        active[idx[(dm < tol) & ~bad]] = False
    e, jac = lik.residuals_and_jacobian(x)
    j4 = jac[..., :4]
    h = np.einsum("nki,nkj->nij", j4, j4)
    log_lik = -0.5 * np.einsum("nk,nk->n", e, e) + lik.log_norm
    admissible = region.contains(x, lik.ref_pos, lik.ref_vel)
    if np.any(active & admissible):
        raise ReferencePosteriorError(f"{int(np.sum(active & admissible))} admissible points did not converge")
    log_pa = log_prob_admissible(x, h, region, lik.ref_pos, lik.ref_vel)
    log_pa = np.where(active, -np.inf, log_pa)
    return ConditionalFit(x=x, log_lik=log_lik, hess=h, admissible=admissible & ~active, log_p_admissible=log_pa)


def prescreen(att4, rr, lik: Likelihood, region: Region, margin: float = 0.02, mu: float = MU_EARTH):
    """Cheap test that (rho, rho_dot) can be admissible: the closed-form semi-major axis at the
    starting attributable lies within the class bounds widened by `margin` (relative)."""
    x = np.concatenate([np.tile(att4, (rr.shape[0], 1)), rr], axis=1)
    energy = energy_closed_form(x, lik.ref_pos, lik.ref_vel)
    ok = energy < 0.0
    a = np.where(ok, -mu / (2.0 * np.where(ok, energy, -1.0)), np.inf)
    return ok & (a <= region.a_max * (1.0 + margin)) & (a >= region.a_min * (1.0 - margin))


# ---------------------------------------------------------------------------------------------
# Integration frame that follows the posterior ridge
# ---------------------------------------------------------------------------------------------


@dataclass
class ProfileFit:
    """Fit of (attributable, rho_dot) at fixed rho, used to place the integration band."""

    x: np.ndarray          # (N, 6)
    log_lik: np.ndarray    # (N,) log-likelihood at the fit (pseudo-prior excluded)
    sd_rhodot: np.ndarray  # (N,) standard deviation of rho_dot given rho


def profile_fit(lik: Likelihood, rho, x0, rd_center, rd_width, max_iter: int = 80, tol: float = 1e-10) -> ProfileFit:
    """Gauss-Newton over (alpha, delta, alpha_dot, delta_dot, rho_dot) at each fixed rho.

    A weak pseudo-observation (rho_dot - rd_center) / rd_width keeps the problem well posed when
    the data barely constrain rho_dot; rd_width is the half-width of the admissible range-rate
    interval, so it does not pull a fit that the data determine. The fit only positions the
    integration band, so it does not enter the posterior itself. Points that do not converge get
    log_lik = -inf.
    """
    rho = np.asarray(rho, dtype=float)
    n = rho.size
    x = np.asarray(x0, dtype=float).copy()
    x[:, 4] = rho
    cols = [0, 1, 2, 3, 5]
    active = np.ones(n, dtype=bool)
    failed = np.zeros(n, dtype=bool)

    def cost_of(xx, idx):
        e = lik.residuals(xx)
        prior = (xx[:, 5] - rd_center[idx]) / rd_width[idx]
        return 0.5 * (np.einsum("nk,nk->n", e, e) + prior ** 2)

    for _ in range(max_iter):
        idx = np.flatnonzero(active & ~failed)
        if idx.size == 0:
            break
        e, jac = lik.residuals_and_jacobian(x[idx])
        j5 = jac[..., cols]
        prior = (x[idx, 5] - rd_center[idx]) / rd_width[idx]
        h = np.einsum("nki,nkj->nij", j5, j5)
        h[:, 4, 4] += 1.0 / rd_width[idx] ** 2
        g = np.einsum("nki,nk->ni", j5, e)
        g[:, 4] += prior / rd_width[idx]
        # relative (Marquardt-scaled) damping: guards against a singular H without biasing any
        # direction, whatever the very different scales of the five parameters
        hd = h + 1e-12 * np.einsum("nii->ni", h)[:, :, None] * np.eye(5)
        with np.errstate(invalid="ignore"):
            step = -np.linalg.solve(hd, g[..., None])[..., 0]
        bad = ~np.all(np.isfinite(step), axis=1)
        if np.any(bad):
            failed[idx[bad]] = True   # singular or non-finite normal matrix: give up on these points
            step[bad] = 0.0
        cost = 0.5 * (np.einsum("nk,nk->n", e, e) + prior ** 2)
        lam = np.ones(idx.size)
        for _ in range(40):
            trial = x[idx].copy()
            trial[:, cols] += lam[:, None] * step
            with np.errstate(all="ignore"):
                try:
                    tc = cost_of(trial, idx)
                except Exception:   # noqa: BLE001 - an unpropagatable trial state counts as worse
                    tc = np.full(idx.size, np.inf)
            worse = ~(tc <= cost * (1.0 + 1e-12) + 1e-12)
            if not np.any(worse):
                break
            lam = np.where(worse, 0.5 * lam, lam)
        lam = np.where(worse, 0.0, lam)   # no step that lowers the cost was found: stay put
        x[idx[:, None], cols] += lam[:, None] * step
        with np.errstate(invalid="ignore"):
            dm = lam ** 2 * np.einsum("ni,nij,nj->n", step, h, step)
        active[idx[(dm < tol) & ~bad]] = False
    e, jac = lik.residuals_and_jacobian(x)
    j5 = jac[..., cols]
    h = np.einsum("nki,nkj->nij", j5, j5)
    h[:, 4, 4] += 1.0 / rd_width ** 2
    h += 1e-12 * np.einsum("nii->ni", h)[:, :, None] * np.eye(5)
    bad = ~np.all(np.isfinite(h), axis=(1, 2))
    h[bad] = np.eye(5)
    with np.errstate(invalid="ignore"):
        sd = np.sqrt(np.linalg.inv(h)[:, 4, 4])
    log_lik = -0.5 * np.einsum("nk,nk->n", e, e) + lik.log_norm
    failed = failed | active | bad | ~np.isfinite(sd) | ~np.isfinite(log_lik)
    return ProfileFit(x=x, log_lik=np.where(failed, -np.inf, log_lik), sd_rhodot=np.where(failed, np.inf, sd))


def class_branches(att4, lik: Likelihood, region: Region, rho, margin: float = 0.02, mu: float = MU_EARTH):
    """Closed-form range-rate intervals allowed by the class bounds on a, at the starting attributable.

    From the energy condition (see `admissible`): a_min <= a <= a_max holds where
    W(rho; E_min) <= (rho_dot + c1)^2 <= W(rho; E_max). The bounds are widened by `margin`
    (relative, in a) so that states admitted only through the attributable's spread are kept.
    Returns a list of (lo, hi) arrays: two branches (rho_dot below and above -c1) when a_min > 0,
    one otherwise. NaN marks ranges with no admissible range rate.
    """
    c1, eta2, c2, c3, u = energy_coefficients(np.asarray(att4, float), lik.ref_pos, lik.ref_vel)
    rho = np.asarray(rho, dtype=float)
    rn = np.linalg.norm(lik.ref_pos + rho[:, None] * u, axis=-1)
    base = c1 ** 2 - eta2 * rho ** 2 - c2 * rho - c3 + 2.0 * mu / rn
    w_max = base - mu / (region.a_max * (1.0 + margin))
    root_max = np.sqrt(np.where(w_max >= 0.0, w_max, np.nan))
    if region.a_min <= 0.0:
        return [(-c1 - root_max, -c1 + root_max)]
    w_min = base - mu / (region.a_min * (1.0 - margin))
    root_min = np.sqrt(np.clip(w_min, 0.0, None))
    root_min = np.where(np.isfinite(root_max), np.minimum(root_min, root_max), np.nan)
    return [(-c1 - root_max, -c1 - root_min), (-c1 + root_min, -c1 + root_max)]


@dataclass
class Frame:
    """Profile fit and per-branch band edges at a set of ranges."""

    rho: np.ndarray
    x: np.ndarray            # (N, 6) profile fits
    log_lik: np.ndarray      # (N,)
    lo: list                 # per branch, (N,) band lower edge (NaN if empty)
    hi: list


def frame_at(lik: Likelihood, region: Region, att4, rho, x_init=None, k_sigma: float = 10.0) -> Frame:
    """Profile fit at each range and the band [rho_dot* - k sd, rho_dot* + k sd] cut to each class branch.

    att4 is one attributable (4,) or one per range (N, 4); the class branches use it.
    """
    rho = np.asarray(rho, dtype=float)
    att4 = np.asarray(att4, dtype=float)
    branches = class_branches(att4, lik, region, rho)
    hull_lo = branches[0][0]
    hull_hi = branches[-1][1]
    finite = np.isfinite(hull_lo)
    centre = np.where(finite, 0.5 * (hull_lo + hull_hi), 0.0)
    width = np.where(finite, np.maximum(0.5 * (hull_hi - hull_lo), 1e-6), 10.0)
    if x_init is None:
        x_init = np.concatenate([np.broadcast_to(att4, (rho.size, 4)), np.zeros((rho.size, 2))], axis=1)
        x_init[:, 5] = centre
    fit = profile_fit(lik, rho, x_init, centre, width)
    mode = fit.x[:, 5]
    half = k_sigma * fit.sd_rhodot
    los, his = [], []
    for b_lo, b_hi in branches:
        lo = np.maximum(b_lo, mode - half)
        hi = np.minimum(b_hi, mode + half)
        empty = ~(hi > lo) | ~np.isfinite(fit.log_lik)
        los.append(np.where(empty, np.nan, lo))
        his.append(np.where(empty, np.nan, hi))
    return Frame(rho=rho, x=fit.x, log_lik=fit.log_lik, lo=los, hi=his)


def find_intervals(lik: Likelihood, region: Region, att4, rho_lo: float, rho_hi: float,
                   n_sweep: int = 2000, drop: float = 50.0) -> list[tuple[int, float, float]]:
    """(branch, rho_a, rho_b) intervals where a branch's band is non-empty and the profile
    log-likelihood is within `drop` of the best such value.

    A sweep finds the feasible local maxima of the profile; each is refined by bounded scalar
    optimization (the profile is smooth in log space, so a peak narrower than the sweep spacing
    is still found). Interval edges are bisected between the last sweep point that qualifies and
    the first that does not.
    """
    from scipy.optimize import minimize_scalar

    rho = np.linspace(rho_lo, rho_hi, n_sweep)
    fr = frame_at(lik, region, att4, rho)
    nb = len(fr.lo)
    score = [np.where(np.isfinite(fr.lo[b]), fr.log_lik, -np.inf) for b in range(nb)]

    def score_at(r, b, k):
        f = frame_at(lik, region, att4, np.array([r]), x_init=fr.x[k:k + 1].copy())
        return float(f.log_lik[0]) if np.isfinite(f.lo[b][0]) else -np.inf

    def fr_val(r, k):
        f = frame_at(lik, region, att4, np.array([r]), x_init=fr.x[k:k + 1].copy())
        v = float(f.log_lik[0])
        return v if np.isfinite(v) else -1e300   # finite stand-in keeps the scalar optimizer stable

    peaks = []
    for b in range(nb):
        sc = score[b]
        for k in range(rho.size):
            if not np.isfinite(sc[k]):
                continue
            left = sc[k - 1] if k > 0 else -np.inf
            right = sc[k + 1] if k + 1 < rho.size else -np.inf
            if sc[k] >= left and sc[k] >= right:
                a = rho[max(k - 1, 0)]
                c = rho[min(k + 1, rho.size - 1)]
                res = minimize_scalar(lambda r: -fr_val(r, k), bounds=(a, c), method="bounded",
                                      options={"xatol": 1e-9 * max(1.0, abs(rho[k]))}) if a < c else None
                best_r, best_v = rho[k], sc[k]
                if res is not None:
                    v = score_at(float(res.x), b, k)
                    if v > best_v:
                        best_r, best_v = float(res.x), v
                peaks.append((b, best_r, best_v, k))

    if not peaks:
        raise ReferencePosteriorError("no range has both an admissible range rate and a finite likelihood")
    threshold = max(p[2] for p in peaks) - drop

    def edge(b, r_in, k_in, step):
        k, a = k_in, r_in
        while 0 <= k + step < rho.size and score[b][k + step] > threshold:
            k += step
            a = rho[k]
        if not 0 <= k + step < rho.size:
            return a
        c = rho[k + step]
        for _ in range(40):
            m = 0.5 * (a + c)
            if score_at(m, b, k) > threshold:
                a = m
            else:
                c = m
        return c

    intervals = []
    for b, r_peak, val, k in peaks:
        if val > threshold:
            intervals.append((b, edge(b, r_peak, k, -1), edge(b, r_peak, k, +1)))
    merged = []
    for b in range(nb):
        ivs = sorted((a, c) for bb, a, c in intervals if bb == b)
        for a, c in ivs:
            if merged and merged[-1][0] == b and a <= merged[-1][2]:
                merged[-1] = (b, merged[-1][1], max(merged[-1][2], c))
            else:
                merged.append((b, a, c))
    return [(int(b), float(a), float(c)) for b, a, c in merged]


@dataclass
class Band:
    """Range-rate band [lo(rho), hi(rho)] on one range interval, piecewise linear in rho."""

    rho: np.ndarray
    lo: np.ndarray
    hi: np.ndarray

    def edges(self, r):
        return np.interp(r, self.rho, self.lo), np.interp(r, self.rho, self.hi)

    def to_rhodot(self, r, z):
        lo, hi = self.edges(r)
        return lo + z * (hi - lo), hi - lo


def make_band(lik: Likelihood, region: Region, att4, branch: int, interval, n_nodes: int = 257) -> Band:
    """Band of one class branch on one range interval, sampled at n_nodes ranges."""
    rho = np.linspace(interval[0], interval[1], n_nodes)
    fr = frame_at(lik, region, att4, rho)
    lo, hi = fr.lo[branch], fr.hi[branch]
    good = np.isfinite(lo)
    if not np.any(good):
        raise ReferencePosteriorError("could not place the integration band")
    if not np.all(good):   # interval ends found by bisection can sit just outside: extend linearly
        lo = np.interp(rho, rho[good], lo[good])
        hi = np.interp(rho, rho[good], hi[good])
    hi = np.maximum(hi, lo + 1e-12)
    return Band(rho=rho, lo=lo, hi=hi)


# ---------------------------------------------------------------------------------------------
# Adaptive quadtree on (rho, z), z in [0, 1] across the band
# ---------------------------------------------------------------------------------------------


@dataclass
class ReferencePosterior:
    """Posterior on (rho, rho_dot), piecewise constant in the (rho, z) coordinates of each band."""

    cell_lo: np.ndarray      # (C, 2) lower corners in (rho, z)
    cell_hi: np.ndarray      # (C, 2) upper corners in (rho, z)
    band_id: np.ndarray      # (C,) which band each cell belongs to
    bands: list
    prob: np.ndarray         # (C,) normalized probability of each cell
    log_z: float             # log of the integral of m over (rho, rho_dot)
    n_evals: int
    info: dict = field(default_factory=dict)

    def _points(self, k: int = 4):
        """k x k midpoint sub-cell points per cell, mapped to (rho, rho_dot), with weights prob / k^2."""
        g = (np.arange(k) + 0.5) / k - 0.5
        offs = np.stack(np.meshgrid(g, g, indexing="ij"), -1).reshape(-1, 2)
        mid = 0.5 * (self.cell_lo + self.cell_hi)
        span = self.cell_hi - self.cell_lo
        pts = mid[:, None, :] + offs[None] * span[:, None, :]
        out = np.empty_like(pts)
        out[..., 0] = pts[..., 0]
        for b, band in enumerate(self.bands):
            sel = self.band_id == b
            out[sel, :, 1] = band.to_rhodot(pts[sel, :, 0], pts[sel, :, 1])[0]
        return out.reshape(-1, 2), np.repeat(self.prob / k ** 2, k * k)

    def marginal(self, axis: int, edges: np.ndarray) -> np.ndarray:
        """Probability in each bin of `edges` along axis 0 (rho) or 1 (rho_dot).

        The rho marginal is exact for the piecewise-constant density (cells are intervals in rho,
        and the band map does not mix rho). The rho_dot marginal uses 4 x 4 points per cell.
        """
        if axis == 0:
            lo, hi = self.cell_lo[:, 0], self.cell_hi[:, 0]
            width = hi - lo
            out = np.empty(edges.size - 1)
            for k in range(edges.size - 1):
                overlap = np.clip(np.minimum(hi, edges[k + 1]) - np.maximum(lo, edges[k]), 0.0, None)
                out[k] = np.sum(self.prob * overlap / width)
            return out
        pts, w = self._points()
        hist, _ = np.histogram(pts[:, 1], bins=edges, weights=w)
        return hist

    def mean(self) -> np.ndarray:
        pts, w = self._points()
        return w @ pts

    def cov(self) -> np.ndarray:
        pts, w = self._points()
        m = w @ pts
        d = pts - m
        return (d * w[:, None]).T @ d

    def sample(self, n: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
        """n draws of (rho, rho_dot) and the log density of the piecewise-constant posterior at them."""
        cell = rng.choice(self.prob.size, size=n, p=self.prob)
        u = rng.random((n, 2))
        rz = self.cell_lo[cell] + u * (self.cell_hi[cell] - self.cell_lo[cell])
        area = np.prod(self.cell_hi - self.cell_lo, axis=1)[cell]
        pts = np.empty((n, 2))
        pts[:, 0] = rz[:, 0]
        width = np.empty(n)
        for b, band in enumerate(self.bands):
            sel = self.band_id[cell] == b
            pts[sel, 1], width[sel] = band.to_rhodot(rz[sel, 0], rz[sel, 1])
        return pts, np.log(self.prob[cell] / area) - np.log(width)


def _quadtree(log_f, box, n0: int, tol: float, max_level: int, max_cells: int):
    """Adaptive quadtree integration of exp(log_f) over box = (x_lo, x_hi, y_lo, y_hi).

    log_f maps an (K, 2) array of points to (K,) log values. Returns cell corners, midpoint masses
    (relative to exp(shift)), shift and diagnostics.
    """
    x_lo, x_hi, y_lo, y_hi = box
    scale = 2 ** (max_level + 1)
    dx = np.array([x_hi - x_lo, y_hi - y_lo]) / (n0 * scale)
    origin = np.array([x_lo, y_lo])
    cache: dict[tuple[int, int], float] = {}

    def evaluate(keys):
        tuples = [tuple(k) for k in keys.tolist()]
        new = [t for t in dict.fromkeys(tuples) if t not in cache]
        if new:
            chunk = np.array(new, dtype=np.int64)
            vals = log_f(origin + chunk * dx)
            cache.update(zip(new, vals.tolist()))
        return np.array([cache[t] for t in tuples])

    ii, jj = np.meshgrid(np.arange(n0), np.arange(n0), indexing="ij")
    corner = np.stack([ii.ravel(), jj.ravel()], axis=1).astype(np.int64) * scale
    size = np.full(corner.shape[0], scale, dtype=np.int64)
    offsets = np.array([[0, 0], [1, 0], [0, 1], [1, 1]], dtype=np.int64)

    def cell_values(corner, size):
        lc = evaluate(corner + size[:, None] // 2)
        lk = evaluate((corner[:, None, :] + offsets[None] * size[:, None, None]).reshape(-1, 2)).reshape(-1, 4)
        return lc, lk

    lc, lk = cell_values(corner, size)
    level = np.zeros(corner.shape[0], dtype=int)
    while True:
        finite = np.concatenate([lc[np.isfinite(lc)], lk[np.isfinite(lk)]])
        if finite.size == 0:
            raise ReferencePosteriorError("posterior is zero on every grid point")
        shift = finite.max()
        area = size.astype(float) ** 2 * dx[0] * dx[1]
        mid = area * np.exp(lc - shift)
        trap = area * np.mean(np.exp(lk - shift), axis=1)
        split = (np.abs(mid - trap) > tol * mid.sum()) & (level < max_level)
        if not np.any(split) or corner.shape[0] + 3 * split.sum() > max_cells:
            break
        half = size[split] // 2
        kids = (corner[split][:, None, :] + offsets[None] * half[:, None, None]).reshape(-1, 2)
        kid_size = np.repeat(half, 4)
        klc, klk = cell_values(kids, kid_size)
        keep = ~split
        corner = np.concatenate([corner[keep], kids])
        size = np.concatenate([size[keep], kid_size])
        lc = np.concatenate([lc[keep], klc])
        lk = np.concatenate([lk[keep], klk])
        level = np.concatenate([level[keep], np.repeat(level[split] + 1, 4)])
    err = np.abs(mid - trap)
    info = {
        "cells": int(corner.shape[0]),
        "evals": len(cache),
        "max_level": int(level.max()),
        "error_estimate": float(err.sum() / mid.sum()),
        "unresolved_fraction": float(err[level >= max_level].sum() / mid.sum()),
        "capped": bool(np.any(split)),
    }
    lo = origin + corner * dx
    hi = origin + (corner + size[:, None]) * dx
    return lo, hi, mid, shift, info


def refine_attributable_at_profile(lik: Likelihood, region: Region, att4, rho_range, n: int = 200) -> np.ndarray:
    """The attributable fitted at the range with the highest profile likelihood on n ranges.

    Returns att4 unchanged if the profile fit fails everywhere.
    """
    rho = np.linspace(rho_range[0], rho_range[1], n)
    fr = frame_at(lik, region, np.asarray(att4, float), rho)
    ok = np.isfinite(fr.log_lik)
    if not np.any(ok):
        return np.asarray(att4, float)
    return fr.x[np.flatnonzero(ok)[np.argmax(fr.log_lik[ok])], :4].copy()


def build_reference(lik: Likelihood, region: Region, att4_init, rho_range, n0: int = 64, tol: float = 1e-5,
                    max_level: int = 12, max_cells: int = 400_000, batch: int = 20_000,
                    n_sweep: int = 2000, refine_attributable: bool = True) -> ReferencePosterior:
    """Reference posterior on (rho, rho_dot).

    1. Find the (branch, range interval) pairs where the class branch's band is non-empty and the
       profile likelihood is within 50 nats of its best value (`find_intervals`).
    2. On each, place a range-rate band that follows the conditional mode +- 10 sd, cut to the
       branch's closed-form range-rate interval (`make_band`).
    3. Integrate m(rho, rho_dot) over each band on an adaptive quadtree in (rho, z), z in [0, 1],
       with the Jacobian d rho_dot / d z = band width.

    With refine_attributable, the starting attributable is first replaced by the one fitted at
    the best point of a profile sweep (`refine_attributable_at_profile`). It places the class
    branches and screens points, and on long arcs the polynomial attributable is too far off for
    either.
    """
    att4_init = np.asarray(att4_init, dtype=float)
    if refine_attributable:
        att4_init = refine_attributable_at_profile(lik, region, att4_init, rho_range)
    intervals = find_intervals(lik, region, att4_init, rho_range[0], rho_range[1], n_sweep=n_sweep)
    counter = {"evals": 0}
    parts = []
    empty = []
    for branch, a, c in intervals:
        band = make_band(lik, region, att4_init, branch, (a, c))

        def log_f(rz, band=band):
            out = np.full(rz.shape[0], -np.inf)
            rd, width = band.to_rhodot(rz[:, 0], rz[:, 1])
            pts = np.stack([rz[:, 0], rd], axis=1)
            ok = prescreen(att4_init, pts, lik, region)
            idx = np.flatnonzero(ok)
            for start in range(0, idx.size, batch):
                sel = idx[start:start + batch]
                out[sel] = conditional_fit(lik, pts[sel], att4_init, region).log_marginal + np.log(width[sel])
            counter["evals"] += int(ok.sum())
            return out

        try:
            lo, hi, mid, shift, info = _quadtree(log_f, (a, c, 0.0, 1.0), n0, tol, max_level, max_cells)
        except ReferencePosteriorError:
            # The band satisfies the bounds on a but no point in it is admissible (the eccentricity
            # or perigee bound excludes it all); it holds no mass. Recorded in info.
            empty.append((branch, a, c))
            continue
        parts.append((band, lo, hi, mid, shift, info))
    if not parts:
        raise ReferencePosteriorError("posterior is zero on every grid point of every band")

    shift = max(p[4] for p in parts)
    masses = [p[3] * np.exp(p[4] - shift) for p in parts]
    total = sum(m.sum() for m in masses)
    infos = [p[5] for p in parts]
    return ReferencePosterior(
        cell_lo=np.concatenate([p[1] for p in parts]),
        cell_hi=np.concatenate([p[2] for p in parts]),
        band_id=np.concatenate([np.full(p[1].shape[0], b) for b, p in enumerate(parts)]),
        bands=[p[0] for p in parts],
        prob=np.concatenate(masses) / total,
        log_z=float(np.log(total) + shift),
        n_evals=counter["evals"],
        info={"intervals": intervals, "parts": infos, "empty_bands": empty,
              "error_estimate": float(sum(i["error_estimate"] * m.sum() for i, m in zip(infos, masses)) / total)},
    )


# ---------------------------------------------------------------------------------------------
# Importance-sampling check in all six dimensions
# ---------------------------------------------------------------------------------------------


def importance_check(lik: Likelihood, region: Region, ref: ReferencePosterior, att4_init, n: int,
                     rng: np.random.Generator) -> dict:
    """Importance sampling of the full six-dimensional posterior, with the reference as proposal.

    Proposal: (rho, rho_dot) from the piecewise-constant reference, then the attributable from the
    Gaussian N(a_hat, H^-1) of the conditional fit at that point. Target: L(x) 1{admissible(x)},
    with the same constant as the reference, so the mean weight estimates exp(ref.log_z) without
    using the Laplace step. Returns the estimate of log Z with its standard error, the effective
    sample size and weighted moments of (rho, rho_dot).
    """
    rr, log_q1 = ref.sample(n, rng)
    fit = conditional_fit(lik, rr, att4_init, region)
    chol = np.linalg.cholesky(fit.hess)                         # H = L L^T
    xi = rng.standard_normal((n, 4))
    z = np.linalg.solve(np.swapaxes(chol, 1, 2), xi[..., None])[..., 0]   # L^T z = xi -> cov H^-1
    x = fit.x.copy()
    x[:, :4] += z
    _, logdet = np.linalg.slogdet(fit.hess)
    log_q2 = -2.0 * LOG_2PI + 0.5 * logdet - 0.5 * np.sum(xi * xi, axis=1)
    log_target = lik.log_likelihood(x) + np.where(region.contains(x, lik.ref_pos, lik.ref_vel), 0.0, -np.inf)
    log_w = log_target - log_q1 - log_q2
    m = np.max(log_w)
    w = np.exp(log_w - m)
    mean_w = w.mean()
    rel_se = w.std(ddof=1) / (mean_w * np.sqrt(n))
    wn = w / w.sum()
    mean = wn @ rr
    cov = (rr - mean).T @ ((rr - mean) * wn[:, None])
    return {
        "log_z": float(np.log(mean_w) + m),
        "log_z_se": float(rel_se),
        "ess": float(1.0 / np.sum(wn ** 2)),
        "mean": mean,
        "cov": cov,
        "inadmissible_fraction": float(np.mean(~np.isfinite(log_target))),
    }


def sample_states(lik: Likelihood, ref: ReferencePosterior, att4_init, n: int,
                  rng: np.random.Generator) -> np.ndarray:
    """n six-dimensional draws: (ρ, ρ̇) from the reference, the attributable from N(â, H⁻¹).

    This is the reference's own model of the posterior (the Laplace step over the attributable);
    `importance_check` measures how far it is from the exact six-dimensional posterior.
    """
    rr, _ = ref.sample(n, rng)
    fit = conditional_fit(lik, rr, att4_init, Region())
    chol = np.linalg.cholesky(fit.hess)
    xi = rng.standard_normal((n, 4))
    x = fit.x.copy()
    x[:, :4] += np.linalg.solve(np.swapaxes(chol, 1, 2), xi[..., None])[..., 0]
    return x
