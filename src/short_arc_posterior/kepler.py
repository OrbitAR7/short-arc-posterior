"""Two-body propagation by universal variables, with an analytic state transition matrix.

Units: km, s. Frame: inertial. Valid for elliptic, parabolic and hyperbolic
motion, forward and backward in time.

The Kepler problem is solved in the universal variable chi with the Stumpff
functions c2 and c3 (Vallado 2013, universal-variable formulation of the
Kepler problem). With r0 = |r0|, sigma0 = r0 . v0 / sqrt(mu), alpha = 2/r0 - v0^2/mu
and psi = alpha chi^2, Kepler's equation is

    sqrt(mu) dt = chi^3 c3 + sigma0 chi^2 c2 + r0 chi (1 - psi c3),

whose derivative with respect to chi is the radius r. The Lagrange coefficients
are f = 1 - chi^2 c2 / r0, g = dt - chi^3 c3 / sqrt(mu),
fdot = sqrt(mu) chi (psi c3 - 1) / (r r0), gdot = 1 - chi^2 c2 / r.

The state transition matrix is obtained by differentiating these expressions
exactly: chi depends on (r0, sigma0, alpha) through Kepler's equation, so its
derivatives follow from the implicit function theorem, d chi / dq = -(dT/dq) / r.
No numerical differencing is used.
"""

from __future__ import annotations

import math

import numpy as np

from .constants import MU_EARTH

_SERIES_LIMIT = 1.0
_SERIES_TERMS = 20
_FACT = np.array([math.factorial(n) for n in range(2 * _SERIES_TERMS + 4)], dtype=float)


class KeplerError(RuntimeError):
    """Raised when the universal Kepler equation cannot be solved."""


def stumpff(psi):
    """Stumpff functions c2, c3 and their derivatives d c2/d psi, d c3/d psi.

    Closed forms for |psi| >= 1 (trigonometric for psi > 0, hyperbolic for psi < 0);
    power series for |psi| < 1, where the closed forms lose precision.
    The derivatives use dc2 = (1 - psi c3 - 2 c2) / (2 psi) and dc3 = (c2 - 3 c3) / (2 psi).
    """
    psi = np.asarray(psi, dtype=float)
    c2 = np.empty_like(psi)
    c3 = np.empty_like(psi)
    dc2 = np.empty_like(psi)
    dc3 = np.empty_like(psi)

    small = np.abs(psi) < _SERIES_LIMIT
    if np.any(small):
        p = psi[small]
        k = np.arange(_SERIES_TERMS)
        powers = (-p[:, None]) ** k
        c2[small] = powers @ (1.0 / _FACT[2 * k + 2])
        c3[small] = powers @ (1.0 / _FACT[2 * k + 3])
        # d/dpsi of sum (-psi)^k / n!  =  sum_{k>=1} -k (-psi)^(k-1) / n!
        kk = k[1:]
        dpow = -kk * (-p[:, None]) ** (kk - 1)
        dc2[small] = dpow @ (1.0 / _FACT[2 * kk + 2])
        dc3[small] = dpow @ (1.0 / _FACT[2 * kk + 3])

    pos = psi >= _SERIES_LIMIT
    if np.any(pos):
        p = psi[pos]
        s = np.sqrt(p)
        c2[pos] = (1.0 - np.cos(s)) / p
        c3[pos] = (s - np.sin(s)) / (s * p)
    neg = psi <= -_SERIES_LIMIT
    if np.any(neg):
        p = psi[neg]
        s = np.sqrt(-p)
        c2[neg] = (1.0 - np.cosh(s)) / p
        c3[neg] = (np.sinh(s) - s) / (s * -p)
    big = pos | neg
    if np.any(big):
        p = psi[big]
        dc2[big] = (1.0 - p * c3[big] - 2.0 * c2[big]) / (2.0 * p)
        dc3[big] = (c2[big] - 3.0 * c3[big]) / (2.0 * p)
    return c2, c3, dc2, dc3


def _invariants(r0: np.ndarray, v0: np.ndarray, mu: float):
    """Per state (rows of r0, v0): |r0|, sigma0, alpha = 1/a and periapsis radius, each shape (N,)."""
    r0n = np.linalg.norm(r0, axis=-1)
    sigma0 = np.einsum("ij,ij->i", r0, v0) / math.sqrt(mu)
    alpha = 2.0 / r0n - np.einsum("ij,ij->i", v0, v0) / mu
    h = np.cross(r0, v0)
    h2 = np.einsum("ij,ij->i", h, h)
    e_vec = np.cross(v0, h) / mu - r0 / r0n[:, None]
    e = np.linalg.norm(e_vec, axis=-1)
    if np.any(h2 <= 1e-12 * r0n * mu):
        raise KeplerError("rectilinear orbit (zero angular momentum) is not supported")
    rp = h2 / (mu * (1.0 + e))
    return r0n, sigma0, alpha, rp


def solve_chi(r0n, sigma0, alpha, rp, dt, mu: float = MU_EARTH, max_iter: int = 200) -> np.ndarray:
    """Solve the universal Kepler equation for chi (km^0.5).

    r0n, sigma0, alpha, rp have shape (N,) (one entry per initial state) and dt shape (m,) (s);
    the result has shape (N, m). Newton's method safeguarded by bisection, which is used when a
    Newton step would leave the bracket or fails to halve the previous step. The bracket follows
    from dT/dchi = r and rp <= r (<= ra for elliptic orbits) along the conic, so
    sqrt(mu)|dt|/ra <= |chi| <= sqrt(mu)|dt|/rp. Raises KeplerError if any root fails to converge.
    """
    r0n, sigma0, alpha, rp = (np.atleast_1d(np.asarray(x, dtype=float))[:, None] for x in (r0n, sigma0, alpha, rp))
    dt = np.atleast_1d(np.asarray(dt, dtype=float))[None, :]
    sqmu = math.sqrt(mu)
    target = sqmu * dt * np.ones_like(r0n)
    forward = target >= 0.0
    bound = np.abs(target) / rp * (1.0 + 1e-12)
    lo = np.where(forward, 0.0, -bound)
    hi = np.where(forward, bound, 0.0)
    elliptic = (alpha > 0.0) & np.ones_like(target, dtype=bool)
    with np.errstate(divide="ignore"):
        ra = np.where(alpha > 0.0, 2.0 / np.where(alpha > 0.0, alpha, 1.0) - rp, np.inf)
    inner = np.abs(target) / ra * (1.0 - 1e-12)
    lo = np.where(elliptic & forward, inner, lo)
    hi = np.where(elliptic & ~forward, -inner, hi)
    chi = np.where(elliptic, np.clip(target * alpha, lo, hi), 0.5 * (lo + hi))

    done = target == 0.0
    chi = np.where(done, 0.0, chi)
    dx_prev = np.full_like(chi, np.inf)   # no restriction on the first Newton step
    for _ in range(max_iter):
        psi = alpha * chi * chi
        c2, c3, _, _ = stumpff(psi)
        with np.errstate(over="ignore", invalid="ignore"):
            t = chi ** 3 * c3 + sigma0 * chi ** 2 * c2 + r0n * chi * (1.0 - psi * c3) - target
            r = chi ** 2 * c2 + sigma0 * chi * (1.0 - psi * c3) + r0n * (1.0 - psi * c2)
        # On strongly hyperbolic orbits the Stumpff functions overflow at large |chi|. The time
        # function increases with chi, so an overflowed value is +inf above the root (chi > 0) and
        # -inf below it (chi < 0); without this the bracket never tightens.
        t = np.where(np.isfinite(t), t, np.copysign(np.inf, chi))
        lo = np.where(t < 0.0, chi, lo)
        hi = np.where(t > 0.0, chi, hi)
        with np.errstate(invalid="ignore", over="ignore"):
            newton = chi - t / r
            # Bisect when Newton leaves the bracket or does not at least halve the previous step
            # (the safeguard of rtsafe, Press et al.). Far out on a hyperbola the time function is
            # exponential in chi, and plain Newton then creeps toward the root by ~|alpha|^-1/2 a step.
            # Steps already below 1e-6 relative are left to Newton: there t is near rounding level,
            # and a bisection across a bracket that one-sided convergence left wide would undo them.
            fast = (np.abs(2.0 * t) <= np.abs(dx_prev * r)) | (np.abs(t / r) <= 1e-6 * np.maximum(np.abs(chi), 1.0))
        inside = (newton > lo) & (newton < hi) & np.isfinite(newton) & fast
        new = np.where(inside, newton, 0.5 * (lo + hi))
        step = np.abs(new - chi)
        dx_prev = np.where(done, dx_prev, step)
        tol = 4.0 * np.finfo(float).eps * np.maximum(np.abs(new), 1.0)
        converged = (step <= tol) | (t == 0.0) | ((hi - lo) <= tol)
        chi = np.where(done, chi, new)
        done = done | converged
        if np.all(done):
            return chi
    raise KeplerError(f"universal Kepler equation did not converge in {max_iter} iterations")


def propagate(r0, v0, dt, mu: float = MU_EARTH, stm: bool = False):
    """Propagate one or many two-body states.

    Parameters
    ----------
    r0, v0 : array (3,) or (N, 3)
        Initial positions (km) and velocities (km/s), inertial.
    dt : float or array (m,)
        Times since the initial epoch, s. May be negative or mixed in sign.
    mu : float
        Gravitational parameter, km^3/s^2.
    stm : bool
        Also return the state transition matrix d(r, v)/d(r0, v0).

    Returns
    -------
    r, v : arrays (m, 3) for a single state, (N, m, 3) for N states.
    phi : array (m, 6, 6) or (N, m, 6, 6), only if stm is True.
    """
    r0 = np.asarray(r0, dtype=float)
    v0 = np.asarray(v0, dtype=float)
    single = r0.ndim == 1
    r0 = np.atleast_2d(r0)
    v0 = np.atleast_2d(v0)
    dt = np.atleast_1d(np.asarray(dt, dtype=float))
    sqmu = math.sqrt(mu)
    r0n, sigma0, alpha, rp = _invariants(r0, v0, mu)
    chi = solve_chi(r0n, sigma0, alpha, rp, dt, mu)            # (N, m)
    r0n_, sigma0_, alpha_ = r0n[:, None], sigma0[:, None], alpha[:, None]
    dtb = dt[None, :]

    psi = alpha_ * chi * chi
    c2, c3, dc2, dc3 = stumpff(psi)
    chi2 = chi * chi
    chi3 = chi2 * chi
    a_ = chi2 * c2                       # chi^2 c2
    b_ = chi3 * c3                       # chi^3 c3
    cc = chi - alpha_ * chi3 * c3        # chi (1 - psi c3)
    d_ = 1.0 - psi * c2
    r = a_ + sigma0_ * cc + r0n_ * d_
    f = 1.0 - a_ / r0n_
    g = dtb - b_ / sqmu
    fd = -sqmu * cc / (r * r0n_)
    gd = 1.0 - a_ / r

    r_out = f[..., None] * r0[:, None, :] + g[..., None] * v0[:, None, :]
    v_out = fd[..., None] * r0[:, None, :] + gd[..., None] * v0[:, None, :]
    if not stm:
        return (r_out[0], v_out[0]) if single else (r_out, v_out)

    # Partial derivatives with respect to chi and to q = (r0n, sigma0, alpha), chi held fixed.
    a_chi = 2.0 * chi * c2 + 2.0 * alpha_ * chi3 * dc2
    a_al = chi2 * chi2 * dc2
    b_chi = 3.0 * chi2 * c3 + 2.0 * alpha_ * chi3 * chi * dc3
    b_al = chi3 * chi2 * dc3
    cc_chi = 1.0 - 3.0 * alpha_ * chi2 * c3 - 2.0 * alpha_ * alpha_ * chi2 * chi2 * dc3
    cc_al = -chi3 * (c3 + psi * dc3)
    d_chi = -2.0 * alpha_ * chi * (c2 + psi * dc2)
    d_al = -chi2 * (c2 + psi * dc2)
    r_chi = a_chi + sigma0_ * cc_chi + r0n_ * d_chi

    # Kepler's equation T(chi, q) = 0 with dT/dchi = r gives dchi/dq = -T_q / r.
    t_q = np.stack([cc, a_, b_al + sigma0_ * a_al + r0n_ * cc_al], axis=-1)   # (N, m, 3)
    chi_q = -t_q / r[..., None]

    def total(q_partial, chi_partial):
        return q_partial + chi_partial[..., None] * chi_q

    zero = np.zeros_like(chi)
    da = total(np.stack([zero, zero, a_al], -1), a_chi)
    db = total(np.stack([zero, zero, b_al], -1), b_chi)
    dcc = total(np.stack([zero, zero, cc_al], -1), cc_chi)
    dr = total(np.stack([d_, cc, a_al + sigma0_ * cc_al + r0n_ * d_al], -1), r_chi)
    dr0n = np.array([1.0, 0.0, 0.0])

    rr0 = (r * r0n_)[..., None]
    df = -da / r0n_[..., None] + (a_ / r0n_ ** 2)[..., None] * dr0n
    dg = -db / sqmu
    dfd = -sqmu * (dcc / rr0 - (cc[..., None] / rr0) * (dr / r[..., None] + dr0n / r0n_[..., None]))
    dgd = -da / r[..., None] + (a_ / r ** 2)[..., None] * dr

    # dq/d(r0, v0): shape (N, 3, 6).
    q_x = np.stack([
        np.concatenate([r0 / r0n[:, None], np.zeros_like(r0)], axis=-1),
        np.concatenate([v0, r0], axis=-1) / sqmu,
        np.concatenate([-2.0 * r0 / r0n[:, None] ** 3, -2.0 * v0 / mu], axis=-1),
    ], axis=1)
    df_x, dg_x, dfd_x, dgd_x = (np.einsum("nmq,nqx->nmx", d, q_x) for d in (df, dg, dfd, dgd))

    n, m = chi.shape
    eye = np.eye(3)
    phi = np.zeros((n, m, 6, 6))
    phi[..., :3, :3] = f[..., None, None] * eye
    phi[..., :3, 3:] = g[..., None, None] * eye
    phi[..., 3:, :3] = fd[..., None, None] * eye
    phi[..., 3:, 3:] = gd[..., None, None] * eye
    r0b = r0[:, None, :, None]
    v0b = v0[:, None, :, None]
    phi[..., :3, :] += r0b * df_x[:, :, None, :] + v0b * dg_x[:, :, None, :]
    phi[..., 3:, :] += r0b * dfd_x[:, :, None, :] + v0b * dgd_x[:, :, None, :]
    if single:
        return r_out[0], v_out[0], phi[0]
    return r_out, v_out, phi
