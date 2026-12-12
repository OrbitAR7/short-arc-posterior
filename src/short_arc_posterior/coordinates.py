"""Coordinate sets for the orbit state and their Jacobians.

Units: km, s, rad. Frame: inertial.

Three sets describe the same six-dimensional state at an epoch:

* Attributable plus range, (alpha, delta, alpha_dot, delta_dot, rho, rho_dot): topocentric
  right ascension and declination of the line of sight, their rates, range and range rate,
  relative to a site with inertial position R and velocity R_dot (Milani et al. 2004).
* Cartesian position and velocity (r, v).
* Equinoctial elements (a, h, k, p, q, lambda) with mean longitude lambda and the direct
  (prograde) convention (Broucke and Cefola 1972): h = e sin(omega + Omega),
  k = e cos(omega + Omega), p = tan(i/2) sin Omega, q = tan(i/2) cos Omega,
  lambda = M + omega + Omega. Singular only at i = 180 deg and for unbound orbits.

Densities transform with the absolute Jacobian determinant, so each change of
variables comes with one:

* |det d(r, v)/d(attributable)| = rho^4 cos^2(delta): spherical coordinates for the position
  (rho^2 cos delta) times the linear map (alpha_dot, delta_dot, rho_dot) -> v at fixed position
  (also rho^2 cos delta).
* |det d(r, v)/d(a, h, k, p, q, lambda)| = 2 mu^(3/2) sqrt(a) / (1 + p^2 + q^2)^2. Derivation:
  Delaunay variables are canonical, so |d(r, v)/d(l, g, h, L, G, H)| = 1; with L = sqrt(mu a),
  G = L sqrt(1 - e^2), H = G cos i this gives |d(r, v)/d(a, e, i, Omega, omega, M)| =
  mu^(3/2) sqrt(a) e sin(i) / 2; and |d(a, h, k, p, q, lambda)/d(a, e, i, Omega, omega, M)| =
  e tan(i/2) / (2 cos^2(i/2)). The ratio simplifies with cos^2(i/2) = 1 / (1 + p^2 + q^2).
  Both determinants are checked against numerical Jacobians in the tests.
"""

from __future__ import annotations

import numpy as np

from .constants import MU_EARTH

# ---------------------------------------------------------------------------------------------
# Attributable plus range
# ---------------------------------------------------------------------------------------------


def _los_basis(alpha, delta):
    """Line of sight u and its first and second derivatives in (alpha, delta); arrays (..., 3)."""
    alpha = np.asarray(alpha, dtype=float)
    delta = np.asarray(delta, dtype=float)
    ca, sa, cd, sd = np.cos(alpha), np.sin(alpha), np.cos(delta), np.sin(delta)
    z = np.zeros_like(ca)
    u = np.stack([cd * ca, cd * sa, sd], -1)
    u_a = np.stack([-cd * sa, cd * ca, z], -1)
    u_d = np.stack([-sd * ca, -sd * sa, cd], -1)
    u_aa = np.stack([-cd * ca, -cd * sa, z], -1)
    u_ad = np.stack([sd * sa, -sd * ca, z], -1)
    u_dd = np.stack([-cd * ca, -cd * sa, -sd], -1)
    return u, u_a, u_d, u_aa, u_ad, u_dd


def attributable_to_cartesian(att, site_pos, site_vel) -> tuple[np.ndarray, np.ndarray]:
    """Position (km) and velocity (km/s) from (alpha, delta, alpha_dot, delta_dot, rho, rho_dot).

    Angles in rad, rates in rad/s, range in km, range rate in km/s; site position and velocity
    are inertial, at the same epoch. att may be (6,) or (..., 6); the outputs are (..., 3).
    """
    att = np.asarray(att, dtype=float)
    al, de, ald, ded, rho, rhod = np.moveaxis(att, -1, 0)
    u, u_a, u_d, *_ = _los_basis(al, de)
    r = np.asarray(site_pos, float) + rho[..., None] * u
    v = (np.asarray(site_vel, float) + rhod[..., None] * u
         + rho[..., None] * (ald[..., None] * u_a + ded[..., None] * u_d))
    return r, v


def cartesian_to_attributable(r, v, site_pos, site_vel) -> np.ndarray:
    """Inverse of `attributable_to_cartesian`. Right ascension in [0, 2 pi)."""
    rho_vec = np.asarray(r, float) - np.asarray(site_pos, float)
    rhod_vec = np.asarray(v, float) - np.asarray(site_vel, float)
    rho = float(np.linalg.norm(rho_vec))
    al = float(np.mod(np.arctan2(rho_vec[1], rho_vec[0]), 2.0 * np.pi))
    de = float(np.arctan2(rho_vec[2], np.hypot(rho_vec[0], rho_vec[1])))
    u, u_a, u_d, *_ = _los_basis(al, de)
    rhod = float(u @ rhod_vec)
    ald = float(u_a @ rhod_vec) / (rho * np.cos(de) ** 2)
    ded = float(u_d @ rhod_vec) / rho
    return np.array([al, de, ald, ded, rho, rhod])


def attributable_jacobian(att) -> np.ndarray:
    """d(r, v)/d(alpha, delta, alpha_dot, delta_dot, rho, rho_dot), shape (..., 6, 6). Site-independent."""
    att = np.asarray(att, dtype=float)
    al, de, ald, ded, rho, rhod = (x[..., None] for x in np.moveaxis(att, -1, 0))
    u, u_a, u_d, u_aa, u_ad, u_dd = _los_basis(al[..., 0], de[..., 0])
    j = np.zeros(att.shape[:-1] + (6, 6))
    j[..., :3, 0] = rho * u_a
    j[..., :3, 1] = rho * u_d
    j[..., :3, 4] = u
    j[..., 3:, 0] = rhod * u_a + rho * (ald * u_aa + ded * u_ad)
    j[..., 3:, 1] = rhod * u_d + rho * (ald * u_ad + ded * u_dd)
    j[..., 3:, 2] = rho * u_a
    j[..., 3:, 3] = rho * u_d
    j[..., 3:, 4] = ald * u_a + ded * u_d
    j[..., 3:, 5] = u
    return j


def attributable_log_det(att) -> float:
    """log |det d(r, v)/d(attributable)| = 4 log rho + 2 log cos delta; att (6,) or (..., 6)."""
    att = np.asarray(att, dtype=float)
    return 4.0 * np.log(att[..., 4]) + 2.0 * np.log(np.cos(att[..., 1]))


# ---------------------------------------------------------------------------------------------
# Classical Keplerian elements (used to build scenarios and as an independent check)
# ---------------------------------------------------------------------------------------------


def solve_kepler_elliptic(mean_anomaly, e, tol: float = 1e-15, max_iter: int = 100):
    """Eccentric anomaly E from M = E - e sin E, 0 <= e < 1, by Newton's method from E0 = M + e sin M.

    Raises RuntimeError on non-convergence.
    """
    m = np.asarray(mean_anomaly, dtype=float)
    big_e = m + e * np.sin(m)
    for _ in range(max_iter):
        step = (big_e - e * np.sin(big_e) - m) / (1.0 - e * np.cos(big_e))
        big_e = big_e - step
        if np.all(np.abs(step) < tol * np.maximum(1.0, np.abs(big_e))):
            return big_e
    raise RuntimeError("Kepler's equation did not converge")


def keplerian_to_cartesian(a, e, inc, raan, argp, mean_anomaly, mu: float = MU_EARTH):
    """Position (km) and velocity (km/s) from classical elements (km, rad); elliptic orbits only.

    Perifocal-frame construction rotated by R3(-raan) R1(-inc) R3(-argp) (Vallado 2013, COE2RV).
    """
    if not (0.0 <= e < 1.0) or a <= 0.0:
        raise ValueError("elliptic orbits only")
    big_e = solve_kepler_elliptic(mean_anomaly, e)
    cE, sE = np.cos(big_e), np.sin(big_e)
    b = a * np.sqrt(1.0 - e * e)
    rn = a * (1.0 - e * cE)
    n = np.sqrt(mu / a ** 3)
    pos_pf = np.array([a * (cE - e), b * sE, 0.0])
    vel_pf = np.array([-a * n * sE * a / rn, b * n * cE * a / rn, 0.0])
    cO, sO, ci, si, cw, sw = np.cos(raan), np.sin(raan), np.cos(inc), np.sin(inc), np.cos(argp), np.sin(argp)
    rot = np.array([
        [cO * cw - sO * sw * ci, -cO * sw - sO * cw * ci, sO * si],
        [sO * cw + cO * sw * ci, -sO * sw + cO * cw * ci, -cO * si],
        [sw * si, cw * si, ci],
    ])
    return rot @ pos_pf, rot @ vel_pf


# ---------------------------------------------------------------------------------------------
# Equinoctial elements
# ---------------------------------------------------------------------------------------------


def _equinoctial_frame(p, q):
    s = 1.0 + p * p + q * q
    f_hat = np.array([1.0 - p * p + q * q, 2.0 * p * q, -2.0 * p]) / s
    g_hat = np.array([2.0 * p * q, 1.0 + p * p - q * q, 2.0 * q]) / s
    return f_hat, g_hat


def cartesian_to_equinoctial(r, v, mu: float = MU_EARTH) -> np.ndarray:
    """(a, h, k, p, q, lambda) from position (km) and velocity (km/s); lambda in [0, 2 pi).

    Broucke and Cefola (1972). Raises ValueError for unbound or retrograde-equatorial states.
    """
    r = np.asarray(r, float)
    v = np.asarray(v, float)
    rn = float(np.linalg.norm(r))
    a = 1.0 / (2.0 / rn - float(v @ v) / mu)
    if a <= 0.0:
        raise ValueError("equinoctial elements need a bound orbit")
    w = np.cross(r, v)
    w = w / np.linalg.norm(w)
    if w[2] <= -1.0 + 1e-12:
        raise ValueError("retrograde equatorial orbit: equinoctial elements are singular")
    p = w[0] / (1.0 + w[2])
    q = -w[1] / (1.0 + w[2])
    f_hat, g_hat = _equinoctial_frame(p, q)
    e_vec = np.cross(v, np.cross(r, v)) / mu - r / rn
    k = float(e_vec @ f_hat)
    h = float(e_vec @ g_hat)
    x = float(r @ f_hat)
    y = float(r @ g_hat)
    beta = np.sqrt(1.0 - h * h - k * k)
    b = 1.0 / (1.0 + beta)
    cos_f = k + ((1.0 - k * k * b) * x - h * k * b * y) / (a * beta)
    sin_f = h + ((1.0 - h * h * b) * y - h * k * b * x) / (a * beta)
    big_f = np.arctan2(sin_f, cos_f)
    lam = float(np.mod(big_f + h * cos_f - k * sin_f, 2.0 * np.pi))
    return np.array([a, h, k, p, q, lam])


def _eccentric_longitude(lam, h, k, tol: float = 1e-14, max_iter: int = 100):
    """Solve F + h cos F - k sin F = lambda for real arrays, h^2 + k^2 < 1.

    g(F) increases monotonically (g' >= 1 - e > 0) and the root lies in [lambda - e, lambda + e];
    Newton steps that leave the bracket are replaced by bisection. Raises RuntimeError if any root
    fails to converge.
    """
    lam, h, k = (np.asarray(v, dtype=float) for v in (lam, h, k))
    ecc = np.sqrt(h * h + k * k)
    lo, hi = lam - ecc - 1e-12, lam + ecc + 1e-12
    big_f = lam.copy()
    for _ in range(max_iter):
        g = big_f + h * np.cos(big_f) - k * np.sin(big_f) - lam
        lo = np.where(g < 0.0, big_f, lo)
        hi = np.where(g > 0.0, big_f, hi)
        new = big_f - g / (1.0 - h * np.sin(big_f) - k * np.cos(big_f))
        new = np.where((new > lo) & (new < hi), new, 0.5 * (lo + hi))
        step = new - big_f
        big_f = new
        if np.all(np.abs(step) < tol * np.maximum(1.0, np.abs(big_f))):
            return big_f
    raise RuntimeError("equinoctial Kepler equation did not converge")


def equinoctial_to_cartesian(elements, mu: float = MU_EARTH, tol: float = 1e-15, max_iter: int = 100):
    """Position (km) and velocity (km/s) from (a, h, k, p, q, lambda) (Broucke and Cefola 1972).

    Works with complex input, so `equinoctial_jacobian` can use complex-step differentiation.
    The eccentric longitude F solves F + h cos F - k sin F = lambda by Newton's method.
    """
    a, h, k, p, q, lam = elements
    # Real part by the bracketed solver (Newton from lambda fails near e = 1), then two Newton
    # steps in the input's arithmetic, so a derivative carried in a complex step converges too.
    big_f = _eccentric_longitude(np.atleast_1d(np.real(lam)), np.atleast_1d(np.real(h)),
                                 np.atleast_1d(np.real(k)), tol, max_iter)[0] + 0.0 * a
    for _ in range(2):
        big_f = big_f - (big_f + h * np.cos(big_f) - k * np.sin(big_f) - lam) / (1.0 - h * np.sin(big_f) - k * np.cos(big_f))
    cf, sf = np.cos(big_f), np.sin(big_f)
    beta = np.sqrt(1.0 - h * h - k * k)
    b = 1.0 / (1.0 + beta)
    n = np.sqrt(mu / a ** 3)
    rn = a * (1.0 - k * cf - h * sf)
    x = a * ((1.0 - h * h * b) * cf + h * k * b * sf - k)
    y = a * ((1.0 - k * k * b) * sf + h * k * b * cf - h)
    xd = a * a * n / rn * (h * k * b * cf - (1.0 - h * h * b) * sf)
    yd = a * a * n / rn * ((1.0 - k * k * b) * cf - h * k * b * sf)
    f_hat, g_hat = _equinoctial_frame(p, q)
    return x * f_hat + y * g_hat, xd * f_hat + yd * g_hat


def equinoctial_jacobian(elements, mu: float = MU_EARTH) -> np.ndarray:
    """d(r, v)/d(a, h, k, p, q, lambda), shape (6, 6), by complex-step differentiation.

    Complex step (Squire and Trapp 1998) has no subtractive cancellation, so the result is exact to
    rounding for this analytic map; a step of 1e-30 relative is used.
    """
    el = np.asarray(elements, dtype=float)
    jac = np.empty((6, 6))
    for j in range(6):
        hstep = 1e-30 * max(1.0, abs(el[j]))
        ec = el.astype(complex)
        ec[j] += 1j * hstep
        r, v = equinoctial_to_cartesian(ec, mu)
        jac[:, j] = np.concatenate([r.imag, v.imag]) / hstep
    return jac


def equinoctial_log_det(elements, mu: float = MU_EARTH) -> float:
    """log |det d(r, v)/d(a, h, k, p, q, lambda)| = log(2 mu^1.5 sqrt(a)) - 2 log(1 + p^2 + q^2)."""
    a, _, _, p, q, _ = np.asarray(elements, dtype=float)
    return float(np.log(2.0) + 1.5 * np.log(mu) + 0.5 * np.log(a) - 2.0 * np.log1p(p * p + q * q))


# ---------------------------------------------------------------------------------------------
# Batched conversions (for samples)
# ---------------------------------------------------------------------------------------------


def cartesian_to_attributable_batch(r, v, site_pos, site_vel) -> np.ndarray:
    """Vectorized `cartesian_to_attributable`; r, v: (N, 3) -> (N, 6)."""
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


def cartesian_to_equinoctial_batch(r, v, mu: float = MU_EARTH) -> np.ndarray:
    """Vectorized `cartesian_to_equinoctial`; r, v: (N, 3) -> (N, 6).

    Rows for unbound or retrograde-equatorial states are NaN instead of raising.
    """
    r = np.asarray(r, float)
    v = np.asarray(v, float)
    rn = np.linalg.norm(r, axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        a = 1.0 / (2.0 / rn - np.sum(v * v, axis=1) / mu)
        w = np.cross(r, v)
        w = w / np.linalg.norm(w, axis=1, keepdims=True)
        bad = (a <= 0.0) | (w[:, 2] <= -1.0 + 1e-12)
        p = w[:, 0] / (1.0 + w[:, 2])
        q = -w[:, 1] / (1.0 + w[:, 2])
        s = 1.0 + p * p + q * q
        f_hat = np.column_stack([1.0 - p * p + q * q, 2.0 * p * q, -2.0 * p]) / s[:, None]
        g_hat = np.column_stack([2.0 * p * q, 1.0 + p * p - q * q, 2.0 * q]) / s[:, None]
        e_vec = np.cross(v, np.cross(r, v)) / mu - r / rn[:, None]
        k = np.sum(e_vec * f_hat, axis=1)
        h = np.sum(e_vec * g_hat, axis=1)
        x = np.sum(r * f_hat, axis=1)
        y = np.sum(r * g_hat, axis=1)
        beta = np.sqrt(1.0 - h * h - k * k)
        b = 1.0 / (1.0 + beta)
        cos_f = k + ((1.0 - k * k * b) * x - h * k * b * y) / (a * beta)
        sin_f = h + ((1.0 - h * h * b) * y - h * k * b * x) / (a * beta)
        big_f = np.arctan2(sin_f, cos_f)
        lam = np.mod(big_f + h * cos_f - k * sin_f, 2.0 * np.pi)
    out = np.column_stack([a, h, k, p, q, lam])
    out[bad] = np.nan
    return out


def equinoctial_to_cartesian_batch(elements, mu: float = MU_EARTH, tol: float = 1e-14,
                                   max_iter: int = 100) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized `equinoctial_to_cartesian`; elements (N, 6) -> r, v (N, 3).

    Rows with a <= 0 or h^2 + k^2 >= 1 (no bound orbit) are NaN. Raises RuntimeError if the
    eccentric longitude does not converge for a valid row.
    """
    el = np.asarray(elements, float)
    a, h, k, p, q, lam = el.T
    bad = ~((a > 0.0) & (h * h + k * k < 1.0))
    a = np.where(bad, 1.0, a)
    h = np.where(bad, 0.0, h)
    k = np.where(bad, 0.0, k)
    big_f = _eccentric_longitude(lam, h, k, tol, max_iter)
    cf, sf = np.cos(big_f), np.sin(big_f)
    beta = np.sqrt(1.0 - h * h - k * k)
    b = 1.0 / (1.0 + beta)
    n = np.sqrt(mu / a ** 3)
    rn = a * (1.0 - k * cf - h * sf)
    x = a * ((1.0 - h * h * b) * cf + h * k * b * sf - k)
    y = a * ((1.0 - k * k * b) * sf + h * k * b * cf - h)
    xd = a * a * n / rn * (h * k * b * cf - (1.0 - h * h * b) * sf)
    yd = a * a * n / rn * ((1.0 - k * k * b) * cf - h * k * b * sf)
    s = 1.0 + p * p + q * q
    f_hat = np.column_stack([1.0 - p * p + q * q, 2.0 * p * q, -2.0 * p]) / s[:, None]
    g_hat = np.column_stack([2.0 * p * q, 1.0 + p * p - q * q, 2.0 * q]) / s[:, None]
    r = x[:, None] * f_hat + y[:, None] * g_hat
    v = xd[:, None] * f_hat + yd[:, None] * g_hat
    r[bad] = np.nan
    v[bad] = np.nan
    return r, v
