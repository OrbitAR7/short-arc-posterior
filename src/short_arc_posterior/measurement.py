"""Topocentric right ascension and declination, and their partial derivatives.

Units: km for positions, rad for angles. Frame: inertial. The line of sight is
the geometric vector from site to object at the same instant: light time and
aberration are ignored (consistent between simulation and inversion).
"""

from __future__ import annotations

import numpy as np


def wrap_pi(a):
    """Wrap angle(s) to (-pi, pi]."""
    return np.pi - np.mod(np.pi - np.asarray(a, dtype=float), 2.0 * np.pi)


def radec(rho_vec: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Right ascension in [0, 2 pi) and declination in [-pi/2, pi/2] of line-of-sight vector(s) (..., 3)."""
    rho_vec = np.asarray(rho_vec, dtype=float)
    x, y, z = rho_vec[..., 0], rho_vec[..., 1], rho_vec[..., 2]
    ra = np.mod(np.arctan2(y, x), 2.0 * np.pi)
    dec = np.arctan2(z, np.hypot(x, y))
    return ra, dec


def radec_partials(rho_vec: np.ndarray) -> np.ndarray:
    """Jacobian d(ra, dec)/d(rho_vec), shape (..., 2, 3).

    d ra / d rho = (-y, x, 0) / (x^2 + y^2);
    d dec / d rho = (-x z, -y z, x^2 + y^2) / (rho^2 sqrt(x^2 + y^2)).
    """
    rho_vec = np.asarray(rho_vec, dtype=float)
    x, y, z = rho_vec[..., 0], rho_vec[..., 1], rho_vec[..., 2]
    s2 = x * x + y * y
    s = np.sqrt(s2)
    r2 = s2 + z * z
    zero = np.zeros_like(x)
    dra = np.stack([-y / s2, x / s2, zero], axis=-1)
    ddec = np.stack([-x * z / (r2 * s), -y * z / (r2 * s), s / r2], axis=-1)
    return np.stack([dra, ddec], axis=-2)


def angle_residuals(ra_obs, dec_obs, ra_pred, dec_pred) -> tuple[np.ndarray, np.ndarray]:
    """Residuals (observed - predicted) in rad: right ascension wrapped to (-pi, pi] and scaled by
    cos(dec_obs), so both components are arc lengths on the sky."""
    dra = wrap_pi(np.asarray(ra_obs) - np.asarray(ra_pred)) * np.cos(dec_obs)
    ddec = np.asarray(dec_obs) - np.asarray(dec_pred)
    return dra, ddec
