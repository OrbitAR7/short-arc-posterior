"""Two-body plus J2 propagation by numerical integration, with variational equations.

Units: km, s. Frame: inertial, with the Earth's symmetry axis along z (the same
simplification as `site`: no precession or nutation). Universal variables have
no J2 form, so this module integrates the equations of motion and the
variational equations d Phi/dt = A Phi with SciPy's DOP853.

J2 acceleration (Vallado 2013, zonal harmonic J2 in Cartesian form):

    a_J2 = k [x (1/r^5 - 5 z^2/r^7),  y (1/r^5 - 5 z^2/r^7),  z (3/r^5 - 5 z^2/r^7)],
    k = -(3/2) J2 mu R^2.
"""

from __future__ import annotations

import numpy as np
from scipy.integrate import solve_ivp

from .constants import J2_EARTH, MU_EARTH, R_EARTH

RTOL = 1e-12
ATOL_POS = 1e-9   # km
ATOL_VEL = 1e-12  # km/s


class IntegrationError(RuntimeError):
    """Raised when the numerical integrator fails."""


def acceleration(r: np.ndarray, mu: float = MU_EARTH, j2: float = J2_EARTH, re: float = R_EARTH) -> np.ndarray:
    """Point-mass plus J2 acceleration (km/s^2) at position r (km)."""
    x, y, z = r
    r2 = float(r @ r)
    rn = np.sqrt(r2)
    k = -1.5 * j2 * mu * re * re
    ir5 = 1.0 / (r2 * r2 * rn)
    ir7 = ir5 / r2
    u = ir5 - 5.0 * z * z * ir7
    w = 3.0 * ir5 - 5.0 * z * z * ir7
    return -mu * r / (r2 * rn) + k * np.array([x * u, y * u, z * w])


def acceleration_gradient(r: np.ndarray, mu: float = MU_EARTH, j2: float = J2_EARTH,
                          re: float = R_EARTH) -> np.ndarray:
    """Gradient d a / d r (1/s^2), shape (3, 3), of `acceleration`."""
    x, y, z = r
    r2 = float(r @ r)
    rn = np.sqrt(r2)
    ir3 = 1.0 / (r2 * rn)
    ir5 = ir3 / r2
    ir7 = ir5 / r2
    ir9 = ir7 / r2
    g = mu * (3.0 * np.outer(r, r) * ir5 - np.eye(3) * ir3)
    k = -1.5 * j2 * mu * re * re
    ez = np.array([0.0, 0.0, 1.0])
    u = ir5 - 5.0 * z * z * ir7
    w = 3.0 * ir5 - 5.0 * z * z * ir7
    du = -5.0 * ir7 * r + 35.0 * z * z * ir9 * r - 10.0 * z * ir7 * ez
    dw = -15.0 * ir7 * r + 35.0 * z * z * ir9 * r - 10.0 * z * ir7 * ez
    gj = np.empty((3, 3))
    gj[0] = np.array([u, 0.0, 0.0]) + x * du
    gj[1] = np.array([0.0, u, 0.0]) + y * du
    gj[2] = w * ez + z * dw
    return g + k * gj


def propagate(r0, v0, dt, j2: float = J2_EARTH, stm: bool = False, mu: float = MU_EARTH):
    """Propagate a state under point-mass gravity plus J2.

    Parameters
    ----------
    r0, v0 : array (3,)
        Initial position (km) and velocity (km/s).
    dt : float or array (m,)
        Output times since the initial epoch, s, all of one sign (or zero).
    j2 : float
        J2 coefficient; 0 gives the two-body problem.
    stm : bool
        Also integrate and return the state transition matrix.

    Returns
    -------
    r, v : arrays (m, 3); phi : array (m, 6, 6) if stm is True.
    """
    dt = np.atleast_1d(np.asarray(dt, dtype=float))
    if np.any(dt > 0) and np.any(dt < 0):
        raise ValueError("output times must all lie on one side of the initial epoch")
    x0 = np.concatenate([np.asarray(r0, float), np.asarray(v0, float)])
    span = float(dt[np.argmax(np.abs(dt))]) if dt.size else 0.0

    def rhs(_t, y):
        r, v = y[:3], y[3:6]
        out = np.empty_like(y)
        out[:3] = v
        out[3:6] = acceleration(r, mu, j2)
        if stm:
            phi = y[6:].reshape(6, 6)
            a = np.zeros((6, 6))
            a[:3, 3:] = np.eye(3)
            a[3:, :3] = acceleration_gradient(r, mu, j2)
            out[6:] = (a @ phi).ravel()
        return out

    y0 = np.concatenate([x0, np.eye(6).ravel()]) if stm else x0
    atol = np.concatenate([np.full(3, ATOL_POS), np.full(3, ATOL_VEL)])
    if stm:
        atol = np.concatenate([atol, np.full(36, 1e-12)])
    if span == 0.0:
        ys = np.repeat(y0[None, :], dt.size, axis=0)
    else:
        order = np.argsort(np.abs(dt), kind="stable")
        sol = solve_ivp(rhs, (0.0, span), y0, method="DOP853", t_eval=dt[order], rtol=RTOL, atol=atol)
        if not sol.success:
            raise IntegrationError(sol.message)
        ys = np.empty((dt.size, y0.size))
        ys[order] = sol.y.T
    r, v = ys[:, :3], ys[:, 3:6]
    if stm:
        return r, v, ys[:, 6:].reshape(-1, 6, 6)
    return r, v
