"""Gaussian likelihood of angles-only observations for states in attributable-plus-range coordinates.

Units: rad, s, km. The state x = (alpha, delta, alpha_dot, delta_dot, rho, rho_dot) is given at
the observations' reference epoch, relative to the site at that epoch, and propagated by
two-body motion (universal variables). All functions accept a batch of states, shape (N, 6).

Whitened residuals are e = (r_alpha, r_delta) / sigma with
r_alpha = wrap(alpha_obs - alpha_pred) cos(delta_obs) and r_delta = delta_obs - delta_pred,
so log L = -1/2 |e|^2 - 2n log(sigma sqrt(2 pi)) for n observations (2n scalars).
"""

from __future__ import annotations

import numpy as np

from . import kepler
from .coordinates import attributable_jacobian, attributable_to_cartesian
from .measurement import radec, radec_partials, wrap_pi
from .observations import Observations


class Likelihood:
    """Likelihood of the observations as a function of the attributable-plus-range state."""

    def __init__(self, obs: Observations):
        self.obs = obs
        self.dt = obs.t - obs.t_ref
        self.site_pos, _ = obs.site.state(obs.t)                 # (n, 3)
        self.ref_pos, self.ref_vel = obs.site.state(obs.t_ref)  # (3,)
        self.cos_dec = np.cos(obs.dec)
        self.log_norm = -2.0 * obs.n * np.log(obs.sigma * np.sqrt(2.0 * np.pi))

    def cartesian(self, x):
        """Inertial position and velocity at t_ref for states x (N, 6)."""
        return attributable_to_cartesian(x, self.ref_pos, self.ref_vel)

    def predict(self, x) -> tuple[np.ndarray, np.ndarray]:
        """Predicted right ascension and declination, each (N, n)."""
        r0, v0 = self.cartesian(np.atleast_2d(x))
        r, _ = kepler.propagate(r0, v0, self.dt)
        return radec(r - self.site_pos)

    def residuals(self, x) -> np.ndarray:
        """Whitened residuals (N, 2n): right ascension block first, then declination."""
        ra, dec = self.predict(x)
        return self._whiten(ra, dec)

    def _whiten(self, ra, dec):
        o = self.obs
        r_a = wrap_pi(o.ra - ra) * self.cos_dec / o.sigma
        r_d = (o.dec - dec) / o.sigma
        return np.concatenate([r_a, r_d], axis=-1)

    def log_likelihood(self, x) -> np.ndarray:
        """log L for states x (N, 6), shape (N,)."""
        e = self.residuals(x)
        return -0.5 * np.einsum("ij,ij->i", e, e) + self.log_norm

    def residuals_and_jacobian(self, x) -> tuple[np.ndarray, np.ndarray]:
        """Whitened residuals (N, 2n) and their Jacobian d e / d x (N, 2n, 6).

        Chain rule: d(alpha, delta)/d rho_i (analytic) times d r_i / d(r0, v0) (rows 1-3 of the
        analytic state transition matrix) times d(r0, v0)/d x (analytic attributable Jacobian).
        """
        x = np.atleast_2d(np.asarray(x, dtype=float))
        r0, v0 = self.cartesian(x)
        r, _, phi = kepler.propagate(r0, v0, self.dt, stm=True)    # (N, n, 3), (N, n, 6, 6)
        los = r - self.site_pos
        ra, dec = radec(los)
        e = self._whiten(ra, dec)
        d_angles = radec_partials(los)                                # (N, n, 2, 3)
        d_x0 = np.einsum("nkij,nkjl->nkil", d_angles, phi[..., :3, :])   # (N, n, 2, 6)
        d_x = np.einsum("nkil,nlm->nkim", d_x0, attributable_jacobian(x))
        sigma = self.obs.sigma
        jac = np.concatenate([-d_x[:, :, 0, :] * (self.cos_dec / sigma)[None, :, None],
                              -d_x[:, :, 1, :] / sigma], axis=1)
        return e, jac
