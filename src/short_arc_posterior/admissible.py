"""The admissible region and the orbit-class priors.

Units: km, s, rad. The prior on the state x = (alpha, delta, alpha_dot, delta_dot, rho, rho_dot)
at the reference epoch is uniform on the set of states whose two-body orbit is
bound, has perigee radius at least rp_min, and has semi-major axis and eccentricity
inside the class bounds (Milani et al. 2004 for the energy condition; Tommei, Milani
and Rossi 2007 for Earth-orbiting objects). By default the attributable directions are not
bounded by the prior: the observations confine them far inside any reasonable box, so a flat
prior on them only adds a constant.

Without a limit on declination this prior is improper. At fixed (alpha, delta, rho) the map
(alpha_dot, delta_dot, rho_dot) -> v has determinant rho^2 cos(delta), so the volume of bound
states grows as 1 / cos(delta) and its integral over delta diverges at the celestial poles.
The posterior is still proper, because the data fix the direction. Drawing from the prior,
as simulation-based calibration must, needs the optional sky limits: |delta| <= dec_max and a
geocentric elevation of at least el_min, the angle between the line of sight and the plane
normal to the site's position vector. Above that plane the line of sight cannot pass through
the Earth.

Closed form of the energy condition (Milani et al. 2004). With line of sight u,
w = alpha_dot du/dalpha + delta_dot du/ddelta and site state (R, R_dot) at the epoch,

    2E = (rho_dot + c1)^2 - c1^2 + eta^2 rho^2 + c2 rho + c3 - 2 mu / |R + rho u|,

with c1 = R_dot . u, eta^2 = alpha_dot^2 cos^2 delta + delta_dot^2, c2 = 2 R_dot . w and
c3 = |R_dot|^2. So E <= E_bar if and only if (rho_dot + c1)^2 <= W(rho; E_bar) with

    W(rho; E_bar) = 2 E_bar + c1^2 - eta^2 rho^2 - c2 rho - c3 + 2 mu / |R + rho u|.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .constants import MU_EARTH, OMEGA_EARTH, R_EARTH
from .coordinates import _los_basis, attributable_to_cartesian

#: Radius of a geostationary orbit, km: (mu / omega_E^2)^(1/3) with the WGS 84 values (42,164.17 km).
R_GEO = (MU_EARTH / OMEGA_EARTH ** 2) ** (1.0 / 3.0)


@dataclass(frozen=True)
class Region:
    """Admissible region and class bounds.

    rp_min : minimum perigee radius, km.
    a_min, a_max : semi-major axis bounds, km.
    e_min, e_max : eccentricity bounds.
    dec_max : optional bound on |declination|, rad.
    el_min : optional minimum geocentric elevation of the line of sight, rad.
    """

    rp_min: float = R_EARTH + 100.0
    a_min: float = 0.0
    a_max: float = 1.5 * R_GEO
    e_min: float = 0.0
    e_max: float = 1.0
    dec_max: float | None = None
    el_min: float | None = None

    @property
    def proper(self) -> bool:
        """Whether the prior integrates to a finite volume (needs the declination limit)."""
        return self.dec_max is not None and self.dec_max < 0.5 * np.pi

    def contains(self, x, site_pos, site_vel) -> np.ndarray:
        """True where states x (..., 6) satisfy every constraint."""
        x = np.asarray(x, dtype=float)
        r, v = attributable_to_cartesian(x, site_pos, site_vel)
        a, e, rp = orbit_size_shape(r, v)
        ok = ((a > 0.0) & (rp >= self.rp_min) & (a >= self.a_min) & (a <= self.a_max)
              & (e >= self.e_min) & (e <= self.e_max))
        if self.dec_max is not None:
            ok &= np.abs(x[..., 1]) <= self.dec_max
        if self.el_min is not None:
            ok &= sky_elevation(x[..., 0], x[..., 1], site_pos) >= self.el_min
        return ok


def sky_elevation(alpha, delta, site_pos) -> np.ndarray:
    """Geocentric elevation (rad) of the line of sight (alpha, delta) seen from site_pos."""
    u = _los_basis(alpha, delta)[0]
    up = np.asarray(site_pos, float) / np.linalg.norm(site_pos)
    return np.arcsin(np.clip(u @ up, -1.0, 1.0))


def orbit_size_shape(r, v, mu: float = MU_EARTH):
    """Semi-major axis (km; negative if unbound), eccentricity and perigee radius (km)."""
    rn = np.linalg.norm(r, axis=-1)
    v2 = np.sum(v * v, axis=-1)
    a = 1.0 / (2.0 / rn - v2 / mu)
    h = np.cross(r, v)
    e = np.linalg.norm(np.cross(v, h) / mu - r / rn[..., None], axis=-1)
    rp = np.sum(h * h, axis=-1) / (mu * (1.0 + e))
    return a, e, rp


#: Orbit-class priors. Each is the general admissible region intersected with a box in (a, e).
#: The boxes are choices for this study, wide around the truth orbits in `scenarios`.
CLASSES: dict[str, Region] = {
    "any": Region(),
    "leo": Region(a_min=R_EARTH + 200.0, a_max=R_EARTH + 2000.0),
    "gto": Region(a_min=20_000.0, a_max=30_000.0, e_min=0.6, e_max=0.8),
    "geo": Region(a_min=R_GEO - 1000.0, a_max=R_GEO + 1000.0, e_max=0.05),
}


def energy_coefficients(att4, site_pos, site_vel):
    """(c1, eta^2, c2, c3, u) of the closed-form energy condition for attributable(s) att4 (..., 4)."""
    att4 = np.asarray(att4, dtype=float)
    al, de, ald, ded = np.moveaxis(att4, -1, 0)
    u, u_a, u_d, *_ = _los_basis(al, de)
    w = ald[..., None] * u_a + ded[..., None] * u_d
    site_vel = np.asarray(site_vel, float)
    c1 = np.sum(site_vel * u, axis=-1)
    eta2 = ald ** 2 * np.cos(de) ** 2 + ded ** 2
    c2 = 2.0 * np.sum(site_vel * w, axis=-1)
    c3 = float(site_vel @ site_vel)
    return c1, eta2, c2, c3, u


def energy_closed_form(att, site_pos, site_vel, mu: float = MU_EARTH) -> np.ndarray:
    """Two-body specific energy (km^2/s^2) of states att (..., 6) from the closed form above."""
    att = np.asarray(att, dtype=float)
    c1, eta2, c2, c3, u = energy_coefficients(att[..., :4], site_pos, site_vel)
    rho, rhod = att[..., 4], att[..., 5]
    rn = np.linalg.norm(np.asarray(site_pos, float) + rho[..., None] * u, axis=-1)
    return 0.5 * ((rhod + c1) ** 2 - c1 ** 2 + eta2 * rho ** 2 + c2 * rho + c3) - mu / rn


def rhodot_interval(att4, site_pos, site_vel, rho, a_bound: float, mu: float = MU_EARTH):
    """Range-rate interval (lo, hi), km/s, on which a <= a_bound (bound orbits), for each rho (km).

    Returns NaN where the interval is empty. From (rho_dot + c1)^2 <= W(rho; -mu / (2 a_bound)).
    """
    c1, eta2, c2, c3, u = energy_coefficients(np.asarray(att4, float), site_pos, site_vel)
    rho = np.asarray(rho, dtype=float)
    rn = np.linalg.norm(np.asarray(site_pos, float) + rho[..., None] * u, axis=-1)
    w = -mu / a_bound + c1 ** 2 - eta2 * rho ** 2 - c2 * rho - c3 + 2.0 * mu / rn
    root = np.sqrt(np.where(w >= 0.0, w, np.nan))
    return -c1 - root, -c1 + root


def min_range(att4, site_pos, r_min: float) -> float:
    """Smallest range (km) along the line of sight at which the geocentric radius reaches r_min."""
    _, _, _, _, u = energy_coefficients(np.asarray(att4, float), site_pos, np.zeros(3))
    site_pos = np.asarray(site_pos, float)
    b = float(site_pos @ u)
    disc = b * b - float(site_pos @ site_pos) + r_min ** 2
    return max(0.0, -b + np.sqrt(max(disc, 0.0)))


def bounding_box(att4, site_pos, site_vel, region: Region, margin: float = 0.02, n: int = 20_001):
    """Box (rho_lo, rho_hi, rhodot_lo, rhodot_hi) containing the region's states for this attributable.

    Uses the closed-form a <= a_max condition on a fine sweep in rho and the perigee-floor range
    bound, widened by `margin` (fraction of each side) to allow for attributable uncertainty.
    """
    rho_lo = min_range(att4, site_pos, region.rp_min)
    rho_hi_cap = 2.0 * region.a_max + float(np.linalg.norm(site_pos))
    rho = np.linspace(rho_lo, rho_hi_cap, n)
    lo, hi = rhodot_interval(att4, site_pos, site_vel, rho, region.a_max)
    ok = np.isfinite(lo)
    if not np.any(ok):
        raise ValueError("the admissible region is empty for this attributable")
    r_lo, r_hi = rho[ok].min(), rho[ok].max()
    step = rho[1] - rho[0]
    r_lo, r_hi = max(rho_lo, r_lo - step), r_hi + step
    d_lo, d_hi = np.nanmin(lo), np.nanmax(hi)
    pad_r = margin * (r_hi - r_lo)
    pad_d = margin * (d_hi - d_lo)
    return max(rho_lo, r_lo - pad_r), r_hi + pad_r, d_lo - pad_d, d_hi + pad_d
