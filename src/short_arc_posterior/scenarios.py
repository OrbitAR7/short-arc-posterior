"""Truth orbits for the simulated scenarios.

Each truth orbit is placed so that the object is visible from the generic site at
t = 0: the object's geocentric direction is set to a chosen latitude on the site's
meridian, and the orbit is built through that point with the given size, shape,
inclination and true anomaly. Units: km, s, rad.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .constants import MU_EARTH, R_EARTH
from .site import GENERIC_SITE, Site


@dataclass(frozen=True)
class TruthOrbit:
    """Orbit through a given geocentric latitude on the site meridian at t = 0.

    a (km), e, inc (rad), true anomaly nu (rad), object latitude lat (rad) and
    branch (+1 ascending, -1 descending through that latitude).
    """

    a: float
    e: float
    inc: float
    nu: float
    lat: float
    branch: int = 1

    def state(self, site: Site = GENERIC_SITE) -> tuple[np.ndarray, np.ndarray]:
        """Inertial position (km) and velocity (km/s) at t = 0."""
        lon = site.lon + site.theta0
        r_hat = np.array([np.cos(self.lat) * np.cos(lon), np.cos(self.lat) * np.sin(lon), np.sin(self.lat)])
        east = np.array([-np.sin(lon), np.cos(lon), 0.0])
        north = np.cross(r_hat, east)
        c2 = np.cos(self.inc) / np.cos(self.lat)
        if abs(c2) > 1.0:
            raise ValueError("an orbit of this inclination cannot reach this latitude")
        h_hat = self.branch * np.sqrt(1.0 - c2 * c2) * east + c2 * north
        t_hat = np.cross(h_hat, r_hat)
        p = self.a * (1.0 - self.e ** 2)
        rn = p / (1.0 + self.e * np.cos(self.nu))
        vr = np.sqrt(MU_EARTH / p) * self.e * np.sin(self.nu)
        vt = np.sqrt(MU_EARTH / p) * (1.0 + self.e * np.cos(self.nu))
        return rn * r_hat, vr * r_hat + vt * t_hat


DEG = np.pi / 180.0

#: Truth orbits, one per orbit class. The LEO object passes nearly overhead; the GTO object is
#: outbound at true anomaly 150 deg near 20 deg N; the GEO object sits on the site's meridian.
TRUTHS: dict[str, TruthOrbit] = {
    "leo": TruthOrbit(a=R_EARTH + 550.0, e=0.001, inc=53.0 * DEG, nu=40.0 * DEG, lat=29.8 * DEG),
    "gto": TruthOrbit(a=24_400.0, e=0.73, inc=27.0 * DEG, nu=150.0 * DEG, lat=20.0 * DEG),
    "geo": TruthOrbit(a=42_164.0, e=0.0002, inc=0.05 * DEG, nu=0.0, lat=0.0),
}


def single_tracklet(name: str, duration: float, n: int = 10, sigma: float | None = None, seed: int = 7,
                    cls: str | None = None, region=None):
    """Simulated one-tracklet problem for a truth orbit: (likelihood, true state, polynomial
    attributable, region, (rho_lo, rho_hi) box).

    The tracklet has n angles over `duration` s centred on t = 0, with noise sigma (default 1
    arcsec), from the generic site. The region is `region` if given, else the class `cls`
    (default: the truth's own class).
    """
    from .admissible import CLASSES, bounding_box
    from .constants import ARCSEC
    from .coordinates import cartesian_to_attributable
    from .likelihood import Likelihood
    from .observations import fit_attributable, simulate, tracklet_times

    r, v = TRUTHS[name].state()
    obs = simulate(r, v, 0.0, [tracklet_times(0.0, duration, n)], GENERIC_SITE,
                   ARCSEC if sigma is None else sigma, np.random.default_rng(seed))
    lik = Likelihood(obs)
    rs, vs = GENERIC_SITE.state(0.0)
    truth = cartesian_to_attributable(r, v, rs, vs)
    att4 = fit_attributable(obs)
    reg = region if region is not None else CLASSES[cls or name]
    box = bounding_box(att4, rs, vs, reg)
    return lik, truth, att4, reg, box[:2]
