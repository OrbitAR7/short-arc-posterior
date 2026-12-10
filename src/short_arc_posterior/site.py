"""Ground observing site: geodetic position and its inertial motion.

Units: km, s, rad. Frames: the Earth-fixed frame is the WGS 84 frame; the
inertial frame is GCRF treated as inertial. The two are related by a rotation
about the z axis by the Earth rotation angle theta(t) = theta0 + omega_E t,
with omega_E the WGS 84 rate. Precession, nutation and polar motion are
ignored: observations are simulated with the same model that inverts them,
so the simplification does not bias the inference. theta0, the angle at t = 0,
is a scenario parameter.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .constants import ECC2_EARTH, OMEGA_EARTH, R_EARTH


def geodetic_to_ecef(lat: float, lon: float, height: float) -> np.ndarray:
    """Earth-fixed position (km) of a point at geodetic latitude and longitude (rad) and height (km).

    Standard ellipsoid formula with prime-vertical radius N = a / sqrt(1 - e^2 sin^2 lat)
    (e.g. NGA.STND.0036_1.0.0_WGS84, section 4).
    """
    s, c = np.sin(lat), np.cos(lat)
    n = R_EARTH / np.sqrt(1.0 - ECC2_EARTH * s * s)
    return np.array([(n + height) * c * np.cos(lon),
                     (n + height) * c * np.sin(lon),
                     (n * (1.0 - ECC2_EARTH) + height) * s])


@dataclass(frozen=True)
class Site:
    """A fixed ground site.

    Attributes
    ----------
    lat, lon : float
        Geodetic latitude and longitude, rad.
    height : float
        Height above the WGS 84 ellipsoid, km.
    theta0 : float
        Earth rotation angle at t = 0, rad.
    """

    lat: float
    lon: float
    height: float = 0.0
    theta0: float = 0.0

    @property
    def ecef(self) -> np.ndarray:
        """Earth-fixed position, km."""
        return geodetic_to_ecef(self.lat, self.lon, self.height)

    def state(self, t) -> tuple[np.ndarray, np.ndarray]:
        """Inertial position (km) and velocity (km/s) at time(s) t (s).

        Returns arrays of shape (3,) for scalar t, or (m, 3) for t of shape (m,).
        Velocity is omega x R for rotation about z.
        """
        t = np.asarray(t, dtype=float)
        th = self.theta0 + OMEGA_EARTH * t
        x, y, z = self.ecef
        c, s = np.cos(th), np.sin(th)
        pos = np.stack([c * x - s * y, s * x + c * y, np.full_like(th, z)], axis=-1)
        vel = np.stack([-OMEGA_EARTH * pos[..., 1], OMEGA_EARTH * pos[..., 0], np.zeros_like(th)], axis=-1)
        return pos, vel


#: Generic site used throughout the studies: 30 deg N, 0 deg E, sea level. Not a real observatory.
GENERIC_SITE = Site(lat=np.deg2rad(30.0), lon=0.0, height=0.0, theta0=0.0)


def elevation(site: Site, r_obj: np.ndarray, t) -> np.ndarray:
    """Elevation (rad) of object position(s) r_obj (km, inertial) above the site's horizon at time(s) t.

    The horizon is the plane normal to the geodetic vertical.
    """
    pos, _ = site.state(t)
    th = site.theta0 + OMEGA_EARTH * np.asarray(t, dtype=float)
    up = np.stack([np.cos(site.lat) * np.cos(site.lon + th),
                   np.cos(site.lat) * np.sin(site.lon + th),
                   np.full_like(th, np.sin(site.lat))], axis=-1)
    los = np.asarray(r_obj, float) - pos
    return np.arcsin(np.sum(los * up, axis=-1) / np.linalg.norm(los, axis=-1))
