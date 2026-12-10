"""Simulated angles-only tracklets.

Units: s for times, rad for angles, km and km/s for states. A set of observations
holds one or more tracklets from one site; the state being estimated is the
object's state at the reference epoch t_ref.

Noise model: independent Gaussian errors of standard deviation sigma (rad) in
declination and in right ascension times cos(declination), i.e. sigma of arc length
in each direction on the sky.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import kepler
from .measurement import radec
from .site import Site


@dataclass(frozen=True)
class Observations:
    """Angles-only observations.

    Attributes
    ----------
    t : (n,) observation times, s.
    ra, dec : (n,) observed right ascension in [0, 2 pi) and declination, rad.
    sigma : noise standard deviation (arc length), rad.
    site : the observing site.
    t_ref : reference epoch of the estimated state, s.
    tracklet : (n,) integer tracklet index of each observation, 0 for the first.
    """

    t: np.ndarray
    ra: np.ndarray
    dec: np.ndarray
    sigma: float
    site: Site
    t_ref: float
    tracklet: np.ndarray

    @property
    def n(self) -> int:
        return int(self.t.size)


def tracklet_times(center: float, duration: float, n: int) -> np.ndarray:
    """n equally spaced times (s) spanning duration (s), centred on center (s)."""
    if n < 2:
        raise ValueError("a tracklet needs at least two observations")
    return center + duration * (np.arange(n) / (n - 1) - 0.5)


def true_angles(r_ref, v_ref, t_ref: float, times, site: Site) -> tuple[np.ndarray, np.ndarray]:
    """Noise-free right ascension and declination (rad) of a two-body orbit at the given times."""
    times = np.asarray(times, dtype=float)
    r, _ = kepler.propagate(r_ref, v_ref, times - t_ref)
    pos, _ = site.state(times)
    return radec(r - pos)


def simulate(r_ref, v_ref, t_ref: float, tracklets: list[np.ndarray], site: Site, sigma: float,
             rng: np.random.Generator) -> Observations:
    """Simulate tracklets of a two-body orbit with state (r_ref, v_ref) at t_ref.

    tracklets is a list of time arrays (s), one per tracklet. Noise is added as described in the
    module docstring.
    """
    times = np.concatenate([np.asarray(tk, dtype=float) for tk in tracklets])
    ids = np.concatenate([np.full(len(tk), k) for k, tk in enumerate(tracklets)])
    ra, dec = true_angles(r_ref, v_ref, t_ref, times, site)
    dec_obs = dec + sigma * rng.standard_normal(dec.size)
    ra_obs = np.mod(ra + sigma / np.cos(dec) * rng.standard_normal(ra.size), 2.0 * np.pi)
    return Observations(t=times, ra=ra_obs, dec=dec_obs, sigma=float(sigma), site=site,
                        t_ref=float(t_ref), tracklet=ids)


def fit_attributable(obs: Observations, tracklet: int = 0) -> np.ndarray:
    """Attributable (alpha, delta, alpha_dot, delta_dot) at obs.t_ref from a quadratic fit in time.

    Least-squares fit of alpha (unwrapped) and delta to c0 + c1 dt + c2 dt^2 over one tracklet,
    with dt = t - t_ref (Milani et al. 2004 use the same polynomial attributable). A linear fit
    is used for two observations. Used as a starting point; the likelihood refines it.
    """
    sel = obs.tracklet == tracklet
    dt = obs.t[sel] - obs.t_ref
    ra = np.unwrap(obs.ra[sel])
    deg = 2 if sel.sum() >= 3 else 1
    a = np.vander(dt, deg + 1, increasing=True)
    c_ra = np.linalg.lstsq(a, ra, rcond=None)[0]
    c_dec = np.linalg.lstsq(a, obs.dec[sel], rcond=None)[0]
    return np.array([np.mod(c_ra[0], 2.0 * np.pi), c_dec[0], c_ra[1], c_dec[1]])
