import numpy as np

from short_arc_posterior.constants import FLATTENING, OMEGA_EARTH, R_EARTH
from short_arc_posterior.site import GENERIC_SITE, Site, geodetic_to_ecef


def test_equator_and_pole():
    assert np.allclose(geodetic_to_ecef(0.0, 0.0, 0.0), [R_EARTH, 0.0, 0.0], atol=1e-12)
    pole = geodetic_to_ecef(np.pi / 2, 0.0, 0.0)
    # polar radius b = a (1 - f)
    assert abs(pole[2] - R_EARTH * (1.0 - FLATTENING)) < 1e-9
    assert abs(pole[0]) < 1e-9


def test_height_moves_along_the_normal():
    lat, lon = 0.7, -1.2
    d = geodetic_to_ecef(lat, lon, 1.0) - geodetic_to_ecef(lat, lon, 0.0)
    normal = np.array([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)])
    assert np.allclose(d, normal, atol=1e-12)


def test_inertial_motion_is_rotation_about_z():
    site = Site(lat=0.5, lon=0.3, height=0.2, theta0=1.1)
    t = np.array([0.0, 1000.0, 20_000.0, 40_000.0])
    pos, vel = site.state(t)
    assert pos.shape == (4, 3)
    # constant height above the equatorial plane and constant distance from the axis
    assert np.allclose(pos[:, 2], site.ecef[2])
    assert np.allclose(np.hypot(pos[:, 0], pos[:, 1]), np.hypot(*site.ecef[:2]))
    # velocity is omega x R
    omega = np.array([0.0, 0.0, OMEGA_EARTH])
    assert np.allclose(vel, np.cross(omega, pos), atol=1e-15)
    # rotation angle advances at omega_E
    ang = np.unwrap(np.arctan2(pos[:, 1], pos[:, 0]))
    assert np.allclose(np.diff(ang), OMEGA_EARTH * np.diff(t), atol=1e-12)


def test_scalar_time_and_generic_site():
    pos, vel = GENERIC_SITE.state(0.0)
    assert pos.shape == (3,) and vel.shape == (3,)
    assert abs(np.degrees(np.arctan2(pos[2], np.hypot(pos[0], pos[1]))) - 29.83) < 0.01  # geocentric latitude
