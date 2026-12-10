import numpy as np

from short_arc_posterior import constants as c


def test_j2_from_egm96_c20():
    # J2 = -sqrt(5) C20_normalized; the commonly quoted EGM96 value is 1.08262668e-3.
    assert abs(c.J2_EARTH - 1.08262668e-3) < 1e-11


def test_wgs84_derived_values():
    # e^2 = f (2 - f) = 6.69437999014e-3 for WGS 84.
    assert abs(c.ECC2_EARTH - 6.69437999014e-3) < 1e-14
    assert abs(c.ARCSEC * 206264.80624709636 - 1.0) < 1e-15
    assert abs(c.DEG - np.pi / 180.0) == 0.0
