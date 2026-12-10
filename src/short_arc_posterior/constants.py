"""Physical constants and unit conversions.

Units: km, s, rad. Every constant is defined once, here, with its source.
"""

from __future__ import annotations

import math

#: Earth's gravitational parameter, km^3 s^-2. WGS 84 value GM = 3986004.418e8 m^3 s^-2
#: (NGA.STND.0036_1.0.0_WGS84, 2014).
MU_EARTH: float = 398600.4418

#: WGS 84 semi-major axis, km (NGA.STND.0036_1.0.0_WGS84, 2014).
R_EARTH: float = 6378.137

#: WGS 84 flattening, dimensionless (1/f = 298.257223563; same standard).
FLATTENING: float = 1.0 / 298.257223563

#: WGS 84 first eccentricity squared, e^2 = f (2 - f).
ECC2_EARTH: float = FLATTENING * (2.0 - FLATTENING)

#: WGS 84 nominal mean angular velocity of the Earth, rad s^-1 (same standard).
OMEGA_EARTH: float = 7.292115e-5

#: EGM96 fully normalized zonal coefficient C(2,0) (Lemoine et al. 1998, NASA/TP-1998-206861).
C20_NORMALIZED_EGM96: float = -0.484165371736e-3

#: Unnormalized J2 = -sqrt(5) * normalized C(2,0), dimensionless.
J2_EARTH: float = -math.sqrt(5.0) * C20_NORMALIZED_EGM96

#: One arcsecond in radians.
ARCSEC: float = math.pi / (180.0 * 3600.0)

#: One degree in radians.
DEG: float = math.pi / 180.0
