"""Exact Bayesian posteriors of orbits from angles-only too-short arcs.

The package computes the posterior of a six-dimensional orbit state given one
or two optical tracklets (topocentric right ascension and declination from one
ground site), compares it with Gaussian and mixture approximations, and tests
which Markov-chain Monte Carlo samplers recover it.

Units are km, s and rad throughout the library. Angles in arcseconds appear
only at the input and output of the scripts.

Modules
-------
constants
    WGS 84 and EGM96 constants, unit conversions.
site
    Ground site position and its inertial motion.
measurement
    Topocentric right ascension and declination with analytic partials.
kepler
    Universal-variable two-body propagation with an analytic state transition matrix.
j2
    Two-body plus J2 propagation with variational equations.
coordinates
    Attributable-plus-range, Cartesian and equinoctial coordinates, with Jacobians and
    their determinants.
observations
    Simulated tracklets and the polynomial attributable.
scenarios
    Truth orbits visible from the generic site.
likelihood
    Gaussian likelihood of the angles, with analytic Jacobians, batched over states.
admissible
    The admissible region, its closed-form energy condition, and the orbit-class priors.
reference
    Reference posterior on (range, range rate) and its importance-sampling check.
samplers
    Delayed-rejection adaptive Metropolis, the affine-invariant ensemble sampler and
    parallel tempering.
diagnostics
    Rank-normalized R-hat, bulk and tail effective sample size, Monte Carlo errors.
targets
    Test densities with known moments and exact samplers.
posterior
    The orbit posterior as a sampler target, starting points, and comparison with the reference.
calibration
    Exact prior draws and simulation-based calibration of the samplers.
approximations
    Batch least squares with Laplace approximations in three coordinate sets, the
    admissible-region Gaussian mixture, importance sampling from the region, and KL on a grid.
"""

__version__ = "0.1.0"

__all__ = ["__version__"]
