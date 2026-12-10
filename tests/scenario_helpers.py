"""Simulated single-tracklet problems shared by the likelihood and reference tests."""

import numpy as np

from short_arc_posterior.admissible import CLASSES, bounding_box
from short_arc_posterior.constants import ARCSEC
from short_arc_posterior.coordinates import cartesian_to_attributable
from short_arc_posterior.likelihood import Likelihood
from short_arc_posterior.observations import fit_attributable, simulate, tracklet_times
from short_arc_posterior.scenarios import TRUTHS
from short_arc_posterior.site import GENERIC_SITE


def problem(name, duration, n=10, seed=7, cls=None):
    """Likelihood, true state, starting attributable, class region and range box."""
    r, v = TRUTHS[name].state()
    obs = simulate(r, v, 0.0, [tracklet_times(0.0, duration, n)], GENERIC_SITE, ARCSEC,
                   np.random.default_rng(seed))
    lik = Likelihood(obs)
    rs, vs = GENERIC_SITE.state(0.0)
    truth = cartesian_to_attributable(r, v, rs, vs)
    att4 = fit_attributable(obs)
    region = CLASSES[cls or name]
    box = bounding_box(att4, rs, vs, region)
    return lik, truth, att4, region, box[:2]
