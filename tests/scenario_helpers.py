"""Simulated single-tracklet problems shared by the likelihood and reference tests."""

from short_arc_posterior.scenarios import single_tracklet


def problem(name, duration, n=10, seed=7, cls=None):
    """Likelihood, true state, starting attributable, class region and range box."""
    return single_tracklet(name, duration, n=n, seed=seed, cls=cls)
