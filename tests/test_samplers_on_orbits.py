"""Samplers on the orbit posterior against the reference posterior.

Acceptance test: the range and range-rate marginals of each sampler agree with
the reference within Monte Carlo error on three cases (LEO 20 s, GTO 120 s and
GEO 120 s tracklets with their class priors). Agreement is measured in each
reference decile bin, and in the mean and variance, as z-scores with the
Monte Carlo standard error from the sampler's own chains; all 24 must be
below 4. Slow: about a minute per sampler and case.
"""

from functools import lru_cache

import numpy as np
import pytest

from scenario_helpers import problem
from short_arc_posterior import diagnostics as D
from short_arc_posterior import posterior as P
from short_arc_posterior.reference import build_reference

CASES = [("leo", 20.0), ("gto", 120.0), ("geo", 120.0)]
RHAT_MAX = {"dram": 1.01, "tempering": 1.01, "stretch": 1.03}
SETTINGS = P.SamplerSettings(warmup=10_000, draws=20_000)


@lru_cache(maxsize=None)
def case(name, duration):
    lik, truth, att4, region, box = problem(name, duration)
    ref = build_reference(lik, region, att4, box)
    return P.OrbitPosterior(lik, region), att4, box, ref


@pytest.mark.slow
@pytest.mark.parametrize("sampler", ["dram", "stretch", "tempering"])
@pytest.mark.parametrize("name, duration", CASES, ids=[f"{n}-{d:g}s" for n, d in CASES])
def test_sampler_matches_reference(name, duration, sampler):
    post, att4, box, ref = case(name, duration)
    rng = np.random.default_rng([20261211, CASES.index((name, duration)), len(sampler)])
    ch = P.sample_posterior(post, att4, sampler, rng, SETTINGS, rho_range=box)
    ag = P.marginal_agreement(ch.samples, ref)
    assert ag.max_abs_z < 4.0, (ag.bin_z, ag.mean_z, ag.var_z)
    s = D.summary(ch.samples)
    assert np.all(s["rhat"] < RHAT_MAX[sampler])
    assert np.all(s["ess_bulk"] > 400)
