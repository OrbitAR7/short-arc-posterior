"""Reference posterior: admissibility probability, agreement with importance sampling, and
stability when the starting grid is doubled."""

import numpy as np
import pytest

from short_arc_posterior.coordinates import attributable_to_cartesian
from short_arc_posterior.admissible import orbit_size_shape
from short_arc_posterior.reference import (build_reference, class_branches, conditional_fit,
                                           importance_check, log_prob_admissible)

from scenario_helpers import problem


def test_admissibility_probability_matches_monte_carlo():
    # At a point where the fitted state sits near the GEO class's semi-major-axis bound, compare
    # the linearized probability with direct sampling of the attributable's Gaussian.
    lik, truth, att4, region, _ = problem("geo", 30.0)
    rho = np.linspace(truth[4] - 3000, truth[4] + 3000, 61)
    fit = conditional_fit(lik, np.stack([rho, np.full_like(rho, truth[5])], 1), att4, region)
    k = int(np.argmin(np.abs(fit.log_p_admissible - np.log(0.5))))
    p_lin = np.exp(fit.log_p_admissible[k])
    assert 0.05 < p_lin < 0.95
    rng = np.random.default_rng(2)
    chol = np.linalg.cholesky(np.linalg.inv(fit.hess[k]))
    xs = np.tile(fit.x[k], (40_000, 1))
    xs[:, :4] += rng.standard_normal((40_000, 4)) @ chol.T
    p_mc = region.contains(xs, lik.ref_pos, lik.ref_vel).mean()
    assert abs(p_lin - p_mc) < 4 * np.sqrt(p_mc * (1 - p_mc) / 40_000) + 0.005


def test_admissibility_probability_limits():
    lik, truth, att4, region, _ = problem("geo", 120.0)
    fit = conditional_fit(lik, np.array([truth[4:]]), att4, region)
    assert fit.log_p_admissible[0] > np.log(0.999)
    far = log_prob_admissible(fit.x * [1, 1, 1, 1, 0.5, 1], fit.hess, region, lik.ref_pos, lik.ref_vel)
    assert far[0] < -50


def test_class_branches_bracket_the_semimajor_axis_bounds():
    lik, truth, att4, region, _ = problem("geo", 120.0)
    rho = np.linspace(30_000, 40_000, 41)
    (l0, h0), (l1, h1) = class_branches(att4, lik, region, rho, margin=0.0)
    for k in np.flatnonzero(np.isfinite(l0)):
        for rd in (0.5 * (l0[k] + h0[k]), 0.5 * (l1[k] + h1[k])):
            x = np.concatenate([att4, [rho[k], rd]])
            a, _, _ = orbit_size_shape(*attributable_to_cartesian(x, lik.ref_pos, lik.ref_vel))
            assert region.a_min <= a <= region.a_max


def _check_against_importance_sampling(ref, lik, region, att4, n=6000, seed=3):
    chk = importance_check(lik, region, ref, att4, n, np.random.default_rng(seed))
    # The integral of the normalized grid posterior is one exactly when exp(log_z) is the true
    # normalizer; importance sampling estimates that normalizer without the Laplace step.
    assert abs(chk["log_z"] - ref.log_z) < 4 * chk["log_z_se"] + 0.003
    sd = np.sqrt(np.diag(ref.cov()))
    assert np.all(np.abs(chk["mean"] - ref.mean()) < 0.1 * sd)
    assert np.all(np.abs(np.sqrt(np.diag(chk["cov"])) / sd - 1) < 0.03)
    return chk


def test_reference_on_a_short_leo_tracklet():
    lik, truth, att4, region, box = problem("leo", 20.0)
    ref = build_reference(lik, region, att4, box, n0=32, n_sweep=600)
    assert abs(ref.prob.sum() - 1.0) < 1e-12
    _check_against_importance_sampling(ref, lik, region, att4)
    # the truth is within the bulk of the posterior
    z = (truth[4:] - ref.mean()) / np.sqrt(np.diag(ref.cov()))
    assert np.all(np.abs(z) < 4)


def _tv(p, q):
    return 0.5 * np.sum(np.abs(p - q))


@pytest.mark.slow
@pytest.mark.parametrize("name,duration,cls", [("leo", 20.0, None), ("gto", 120.0, None), ("geo", 120.0, None),
                                               ("geo", 600.0, None), ("geo", 30.0, "any")])
def test_reference_is_stable_under_grid_doubling(name, duration, cls):
    # Brief: the grid posterior integrates to one and is stable to 1% under grid doubling.
    lik, truth, att4, region, box = problem(name, duration, cls=cls)
    coarse = build_reference(lik, region, att4, box, n0=32)
    fine = build_reference(lik, region, att4, box, n0=64)
    assert abs(fine.log_z - coarse.log_z) < 0.01
    m, sd = fine.mean(), np.sqrt(np.diag(fine.cov()))
    for axis in (0, 1):
        edges = np.linspace(m[axis] - 6 * sd[axis], m[axis] + 6 * sd[axis], 41)
        assert _tv(coarse.marginal(axis, edges), fine.marginal(axis, edges)) < 0.01
    _check_against_importance_sampling(fine, lik, region, att4, n=20_000)
