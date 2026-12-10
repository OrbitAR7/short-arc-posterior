import numpy as np
import pytest

from short_arc_posterior.constants import ARCSEC
from short_arc_posterior.likelihood import Likelihood
from short_arc_posterior.observations import simulate, tracklet_times
from short_arc_posterior.scenarios import TRUTHS
from short_arc_posterior.site import GENERIC_SITE

from conftest import central_difference
from scenario_helpers import problem


@pytest.mark.parametrize("name,duration", [("leo", 20.0), ("gto", 120.0), ("geo", 120.0)])
def test_jacobian_matches_finite_differences(name, duration):
    # Finite differences of residuals that are themselves O(1) after whitening by 1 arcsec carry
    # rounding noise ~1e-16 / step; with these steps the comparison is good to ~1e-7, so the
    # tolerance is 1e-6 relative to the largest entry.
    lik, truth, *_ = problem(name, duration)
    _, jac = lik.residuals_and_jacobian(truth)
    steps = np.array([1e-7, 1e-7, 1e-10, 1e-10, 1e-4 * truth[4], 1e-6])
    num = central_difference(lambda x: lik.residuals(x)[0], truth, steps)
    assert np.max(np.abs(jac[0] - num)) <= 1e-6 * np.max(np.abs(jac[0]))


def test_chi_square_at_truth():
    # -2 (log L - log_norm) at the true state is chi-square with 2n degrees of freedom.
    r, v = TRUTHS["gto"].state()
    times = tracklet_times(0.0, 120.0, 10)
    rng = np.random.default_rng(5)
    from short_arc_posterior.coordinates import cartesian_to_attributable
    rs, vs = GENERIC_SITE.state(0.0)
    truth = cartesian_to_attributable(r, v, rs, vs)
    chi2 = []
    for _ in range(400):
        lik = Likelihood(simulate(r, v, 0.0, [times], GENERIC_SITE, ARCSEC, rng))
        chi2.append(-2.0 * (lik.log_likelihood(truth)[0] - lik.log_norm))
    chi2 = np.array(chi2)
    dof = 20
    assert abs(chi2.mean() - dof) < 4.0 * np.sqrt(2 * dof / chi2.size)


def test_batch_matches_single():
    lik, truth, *_ = problem("geo", 120.0)
    xs = truth + np.array([[0, 0, 0, 0, 0, 0], [1e-6, 0, 0, 0, 50.0, 0.01], [0, -1e-6, 1e-8, 0, -30.0, 0.0]])
    e, j = lik.residuals_and_jacobian(xs)
    for k in range(3):
        ek, jk = lik.residuals_and_jacobian(xs[k])
        assert np.allclose(e[k], ek[0], rtol=0, atol=1e-12) and np.allclose(j[k], jk[0], rtol=1e-12, atol=0)
