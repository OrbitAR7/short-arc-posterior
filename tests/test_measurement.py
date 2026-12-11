import numpy as np

from short_arc_posterior.measurement import angle_residuals, radec, radec_partials, wrap_pi

from conftest import central_difference


def test_known_directions():
    ra, dec = radec(np.array([[1.0, 0.0, 0.0], [0.0, 2.0, 2.0], [0.0, -1.0, 0.0]]))
    assert np.allclose(ra, [0.0, np.pi / 2, 3 * np.pi / 2])
    assert np.allclose(dec, [0.0, np.pi / 4, 0.0])


def test_partials_match_finite_differences(rng):
    # Tolerance 1e-7 relative, the same as for the other analytic partials.
    for _ in range(50):
        rho = rng.normal(size=3) * rng.uniform(500.0, 40_000.0)
        analytic = radec_partials(rho)
        steps = np.full(3, 1e-5 * np.linalg.norm(rho))

        def f(x):
            ra, dec = radec(x)
            return np.array([np.unwrap([radec(rho)[0], ra])[1], dec])

        numeric = central_difference(f, rho, steps)
        assert np.max(np.abs(analytic - numeric)) <= 1e-7 * np.max(np.abs(analytic))


def test_wrap_and_residuals():
    assert np.allclose(wrap_pi([0.0, np.pi, -np.pi, 3 * np.pi / 2, 2 * np.pi + 0.1]),
                       [0.0, np.pi, np.pi, -np.pi / 2, 0.1])
    dra, ddec = angle_residuals(0.001, 0.5, 2 * np.pi - 0.001, 0.4)
    assert np.isclose(dra, 0.002 * np.cos(0.5)) and np.isclose(ddec, 0.1)
