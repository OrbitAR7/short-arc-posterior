"""Test targets with known moments and exact samplers, for checking the MCMC code.

Each target has a vectorized `log_prob(x)` (unnormalized), the exact `mean`
and `cov`, and `sample(n, rng)` drawing exact independent draws.
"""

from __future__ import annotations

import numpy as np

__all__ = ["Gaussian", "Banana", "Mixture", "correlated_gaussian"]


class Gaussian:
    """Multivariate normal N(mean, cov)."""

    def __init__(self, mean, cov):
        self.mean = np.asarray(mean, dtype=float)
        self.cov = np.asarray(cov, dtype=float)
        self._chol = np.linalg.cholesky(self.cov)
        self._prec = np.linalg.inv(self.cov)
        self.dim = self.mean.size

    def log_prob(self, x):
        r = np.asarray(x, dtype=float) - self.mean
        return -0.5 * np.einsum("ni,ij,nj->n", r, self._prec, r)

    def sample(self, n, rng):
        return self.mean + rng.standard_normal((n, self.dim)) @ self._chol.T


def correlated_gaussian(dim=6):
    """A Gaussian with standard deviations from 0.01 to 100 and correlations up to 0.95.

    The scales span four decades so that a sampler started with a diagonal
    proposal must learn both the scales and the correlations.
    """
    if dim < 6:
        raise ValueError("dim must be at least 6")
    sd = np.ones(dim)
    sd[:6] = [1e-2, 0.1, 1.0, 10.0, 100.0, 3.0]
    corr = np.full((dim, dim), 0.3) + 0.7 * np.eye(dim)
    corr[0, 1] = corr[1, 0] = 0.95
    corr[2, 5] = corr[5, 2] = -0.5
    return Gaussian(np.arange(dim, dtype=float), corr * np.outer(sd, sd))


class Banana:
    """Twisted Gaussian in the form of Haario, Saksman and Tamminen (1999).

    x ~ N(0, diag(s1², 1, ..., 1)) mapped by y2 = x2 + b (x1² − s1²), other
    coordinates unchanged. The map has unit Jacobian, so
    log π(y) = −½ [y1²/s1² + (y2 − b(y1² − s1²))² + Σ_{k>2} y_k²].
    Mean zero; Var y1 = s1², Var y2 = 1 + 2 b² s1⁴, other variances one, all
    covariances zero (Cov(y1, y2) = b E[x1³] = 0).
    """

    def __init__(self, dim=6, b=0.03, s1=10.0):
        if dim < 2:
            raise ValueError("dim must be at least 2")
        self.dim, self.b, self.s1 = dim, float(b), float(s1)
        self.mean = np.zeros(dim)
        var = np.ones(dim)
        var[0] = s1 ** 2
        var[1] = 1.0 + 2.0 * b ** 2 * s1 ** 4
        self.cov = np.diag(var)

    def log_prob(self, y):
        y = np.asarray(y, dtype=float)
        x2 = y[:, 1] - self.b * (y[:, 0] ** 2 - self.s1 ** 2)
        return -0.5 * (y[:, 0] ** 2 / self.s1 ** 2 + x2 ** 2 + np.sum(y[:, 2:] ** 2, axis=1))

    def sample(self, n, rng):
        x = rng.standard_normal((n, self.dim))
        x[:, 0] *= self.s1
        x[:, 1] += self.b * (x[:, 0] ** 2 - self.s1 ** 2)
        return x


class Mixture:
    """Two unit-covariance Gaussians at ∓separation/2 along the first axis.

    Weight `w` on the component at −separation/2. `mode_of(x)` labels a point
    by the sign of its first coordinate.
    """

    def __init__(self, dim=6, separation=10.0, w=0.3):
        self.dim, self.sep, self.w = dim, float(separation), float(w)
        self.centers = np.zeros((2, dim))
        self.centers[0, 0], self.centers[1, 0] = -separation / 2.0, separation / 2.0
        self.mean = w * self.centers[0] + (1.0 - w) * self.centers[1]
        diff = self.centers[0] - self.centers[1]
        self.cov = np.eye(dim) + w * (1.0 - w) * np.outer(diff, diff)

    def log_prob(self, x):
        x = np.asarray(x, dtype=float)
        q = [-0.5 * np.sum((x - c) ** 2, axis=1) for c in self.centers]
        return np.logaddexp(np.log(self.w) + q[0], np.log1p(-self.w) + q[1])

    def sample(self, n, rng):
        lab = (rng.random(n) >= self.w).astype(int)
        return self.centers[lab] + rng.standard_normal((n, self.dim))

    @staticmethod
    def mode_of(x):
        return (np.asarray(x)[..., 0] > 0.0).astype(int)
