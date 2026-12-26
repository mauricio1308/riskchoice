"""Probability distributions for uncertain inputs.

Each one turns standard normal draws into its own values, which is what lets
:func:`riskchoice.simulation.simulate` correlate inputs of different kinds.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import erfc, lgamma, log, sqrt

import numpy as np

_phi = np.vectorize(lambda z: 0.5 * erfc(-z / sqrt(2)), otypes=[float])


def _need(ok: bool, message: str) -> None:
    if not ok:  # also catches nan, for which every comparison is false
        raise ValueError(message)


class Distribution:
    """Base class. Subclasses define ``quantile`` and ``mean``."""

    def quantile(self, u):
        """Value below which a proportion ``u`` of the outcomes fall."""
        raise NotImplementedError

    def log_mgf(self, t: float) -> float | None:
        """Logarithm of the mean of ``exp(t * x)``, or ``None`` without a formula for it."""
        return None

    def from_normal(self, z):
        return self.quantile(np.clip(_phi(z), 1e-16, 1 - 1e-16))


@dataclass(frozen=True)
class Normal(Distribution):
    """Normal with a mean and a standard deviation (not a variance)."""

    mean: float
    sd: float

    def __post_init__(self):
        _need(self.sd > 0 and np.isfinite(self.mean), "Normal needs sd > 0")

    def quantile(self, u):
        from statistics import NormalDist

        return self.mean + self.sd * np.vectorize(NormalDist().inv_cdf, otypes=[float])(u)

    def from_normal(self, z):
        return self.mean + self.sd * z

    def log_mgf(self, t):
        return self.mean * t + (self.sd * t) ** 2 / 2


@dataclass(frozen=True)
class Lognormal(Distribution):
    """Lognormal with the mean and standard deviation of the values themselves, not of their logarithm."""

    mean: float
    sd: float

    def __post_init__(self):
        _need(self.mean > 0 and self.sd > 0, "Lognormal needs mean > 0 and sd > 0")

    def _log(self) -> Normal:
        var = log(1 + (self.sd / self.mean) ** 2)
        return Normal(log(self.mean) - var / 2, sqrt(var))

    def quantile(self, u):
        return np.exp(self._log().quantile(u))

    def from_normal(self, z):
        return np.exp(self._log().from_normal(z))


@dataclass(frozen=True)
class Uniform(Distribution):
    low: float
    high: float

    def __post_init__(self):
        _need(self.low < self.high, "Uniform needs low < high")

    @property
    def mean(self):
        return (self.low + self.high) / 2

    def quantile(self, u):
        return self.low + (self.high - self.low) * np.asarray(u)

    def log_mgf(self, t):
        a = abs(t) * (self.high - self.low)  # measured from the end that weighs most, to avoid overflow
        return t * (self.high if t > 0 else self.low) + (log(-np.expm1(-a) / a) if a > 0 else 0.0)


@dataclass(frozen=True)
class Triangular(Distribution):
    """Triangular with the lowest, most likely and highest value."""

    low: float
    mode: float
    high: float

    def __post_init__(self):
        _need(self.low <= self.mode <= self.high and self.low < self.high, "Triangular needs low <= mode <= high")

    @property
    def mean(self):
        return (self.low + self.mode + self.high) / 3

    def quantile(self, u):
        u = np.asarray(u, dtype=float)
        a, c, b = self.low, self.mode, self.high
        return np.where(u < (c - a) / (b - a), a + np.sqrt(u * (b - a) * (c - a)),
                        b - np.sqrt((1 - u) * (b - a) * (b - c)))


def _from_density(x: np.ndarray, density: np.ndarray, u):
    """Quantiles from a density evaluated on a fine grid."""
    area = np.concatenate([[0], np.cumsum((density[1:] + density[:-1]) / 2 * np.diff(x))])
    return np.interp(u, area / area[-1], x)


@dataclass(frozen=True)
class PERT(Distribution):
    """BetaPERT: like a triangular, but smooth and with thinner tails."""

    low: float
    mode: float
    high: float

    def __post_init__(self):
        _need(self.low <= self.mode <= self.high and self.low < self.high, "PERT needs low <= mode <= high")

    @property
    def mean(self):
        return (self.low + 4 * self.mode + self.high) / 6

    def quantile(self, u):
        t = np.linspace(0, 1, 20001)
        k = 4 * (self.mode - self.low) / (self.high - self.low)
        return self.low + (self.high - self.low) * _from_density(t, t**k * (1 - t) ** (4 - k), u)


@dataclass(frozen=True)
class Exponential(Distribution):
    """Exponential with its mean (1 / rate)."""

    mean: float

    def __post_init__(self):
        _need(self.mean > 0, "Exponential needs mean > 0")

    def quantile(self, u):
        return -self.mean * np.log1p(-np.asarray(u))

    def log_mgf(self, t):
        return -np.log1p(-self.mean * t) if self.mean * t < 1 else np.inf


@dataclass(frozen=True)
class Gamma(Distribution):
    """Gamma with a shape and a scale (1 / rate); its mean is ``shape * scale``."""

    shape: float
    scale: float

    def __post_init__(self):
        _need(self.shape > 0 and self.scale > 0, "Gamma needs shape > 0 and scale > 0")

    @property
    def mean(self):
        return self.shape * self.scale

    def quantile(self, u):
        k = self.shape
        if k < 1:  # the density is infinite at 0, but not in terms of y = x ** k
            y = np.linspace(0, 40.0**k, 40001)
            return self.scale * _from_density(y, np.exp(-(y ** (1 / k))), u) ** (1 / k)
        x = np.linspace(max(0.0, k - 12 * sqrt(k)), k + 12 * sqrt(k) + 40, 40001)
        logx = np.log(np.maximum(x, 1e-300))
        return self.scale * _from_density(x, np.exp((k - 1) * (logx - log(k)) - (x - k)), u)

    def log_mgf(self, t):
        return -self.shape * np.log1p(-self.scale * t) if self.scale * t < 1 else np.inf


def _from_table(values: np.ndarray, p: np.ndarray, u):
    return values[np.minimum(np.searchsorted(np.cumsum(p) / p.sum(), u), len(values) - 1)]


class Discrete(Distribution):
    """A finite set of values: ``Discrete({100: 0.3, 250: 0.7})``."""

    def __init__(self, outcomes: dict[float, float]):
        self.values = np.array(sorted(outcomes), dtype=float)
        self.probabilities = np.array([outcomes[v] for v in sorted(outcomes)], dtype=float)
        _need(len(self.values) > 0 and (self.probabilities >= 0).all() and abs(self.probabilities.sum() - 1) < 1e-6,
              "Discrete needs non-negative probabilities that add up to 1")

    def __repr__(self):
        return f"Discrete({dict(zip(self.values.tolist(), self.probabilities.tolist()))})"

    @property
    def mean(self):
        return float(self.values @ self.probabilities)

    def quantile(self, u):
        return _from_table(self.values, self.probabilities, u)


@dataclass(frozen=True)
class Binomial(Distribution):
    """Successes in ``n`` independent tries, each with probability ``p``."""

    n: int
    p: float

    def __post_init__(self):
        _need(self.n >= 1 and int(self.n) == self.n and 0 < self.p < 1, "Binomial needs a whole n >= 1 and 0 < p < 1")

    @property
    def mean(self):
        return self.n * self.p

    def quantile(self, u):
        k = np.arange(self.n + 1)
        logp = [lgamma(self.n + 1) - lgamma(i + 1) - lgamma(self.n - i + 1) + i * log(self.p)
                + (self.n - i) * log(1 - self.p) for i in k]
        return _from_table(k.astype(float), np.exp(logp), u)

    def log_mgf(self, t):
        return self.n * np.logaddexp(log(1 - self.p), log(self.p) + t)


@dataclass(frozen=True)
class Poisson(Distribution):
    """Number of events when ``mean`` are expected."""

    mean: float

    def __post_init__(self):
        _need(self.mean > 0, "Poisson needs mean > 0")

    def quantile(self, u):
        k = np.arange(int(self.mean + 12 * sqrt(self.mean) + 40))
        return _from_table(k.astype(float), np.exp([i * log(self.mean) - self.mean - lgamma(i + 1) for i in k]), u)

    def log_mgf(self, t):
        return self.mean * np.expm1(t)


@dataclass(frozen=True)
class Geometric(Distribution):
    """Tries up to and including the first success, each with probability ``p``."""

    p: float

    def __post_init__(self):
        _need(0 < self.p < 1, "Geometric needs 0 < p < 1")

    @property
    def mean(self):
        return 1 / self.p

    def quantile(self, u):
        return np.maximum(1.0, np.ceil(np.log1p(-np.asarray(u)) / log(1 - self.p)))

    def log_mgf(self, t):
        rest = log(1 - self.p) + t
        return log(self.p) + t - np.log(-np.expm1(rest)) if rest < 0 else np.inf
