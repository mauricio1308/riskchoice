"""Expected utility, certainty equivalents and stochastic dominance.

Everywhere, ``outcomes`` can be a mapping ``{amount: probability}``, a list or array
of equally likely amounts (such as the trials of a simulation), or a distribution
from :mod:`riskchoice.simulation`.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..simulation import Distribution


def _lottery(outcomes, points: int = 100_000) -> tuple[np.ndarray, np.ndarray]:
    """Amounts and probabilities. A distribution becomes ``points`` equally likely quantiles."""
    if isinstance(outcomes, Distribution):
        x = np.asarray(outcomes.quantile((np.arange(points) + 0.5) / points), dtype=float)
        return x, np.full(points, 1 / points)
    if isinstance(outcomes, Mapping):
        x, p = np.array(list(outcomes), dtype=float), np.array(list(outcomes.values()), dtype=float)
        if not len(p) or not (p >= 0).all() or abs(p.sum() - 1) > 1e-6:
            raise ValueError("probabilities must be non-negative and add up to 1")
        x, p = x[p > 0], p[p > 0]
    else:
        x = np.asarray(outcomes, dtype=float).reshape(-1)
        p = np.full(len(x), 1 / max(len(x), 1))
    if not len(x) or not np.isfinite(x).all():
        raise ValueError("outcomes must be finite numbers")
    return x, p


@dataclass(frozen=True)
class ExponentialUtility:
    """Constant risk aversion: ``1 - exp(-x / risk_tolerance)``.

    The larger the risk tolerance, the closer to deciding by expected value.
    Adding a fixed amount to every outcome does not change the choice.
    """

    risk_tolerance: float

    def __post_init__(self):
        if not self.risk_tolerance > 0:
            raise ValueError("risk_tolerance must be positive")

    def utility(self, x):
        return -np.expm1(-np.asarray(x, dtype=float) / self.risk_tolerance)

    def _equivalent(self, x, p):
        v = -x / self.risk_tolerance
        top = v.max()
        return float(-self.risk_tolerance * (top + np.log(p @ np.exp(v - top))))


@dataclass(frozen=True)
class PowerUtility:
    """Constant relative risk aversion, for positive amounts such as total wealth.

    ``x ** (1 - aversion) / (1 - aversion)``, or the logarithm when ``aversion`` is 1.
    Multiplying every outcome by the same number does not change the choice.
    """

    aversion: float

    def __post_init__(self):
        if not self.aversion >= 0:
            raise ValueError("aversion must be zero or more")

    def utility(self, x):
        x = np.asarray(x, dtype=float)
        if not (x > 0).all():
            raise ValueError("this utility needs positive amounts; add the initial wealth to the outcomes")
        g = 1 - self.aversion
        return np.log(x) if g == 0 else x**g / g

    def _equivalent(self, x, p):
        self.utility(x)  # checks the amounts
        g = 1 - self.aversion
        v = np.log(x)
        if g == 0:
            return float(np.exp(p @ v))
        top = (g * v).max()
        return float(np.exp((top + np.log(p @ np.exp(g * v - top))) / g))


def expected_value(outcomes) -> float:
    if isinstance(outcomes, Distribution):
        return float(outcomes.mean)
    x, p = _lottery(outcomes)
    return float(x @ p)


def certainty_equivalent(outcomes, utility) -> float:
    """The sure amount worth as much as the uncertain ``outcomes``.

    ``utility`` is an :class:`ExponentialUtility` or a :class:`PowerUtility`. With the
    exponential, the result for normal, uniform, exponential, gamma, binomial, Poisson
    and geometric distributions is exact; the rest use a fine grid of quantiles.
    """
    if isinstance(outcomes, Distribution) and isinstance(utility, ExponentialUtility):
        exact = outcomes.log_mgf(-1 / utility.risk_tolerance)
        if exact is not None:
            return float(-utility.risk_tolerance * exact)
    return utility._equivalent(*_lottery(outcomes))


def risk_premium(outcomes, utility) -> float:
    """What the decision maker would give up, on average, to avoid the risk."""
    return expected_value(outcomes) - certainty_equivalent(outcomes, utility)


def implied_risk_tolerance(outcomes, sure_amount: float) -> float:
    """Risk tolerance of someone who finds ``sure_amount`` as good as the uncertain ``outcomes``.

    ``implied_risk_tolerance({100: 0.5, 0: 0.5}, 40)`` turns the answer "I would take 40
    instead of the coin toss" into the parameter of :class:`ExponentialUtility`.
    """
    x, p = _lottery(outcomes)
    mean = float(x @ p)
    if not x.min() < sure_amount < mean:
        raise ValueError(f"a risk-averse answer lies between the worst outcome ({x.min():g}) and the mean ({mean:g})")
    lo, hi = np.log((x.max() - x.min()) * 1e-6), np.log((x.max() - x.min()) * 1e9)
    for _ in range(200):
        mid = (lo + hi) / 2
        if ExponentialUtility(float(np.exp(mid)))._equivalent(x, p) < sure_amount:
            lo = mid
        else:
            hi = mid
    return float(np.exp((lo + hi) / 2))


def dominance(a, b, maximize: bool = True) -> int | None:
    """Whether ``a`` is preferred to ``b`` without knowing the exact attitude to risk.

    1: first-order dominance, better for anyone who prefers more to less.
    2: second-order dominance, better for anyone who is also risk averse.
    ``None``: it depends on the person. Use ``maximize=False`` for costs.
    """
    (xa, pa), (xb, pb) = _lottery(a), _lottery(b)
    if not maximize:
        xa, xb = -xa, -xb
    grid = np.unique(np.concatenate([xa, xb]))

    def below(x, p):
        return np.bincount(np.searchsorted(grid, x), weights=p, minlength=len(grid)).cumsum()

    gap = below(xb, pb) - below(xa, pa)  # positive where b has more chance of a low amount
    eps = 1e-9
    if (np.abs(gap) <= eps).all():
        return None
    if (gap >= -eps).all():
        return 1
    area = np.cumsum(gap[:-1] * np.diff(grid))
    return 2 if (area >= -eps * (grid[-1] - grid[0])).all() else None


class Prospects:
    """Compare uncertain alternatives for different attitudes to risk.

    ``alternatives`` maps each name to its outcomes; ``Prospects(sim.outputs)`` takes
    the results of a simulation. Use ``maximize=False`` when they are costs.
    """

    def __init__(self, alternatives: dict, maximize: bool = True):
        if not alternatives:
            raise ValueError("there are no alternatives")
        self.alternatives = dict(alternatives)
        self.maximize = maximize
        for v in self.alternatives.values():
            _lottery(v, 10)  # checks the outcomes

    def expected_values(self) -> dict[str, float]:
        return self._sorted({n: expected_value(v) for n, v in self.alternatives.items()})

    def certainty_equivalents(self, risk_tolerance: float) -> dict[str, float]:
        """Certainty equivalent of each alternative with exponential utility, best first."""
        u = ExponentialUtility(risk_tolerance)
        if self.maximize:
            return self._sorted({n: certainty_equivalent(v, u) for n, v in self.alternatives.items()})
        out = {}
        for n, v in self.alternatives.items():  # a cost is a negative gain
            exact = v.log_mgf(1 / risk_tolerance) if isinstance(v, Distribution) else None
            if exact is None:
                x, p = _lottery(v)
                out[n] = -u._equivalent(-x, p)
            else:
                out[n] = float(risk_tolerance * exact)
        return self._sorted(out)

    def _sorted(self, d):
        return dict(sorted(d.items(), key=lambda t: -t[1] if self.maximize else t[1]))

    def dominated(self) -> list[dict]:
        """Every pair in which one alternative dominates another, with the order (1 or 2)."""
        out = []
        for a, x in self.alternatives.items():
            for b, y in self.alternatives.items():
                order = dominance(x, y, self.maximize) if a != b else None
                if order:
                    out.append({"better": a, "worse": b, "order": order})
        return out

    def report(self, path, risk_tolerance: float | None = None, title: str = "Attitude to risk",
               lang: str = "en") -> Path:
        """Write a self-contained interactive HTML report.

        ``risk_tolerance`` is the value shown first. In the page, a distribution or a
        long list of trials is represented by 5,000 of its quantiles.
        """
        from .._report import write_page

        shown = []
        for name, v in self.alternatives.items():
            x, p = _lottery(v, 5000)
            order = np.argsort(x)
            x, p = x[order], p[order]
            if len(x) > 5000:
                x = np.interp((np.arange(5000) + 0.5) / 5000, np.cumsum(p) - p / 2, x)
                p = np.full(5000, 1 / 5000)
            equal = bool(np.ptp(p) < 1e-15)
            shown.append({"name": name, "x": [float(f"{t:.8g}") for t in x], "p": None if equal else p.tolist(),
                          "mean": expected_value(v)})
        spread = max(max(s["x"]) for s in shown) - min(min(s["x"]) for s in shown) or 1.0
        if risk_tolerance is not None:
            ExponentialUtility(risk_tolerance)
        return write_page(path, "risk", {
            "title": title, "maximize": self.maximize, "alternatives": shown, "dominated": self.dominated(),
            "tolerance": float(risk_tolerance or spread), "spread": float(spread)}, lang)
