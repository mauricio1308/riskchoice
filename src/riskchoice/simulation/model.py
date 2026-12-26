"""Run a model many times with uncertain inputs and read the results."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from statistics import NormalDist

import numpy as np

from .distributions import Distribution


def _ranks(x: np.ndarray) -> np.ndarray:
    """Ranks from 0, with ties sharing their average."""
    _, where, count = np.unique(x, return_inverse=True, return_counts=True)
    end = np.cumsum(count)
    return (end - (count + 1) / 2)[where.reshape(-1)]


def serial(names, correlation: float) -> dict[tuple[str, str], float]:
    """Correlations of a series in which each value depends on the one before.

    Neighbours get ``correlation``, values two steps apart its square, and so on.
    Listing only the neighbours in ``simulate`` would mean that values further
    apart are unrelated, which understates the risk of a total.
    """
    names = list(names)
    return {(names[i], names[j]): correlation ** (j - i) for i in range(len(names)) for j in range(i + 1, len(names))}


def simulate(model: Callable, inputs: dict[str, Distribution], trials: int = 10_000, seed: int | None = 1,
             correlations: dict[tuple[str, str], float] | None = None, vectorized: bool = True) -> Simulation:
    """Evaluate ``model`` with ``trials`` random draws of its inputs.

    ``model`` receives every input by name, as an array with one value per trial,
    and returns an array, or a dictionary of arrays with one entry per alternative.
    Every alternative sees the same draws, so they can be compared trial by trial.
    Use ``vectorized=False`` if it only works with one trial at a time.

    ``correlations`` gives the rank (Spearman) correlation of pairs of inputs; the
    pairs left out are taken as uncorrelated. The same ``seed`` repeats the same draws.
    """
    if not inputs:
        raise ValueError("there are no uncertain inputs")
    if trials < 2:
        raise ValueError("trials must be at least 2")
    names = list(inputs)
    for name, d in inputs.items():
        if not isinstance(d, Distribution):
            raise TypeError(f"{name!r} must be a distribution, such as Normal(10, 2)")
    z = np.random.default_rng(seed).standard_normal((trials, len(names)))
    if correlations:
        c = np.eye(len(names))
        for pair, r in correlations.items():
            a, b = pair
            for name in pair:
                if name not in inputs:
                    raise KeyError(f"{name!r} is not an input")
            if a == b or not -1 < r < 1:
                raise ValueError(f"{pair}: a correlation joins two different inputs and lies between -1 and 1")
            i, j = names.index(a), names.index(b)
            if c[i, j] not in (0, 2 * np.sin(np.pi * r / 6)):
                raise ValueError(f"{pair} has two different correlations")
            c[i, j] = c[j, i] = 2 * np.sin(np.pi * r / 6)  # rank correlation -> correlation of the normals
        try:
            z = z @ np.linalg.cholesky(c).T
        except np.linalg.LinAlgError:
            raise ValueError("these correlations contradict each other: no set of inputs can have all of them") from None
    x = {name: np.asarray(d.from_normal(z[:, k]), dtype=float) for k, (name, d) in enumerate(inputs.items())}

    if vectorized:
        y = model(**x)
    else:
        rows = [model(**{n: float(v[t]) for n, v in x.items()}) for t in range(trials)]
        y = {k: np.array([r[k] for r in rows]) for k in rows[0]} if isinstance(rows[0], dict) else np.array(rows)
    if not isinstance(y, dict):
        y = {"Result": y}
    out = {}
    for name, v in y.items():
        v = np.asarray(v, dtype=float)
        if v.shape not in ((), (trials,)):
            raise ValueError(f"{name!r} has shape {v.shape}; expected one value per trial ({trials})")
        if not np.isfinite(v).all():
            raise ValueError(f"{name!r} is not a finite number in some trials")
        out[name] = np.broadcast_to(v, (trials,)).copy()
    if not out:
        raise ValueError("the model returned nothing")
    return Simulation(x, out)


@dataclass(frozen=True)
class Simulation:
    """Results of :func:`simulate`: ``inputs`` and ``outputs`` hold one array per name.

    Methods take the name of an output; it can be left out when there is only one.
    """

    inputs: dict[str, np.ndarray]
    outputs: dict[str, np.ndarray]

    @property
    def trials(self) -> int:
        return len(next(iter(self.outputs.values())))

    def _get(self, output: str | None) -> np.ndarray:
        if output is None:
            if len(self.outputs) > 1:
                raise ValueError(f"choose an output: {list(self.outputs)}")
            return next(iter(self.outputs.values()))
        if output not in self.outputs:
            raise KeyError(f"{output!r} is not an output; choose from {list(self.outputs)}")
        return self.outputs[output]

    def summary(self, output: str | None = None) -> dict[str, float]:
        """Mean, median, sd, cv, skewness, kurtosis (3 for a normal), min, max and standard error of the mean."""
        x = self._get(output)
        mean, sd = x.mean(), x.std(ddof=1)
        d, s = x - mean, x.std()
        flat = s <= 1e-12 * max(1.0, abs(mean))
        return {k: float(v) for k, v in {
            "mean": mean, "median": np.median(x), "sd": sd, "cv": sd / abs(mean) if mean else np.nan,
            "skewness": np.nan if flat else (d**3).mean() / s**3, "kurtosis": np.nan if flat else (d**4).mean() / s**4,
            "min": x.min(), "max": x.max(), "standard_error": sd / np.sqrt(len(x))}.items()}

    def percentile(self, q, output: str | None = None):
        """Value below which ``q`` percent of the trials fall."""
        return np.percentile(self._get(output), q)

    def probability_above(self, x: float, output: str | None = None) -> float:
        return float((self._get(output) > x).mean())

    def probability_below(self, x: float, output: str | None = None) -> float:
        return float((self._get(output) < x).mean())

    @staticmethod
    def _check_level(level):
        if not 0 < level < 1:
            raise ValueError("level must be between 0 and 1, for example 0.95")

    def outcome_interval(self, level: float = 0.95, output: str | None = None) -> tuple[float, float]:
        """Range that holds the central ``level`` of the outcomes: where one result will probably fall."""
        self._check_level(level)
        lo, hi = np.percentile(self._get(output), [50 * (1 - level), 50 * (1 + level)])
        return float(lo), float(hi)

    def mean_interval(self, level: float = 0.95, output: str | None = None) -> tuple[float, float]:
        """Confidence interval for the mean: how precise the simulation is. More trials make it narrower."""
        self._check_level(level)
        s = self.summary(output)
        half = NormalDist().inv_cdf((1 + level) / 2) * s["standard_error"]
        return s["mean"] - half, s["mean"] + half

    def contribution(self, output: str | None = None) -> dict[str, float]:
        """Share of the variation of an output due to each input, largest first.

        Squared rank correlations scaled to add up to 1, with the sign of the
        correlation. It is an approximation: it assumes the output moves in one
        direction with each input, and correlated inputs share their effect.
        """
        y = _ranks(self._get(output))
        rho = {}
        for name, x in self.inputs.items():
            r = _ranks(x)
            sd = r.std() * y.std()
            rho[name] = float(((r - r.mean()) * (y - y.mean())).mean() / sd) if sd > 0 else 0.0
        total = sum(r * r for r in rho.values()) or 1.0
        return dict(sorted(((n, r * abs(r) / total) for n, r in rho.items()), key=lambda t: -abs(t[1])))

    def probability_best(self, maximize: bool = True) -> dict[str, float]:
        """Share of the trials in which each output is the best. Ties are split."""
        y = np.array(list(self.outputs.values()))
        best = y == (y.max(axis=0) if maximize else y.min(axis=0))
        return dict(zip(self.outputs, (best / best.sum(axis=0)).mean(axis=1).tolist()))

    def fit(self, output: str | None = None, bins: int | None = None) -> list[dict]:
        """Chi-square goodness of fit of common distributions, best first. Needs SciPy.

        Each distribution is fitted by maximum likelihood and tested over ``bins``
        ranges of equal probability (``2 * trials ** 0.4`` by default). A p-value under
        0.05 rejects the distribution. With many trials almost any small difference
        is rejected, so compare the statistics as well.
        """
        try:
            from scipy import stats
        except ImportError:
            raise ImportError('fitting distributions needs SciPy: pip install "riskchoice[fit]"') from None
        x = self._get(output)
        n = len(x)
        k = bins or max(8, int(np.ceil(2 * n**0.4)))
        if len(np.unique(x)) < k:
            raise ValueError("the output takes too few different values to fit a continuous distribution")
        lo, hi = x.min(), x.max()
        pad = (hi - lo) / n
        options = {"Normal": (stats.norm, {}), "Uniform": (stats.uniform, {}), "Logistic": (stats.logistic, {}),
                   "Triangular": (stats.triang, {}), "Weibull": (stats.weibull_min, {}),
                   "Beta": (stats.beta, {"floc": lo - pad, "fscale": hi - lo + 2 * pad})}
        if lo > 0:
            options |= {"Lognormal": (stats.lognorm, {"floc": 0}), "Gamma": (stats.gamma, {"floc": 0}),
                        "Exponential": (stats.expon, {"floc": 0})}
        out = []
        for name, (family, fixed) in options.items():
            start = ()
            if name == "Triangular":  # start from the histogram's peak; the default start is often stuck
                h, e = np.histogram(x, 30)
                start = (float(np.clip((e[h.argmax()] + e[h.argmax() + 1]) / 2 - lo, 0, hi - lo) / (hi - lo)),)
                fixed = {"loc": lo - pad, "scale": hi - lo + 2 * pad}
            try:
                with np.errstate(all="ignore"):
                    params = family.fit(x, *start, **fixed)
                    u = family.cdf(x, *params)
            except (ValueError, RuntimeError):  # SciPy could not fit this family
                continue
            if not np.isfinite(u).all():
                continue
            seen = np.histogram(u, np.linspace(0, 1, k + 1))[0]
            chi2 = float(((seen - n / k) ** 2 / (n / k)).sum())
            dof = k - 1 - (len(params) - (1 if name in ("Lognormal", "Gamma", "Exponential") else 0))
            out.append({"distribution": name, "chi2": chi2, "dof": dof,
                        "p_value": float(stats.chi2.sf(chi2, dof)), "parameters": [float(p) for p in params]})
        return sorted(out, key=lambda r: r["chi2"])

    def report(self, path, title: str = "Simulation", maximize: bool = True, threshold: float | None = None,
               fit: bool = False, lang: str = "en") -> Path:
        """Write a self-contained interactive HTML report.

        ``maximize=False`` when the outputs are costs. ``threshold`` is a value to
        test at the start, such as a budget. ``fit=True`` adds the goodness of fit.
        """
        from .._report import write_page

        shown = {}
        for name, x in self.outputs.items():
            x = np.sort(x)
            if len(x) > 20_000:  # keep the page light: 20,000 evenly spaced trials
                x = x[np.linspace(0, len(x) - 1, 20_000).round().astype(int)]
            shown[name] = [float(f"{v:.7g}") for v in x]
        return write_page(path, "simulation", {
            "title": title, "trials": self.trials, "maximize": maximize, "threshold": threshold,
            "outputs": [{"name": n, "values": shown[n],
                         "summary": {k: v if np.isfinite(v) else None for k, v in self.summary(n).items()},
                         "mean_interval": self.mean_interval(0.95, n), "contribution": self.contribution(n),
                         "fit": self.fit(n) if fit else []} for n in self.outputs],
            "best": self.probability_best(maximize),
        }, lang)
