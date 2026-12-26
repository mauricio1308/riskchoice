"""Free cash flow of a project, built from its lines."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

import numpy as np

from . import indicators


class Project:
    """An investment project with yearly amounts.

    ``revenue`` and ``costs`` have one amount per year, from year 1. Each can also be
    a mapping of named lines. ``investment`` is what is paid in year 0, or a list from
    year 0. ``working_capital`` is the yearly *increase* in working capital, so a
    positive amount takes cash out, and ``salvage`` is what comes in, after tax, in the
    last year. All amounts are written as positive numbers.

    The free cash flow of each year is::

        EBITDA = revenue - costs
        EBIT = EBITDA - depreciation
        free cash flow = EBITDA - tax_rate * EBIT - working capital - investment

    A year with a loss pays no tax, and the loss is not carried to other years.

    Any amount can be an array with one value per trial, so a project can be built
    inside the model of :func:`riskchoice.simulation.simulate`.
    """

    def __init__(self, investment, revenue, costs=0.0, depreciation=0.0, tax_rate=0.0, working_capital=0.0,
                 salvage=0.0):
        self.revenue_lines = self._lines(revenue, "Revenue")
        n = max(len(v) for v in self.revenue_lines.values())
        self.years = n
        self.cost_lines = self._lines(costs, "Costs", n)
        first = investment if isinstance(investment, (list, tuple)) else [investment]
        if len(first) > n + 1:
            raise ValueError(f"investment has {len(first)} amounts for years 0 to {n}")
        self.investment = self._stack([*first, *[0.0] * (n + 1 - len(first))])
        self.depreciation = self._stack([0.0, *self._years(depreciation, "depreciation", n)])
        self.working_capital = self._stack([0.0, *self._years(working_capital, "working_capital", n)])
        self.salvage = self._stack([*[0.0] * n, salvage])
        self.tax_rate = np.asarray(tax_rate, dtype=float)
        if not ((self.tax_rate >= 0) & (self.tax_rate <= 1)).all():
            raise ValueError("tax_rate must be between 0 and 1; write 30% as 0.3")
        self.revenue = sum(self._stack([0.0, *v]) for v in self._same(self.revenue_lines, n).values())
        self.costs = sum(self._stack([0.0, *v]) for v in self.cost_lines.values())
        self.ebitda = self.revenue - self.costs
        self.ebit = self.ebitda - self.depreciation
        self.taxes = self.tax_rate[..., None] * np.maximum(self.ebit, 0)
        self.free_cash_flow = self.ebitda - self.taxes - self.working_capital - self.investment + self.salvage
        if not np.isfinite(self.free_cash_flow).all():
            raise ValueError("every amount must be a finite number")

    @staticmethod
    def _years(value, name, n=None) -> list:
        """One amount per year; a single amount repeats every year."""
        if isinstance(value, np.ndarray) and value.ndim == 1 and n is not None and len(value) != n:
            return [value] * n  # one value per trial, the same every year
        if np.ndim(value) == 0 and not isinstance(value, (list, tuple)):
            if n is None:
                raise ValueError(f"{name!r} needs one amount per year")
            return [value] * n
        value = list(value)
        if not value or (n is not None and len(value) != n):
            raise ValueError(f"{name!r} has {len(value)} amounts; expected {n or 'at least 1'}")
        return value

    def _lines(self, value, name, n=None) -> dict[str, list]:
        lines = dict(value) if isinstance(value, Mapping) else {name: value}
        if not lines:
            raise ValueError(f"{name} has no lines")
        return {k: self._years(v, k, n) for k, v in lines.items()}

    @staticmethod
    def _same(lines, n):
        for k, v in lines.items():
            if len(v) != n:
                raise ValueError(f"{k!r} has {len(v)} amounts; expected {n}")
        return lines

    @staticmethod
    def _stack(years) -> np.ndarray:
        return np.stack(np.broadcast_arrays(*[np.asarray(y, dtype=float) for y in years]), axis=-1)

    def table(self) -> dict[str, list[float]]:
        """Every line of the calculation from year 0, in order."""
        if self.free_cash_flow.ndim > 1:
            raise ValueError("this project holds many trials; build it with single amounts to see its table")
        rows = {"Revenue": self.revenue, "Costs": self.costs, "EBITDA": self.ebitda,
                "Depreciation": self.depreciation, "EBIT": self.ebit, "Taxes": self.taxes,
                "Working capital": self.working_capital, "Investment": self.investment, "Salvage": self.salvage,
                "Free cash flow": self.free_cash_flow}
        return {k: np.broadcast_to(v, self.free_cash_flow.shape).tolist() for k, v in rows.items()}

    def npv(self, rate):
        return indicators.npv(rate, self.free_cash_flow)

    def indicators(self, rate) -> dict:
        """NPV, IRR, MIRR, annual equivalent, benefit/cost ratio and payback at the cost of capital ``rate``."""
        f = self.free_cash_flow
        return {"npv": indicators.npv(rate, f), "irr": indicators.irr(f), "mirr": indicators.mirr(rate, f),
                "annual_equivalent": indicators.annual_equivalent(rate, f),
                "benefit_cost": indicators.benefit_cost(rate, f), "payback": indicators.payback(f),
                "discounted_payback": indicators.payback(f, rate)}

    def report(self, path, rate: float, title: str = "Investment project", lang: str = "en") -> Path:
        """Write a self-contained interactive HTML report at the cost of capital ``rate``."""
        from .._report import write_page

        self.table()  # rejects simulated projects
        ind = {k: v if np.isfinite(v) else None for k, v in self.indicators(rate).items()}

        def lines(group):
            return [{"name": k, "values": [0.0, *map(float, v)]} for k, v in group.items()]

        return write_page(path, "finance", {
            "title": title, "rate": float(rate), "tax": float(self.tax_rate), "revenue": lines(self.revenue_lines),
            "costs": lines(self.cost_lines), "depreciation": self.depreciation.tolist(),
            "working": self.working_capital.tolist(), "investment": self.investment.tolist(),
            "salvage": self.salvage.tolist(), "indicators": ind}, lang)
