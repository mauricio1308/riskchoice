"""Weigh benefits against risks or costs."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .model import Model


class BenefitRisk:
    """Combine a benefits hierarchy with a risks (or costs) hierarchy.

    Each side is divided by its largest score, so the best and the riskiest
    alternatives get 1, and the index is::

        index = w * benefits - (1 - w) * risks

    ``benefits`` and ``risks`` are each a :class:`Model` or a mapping from
    alternative to a positive score, such as a cost in money. In a risks model, a
    higher priority must mean more risk.
    """

    def __init__(self, benefits, risks, benefit_weight: float = 0.5):
        self._check(benefit_weight)
        self.benefit_weight = float(benefit_weight)
        b, r = self._scores(benefits), self._scores(risks)
        if b.keys() != r.keys():
            raise ValueError("benefits and risks must have the same alternatives")
        self.alternatives = tuple(b)
        self.benefits = np.array([b[a] for a in self.alternatives])
        self.risks = np.array([r[a] for a in self.alternatives])
        for side in (self.benefits, self.risks):
            if not (np.isfinite(side).all() and (side >= 0).all() and side.max() > 0):
                raise ValueError("scores must be non-negative, with at least one above zero")

    @staticmethod
    def _check(w):
        if not 0 <= w <= 1:
            raise ValueError("the weight of benefits must be between 0 and 1")

    @staticmethod
    def _scores(side) -> dict[str, float]:
        if isinstance(side, Model):
            ev = side.evaluate()
            return dict(zip(ev.alternatives, ev.scores.tolist()))
        return {a: float(v) for a, v in side.items()}

    def index(self, benefit_weight: float | None = None) -> np.ndarray:
        w = self.benefit_weight if benefit_weight is None else benefit_weight
        self._check(w)
        return w * self.benefits / self.benefits.max() - (1 - w) * self.risks / self.risks.max()

    @property
    def ranking(self) -> list[tuple[str, float]]:
        s = self.index()
        return [(self.alternatives[i], float(s[i])) for i in np.argsort(-s, kind="stable")]

    def winners(self) -> list[dict]:
        """Which alternative is best over each range of the benefits weight, from 0 to 1."""
        at0, at1 = self.index(0), self.index(1)
        cuts = {0.0, 1.0}
        n = len(self.alternatives)
        for i in range(n):
            for j in range(i + 1, n):
                d0, d1 = at0[i] - at0[j], at1[i] - at1[j]
                if d0 * d1 < 0:
                    cuts.add(float(d0 / (d0 - d1)))
        cuts = sorted(cuts)
        out: list[dict] = []
        for a, b in zip(cuts, cuts[1:]):
            best = self.alternatives[int(np.argmax(self.index((a + b) / 2)))]
            if out and out[-1]["best"] == best:
                out[-1]["to"] = b
            else:
                out.append({"best": best, "from": a, "to": b})
        return out

    def report(self, path, title: str = "Benefits and risks", lang: str = "en",
               labels: tuple[str, str] | None = None) -> Path:
        """Write a self-contained interactive HTML report.

        ``labels`` renames the two sides, for example ``("Benefits", "Costs")``.
        """
        from .._report import write_page

        labels = labels or {"es": ("Beneficios", "Riesgos")}.get(lang, ("Benefits", "Risks"))
        return write_page(path, "merit", {
            "title": title, "labels": list(labels), "alternatives": list(self.alternatives),
            "benefits": self.benefits.tolist(), "risks": self.risks.tolist(),
            "weight": self.benefit_weight, "winners": self.winners(),
        }, lang)
