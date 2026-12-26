"""Multi-attribute utility theory with an additive function."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

import numpy as np

from .._winners import winners


class Maut:
    """Compare alternatives on several attributes measured in their own units.

    ``alternatives`` maps each name to its attributes, and ``criteria`` is a list of
    attributes or a tree of nested dictionaries that ends in them::

        m = Maut("Flat", {"Centre": {"Rent": 900, "Light": 3}, "Suburb": {"Rent": 600, "Light": 5}},
                 ["Rent", "Light"])
        m.scale("Rent", worst=1000, best=500)
        m.scale("Light", worst=1, best=5)
        m.swing("Flat", {"Rent": 100, "Light": 60})
        m.utilities()

    The utility of an alternative is the sum of weight times utility over the
    attributes. That needs preferences for one attribute not to depend on the others.
    """

    def __init__(self, goal: str, alternatives: dict[str, dict], criteria):
        self.goal = goal
        self.children: dict[str, list[str]] = {}
        self.parent: dict[str, str] = {}
        tree = criteria if isinstance(criteria, Mapping) else {c: {} for c in criteria}
        if not isinstance(criteria, Mapping) and len(tree) != len(list(criteria)):
            raise ValueError("criteria has repeated names")
        self._grow(goal, tree)
        self.attributes = tuple(n for n in self._walk(goal) if not self.children[n])
        if len(alternatives) < 2:
            raise ValueError("there must be at least two alternatives")
        for a, row in alternatives.items():
            if set(row) != set(self.attributes):
                raise ValueError(f"{a!r} must have a value for {list(self.attributes)}, and nothing else")
        self.alternatives = tuple(alternatives)
        self.values = np.array([[float(alternatives[a][c]) for c in self.attributes] for a in self.alternatives])
        if not np.isfinite(self.values).all():
            raise ValueError("every value must be a finite number")
        self.curves: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        # A criterion with a single child passes on its whole weight.
        self.local: dict[str, float] = {c[0]: 1.0 for c in self.children.values() if len(c) == 1}

    def _grow(self, node, tree):
        if node in self.children:
            raise ValueError(f"the name {node!r} is repeated")
        self.children[node] = list(tree)
        for name, below in tree.items():
            self._grow(name, below or {})
            self.parent[name] = node

    def _walk(self, node):
        yield node
        for c in self.children[node]:
            yield from self._walk(c)

    def scale(self, attribute: str, worst: float | None = None, best: float | None = None,
              curve: dict[float, float] | None = None) -> None:
        """Turn an attribute into a utility from 0 to 1.

        ``worst`` and ``best`` give a straight line, so ``worst`` is the larger number
        when less is better. ``curve`` gives utilities at chosen values, joined by
        straight lines: ``{0: 0, 10: 0.7, 50: 1}`` for something that matters less and less.
        """
        if attribute not in self.attributes:
            raise KeyError(f"{attribute!r} is not an attribute; choose from {list(self.attributes)}")
        if curve is None:
            if worst is None or best is None or worst == best:
                raise ValueError("give two different values, worst and best, or a curve")
            curve = {worst: 0.0, best: 1.0}
        elif worst is not None or best is not None:
            raise ValueError("give either worst and best, or a curve")
        x = np.array(sorted(curve), dtype=float)
        u = np.array([curve[k] for k in sorted(curve)], dtype=float)
        if len(x) < 2 or not ((u >= 0) & (u <= 1)).all():
            raise ValueError("a curve needs at least two points with utilities between 0 and 1")
        column = self.values[:, self.attributes.index(attribute)]
        if column.min() < x[0] or column.max() > x[-1]:
            raise ValueError(f"{attribute!r} goes from {column.min():g} to {column.max():g}, "
                             f"outside the scale from {x[0]:g} to {x[-1]:g}")
        self.curves[attribute] = (x, u)

    def swing(self, node: str, points: dict[str, float]) -> None:
        """Weights of the criteria under ``node``, from swing weighting.

        Imagine every criterion at its worst. Give 100 points to the one you would first
        move to its best, and to the others in proportion. Any non-negative points work,
        because only their proportions count.
        """
        kids = self.children.get(node)
        if not kids:
            raise KeyError(f"{node!r} has no criteria under it")
        if set(points) != set(kids):
            raise ValueError(f"points must cover {kids}, and nothing else")
        p = np.array([float(points[k]) for k in kids])
        if not (np.isfinite(p).all() and (p >= 0).all() and p.sum() > 0):
            raise ValueError("points must be non-negative, with at least one above zero")
        self.local.update(zip(kids, (p / p.sum()).tolist()))

    # ---- results -------------------------------------------------------

    def _ready(self):
        no_scale = [a for a in self.attributes if a not in self.curves]
        no_weight = [n for n, kids in self.children.items() if kids and kids[0] not in self.local]
        if no_scale or no_weight:
            raise ValueError("; ".join(filter(None, [
                f"missing scale for {no_scale}" if no_scale else "",
                f"missing swing weights under {no_weight}" if no_weight else ""])))

    def _global(self, local: dict[str, float]) -> np.ndarray:
        out = []
        for a in self.attributes:
            w = 1.0
            while a != self.goal:
                w *= local[a]
                a = self.parent[a]
            out.append(w)
        return np.array(out)

    @property
    def weights(self) -> dict[str, float]:
        """Final weight of every attribute. They add up to 1."""
        self._ready()
        return dict(zip(self.attributes, self._global(self.local).tolist()))

    def _single(self) -> np.ndarray:
        self._ready()
        return np.column_stack([np.interp(self.values[:, i], *self.curves[a]) for i, a in enumerate(self.attributes)])

    def single_utilities(self) -> dict[str, dict[str, float]]:
        """Utility of each alternative on each attribute, before weighting."""
        return {a: dict(zip(self.attributes, r.tolist())) for a, r in zip(self.alternatives, self._single())}

    def utilities(self) -> dict[str, float]:
        """Overall utility of each alternative, best first."""
        u = self._single() @ self._global(self.local)
        return {self.alternatives[i]: float(u[i]) for i in np.argsort(-u, kind="stable")}

    def winners(self, criterion: str) -> list[dict]:
        """Which alternative is best as the weight of ``criterion`` within its group goes from 0 to 1.

        The other criteria of the group keep their proportions.
        """
        self._ready()
        if criterion not in self.parent:
            raise KeyError(f"{criterion!r} is not a criterion")
        group = [c for c in self.children[self.parent[criterion]] if c != criterion]
        if not group:
            raise ValueError(f"{criterion!r} is alone in its group, so its weight is always 1")
        rest = sum(self.local[c] for c in group)
        ends = []
        for w in (0.0, 1.0):
            share = {c: (1 - w) * (self.local[c] / rest if rest > 0 else 1 / len(group)) for c in group}
            ends.append(self._single() @ self._global({**self.local, **share, criterion: w}))
        return winners(self.alternatives, *ends)

    def report(self, path, title: str | None = None, lang: str = "en") -> Path:
        """Write a self-contained interactive HTML report."""
        from .._report import write_page

        self._ready()
        return write_page(path, "maut", {
            "title": title or self.goal, "goal": self.goal, "alternatives": self.alternatives,
            "attributes": self.attributes, "values": self.values.tolist(), "utilities": self._single().tolist(),
            "curves": [[v.tolist() for v in self.curves[a]] for a in self.attributes],
            "groups": [{"node": n, "children": k, "weights": [self.local[c] for c in k]}
                       for n, k in self.children.items() if k]}, lang)
