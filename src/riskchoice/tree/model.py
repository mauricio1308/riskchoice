"""Build and solve decision trees."""

from __future__ import annotations

from dataclasses import dataclass, field
from numbers import Real
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class Decision:
    """A choice. ``options`` maps each label to what follows it.

    What follows is a final amount, another node, or ``(amount, node)`` when
    taking that option costs or earns something on the way.
    """

    name: str
    options: dict


@dataclass(frozen=True)
class Chance:
    """An uncertain event. ``outcomes`` maps each label to ``(probability, what follows)``.

    ``(probability, amount, node)`` adds an amount on the way to ``node``.
    """

    name: str
    outcomes: dict


@dataclass
class Node:
    """One node of a flattened tree. ``total`` is the sum of amounts from the root."""

    kind: str  # "decision", "chance" or "end"
    name: str
    parent: int | None
    label: str
    probability: float | None
    amount: float
    total: float
    children: list[int] = field(default_factory=list)


@dataclass(frozen=True)
class RiskProfile:
    """Probability distribution of the final amount."""

    values: np.ndarray
    probabilities: np.ndarray

    @property
    def mean(self) -> float:
        return float(self.values @ self.probabilities)

    @property
    def std(self) -> float:
        return float(np.sqrt((self.values - self.mean) ** 2 @ self.probabilities))

    def probability_below(self, x: float) -> float:
        """Probability of ending strictly below ``x``; ``probability_below(0)`` is the chance of a loss."""
        return float(self.probabilities[self.values < x].sum())

    def probability_above(self, x: float) -> float:
        """Probability of ending strictly above ``x``."""
        return float(self.probabilities[self.values > x].sum())


@dataclass(frozen=True)
class Solution:
    """Per node: certainty equivalent, expected value and chosen child (-1 if not a decision)."""

    value: np.ndarray
    expected: np.ndarray
    choice: np.ndarray


class Tree:
    """A decision tree, solved by rolling back from the ends.

    ``maximize=False`` treats amounts as costs. With ``risk_tolerance`` R, options
    are compared by their certainty equivalent under exponential utility,
    ``u(x) = -exp(-x / R)``; without it, by expected value.
    """

    def __init__(self, root: Decision | Chance, maximize: bool = True, risk_tolerance: float | None = None):
        if not isinstance(root, (Decision, Chance)):
            raise TypeError("the root must be a Decision or a Chance")
        if risk_tolerance is not None and not (np.isfinite(risk_tolerance) and risk_tolerance > 0):
            raise ValueError("risk_tolerance must be positive; leave it out for expected value")
        self.maximize = maximize
        self.risk_tolerance = risk_tolerance
        self.nodes: list[Node] = []
        self._add(root, None, "", None, 0.0, 0.0)
        self.solution = self._solve()

    # ---- construction --------------------------------------------------

    def _add(self, item, parent, label, probability, amount, before) -> int:
        k = len(self.nodes)
        where = f" at {label!r}" if label else ""
        if isinstance(item, Real) and not isinstance(item, bool):
            amount, item = amount + float(item), None
        elif not isinstance(item, (Decision, Chance)):
            raise TypeError(f"expected a number, Decision or Chance{where}, got {item!r}")
        if not np.isfinite(amount):
            raise ValueError(f"amounts must be finite{where}")
        kind = "end" if item is None else "decision" if isinstance(item, Decision) else "chance"
        self.nodes.append(Node(kind, item.name if item else "", parent, str(label), probability,
                               amount, before + amount))
        if item is None:
            return k
        branches = item.options if kind == "decision" else item.outcomes
        if not branches:
            raise ValueError(f"{item.name!r} has no branches")
        for name, spec in branches.items():
            p = None
            if kind == "chance":
                if not isinstance(spec, tuple) or len(spec) not in (2, 3):
                    raise ValueError(f"{item.name!r}, {name!r}: expected (probability, what follows)")
                p, *rest = spec
                if not 0 <= p <= 1:
                    raise ValueError(f"{item.name!r}, {name!r}: probability {p} is not between 0 and 1")
                spec = rest[0] if len(rest) == 1 else tuple(rest)
            cash = 0.0
            if isinstance(spec, tuple):
                if len(spec) != 2:
                    raise ValueError(f"{item.name!r}, {name!r}: expected (amount, what follows)")
                cash, spec = spec
            child = self._add(spec, k, name, None if p is None else float(p), float(cash), self.nodes[k].total)
            self.nodes[k].children.append(child)
        if kind == "chance":
            total = sum(self.nodes[c].probability for c in self.nodes[k].children)
            if abs(total - 1) > 1e-6:
                raise ValueError(f"probabilities of {item.name!r}{where} add up to {total:g}, not 1")
        return k

    # ---- solution ------------------------------------------------------

    def _certain(self, p, v) -> float:
        """Certainty equivalent of a lottery."""
        if self.risk_tolerance is None:
            return float(p @ v)
        sign = 1 if self.maximize else -1
        z = -sign * v / self.risk_tolerance
        top = z[p > 0].max()
        return float(-sign * self.risk_tolerance * (top + np.log(p @ np.exp(np.minimum(z - top, 0)))))

    def _solve(self, known: dict | None = None) -> Solution:
        """Roll back; ``known`` fixes the outcome of named events."""
        n = len(self.nodes)
        value, expected, choice = np.zeros(n), np.zeros(n), np.full(n, -1)
        better = np.argmax if self.maximize else np.argmin
        for k in reversed(range(n)):  # children always come after their parent
            node, c = self.nodes[k], self.nodes[k].children
            if node.kind == "end":
                value[k] = expected[k] = node.total
            elif node.kind == "decision":
                choice[k] = c[int(better(value[c]))]
                value[k], expected[k] = value[choice[k]], expected[choice[k]]
            else:
                p = np.array([self.nodes[i].probability for i in c])
                if known and node.name in known:
                    p = np.array([float(self.nodes[i].label == known[node.name]) for i in c])
                value[k], expected[k] = self._certain(p, value[c]), p @ expected[c]
        return Solution(value, expected, choice)

    @property
    def value(self) -> float:
        """Value of the optimal policy: certainty equivalent, or expected value without risk tolerance."""
        return float(self.solution.value[0])

    @property
    def expected_value(self) -> float:
        """Expected value of the optimal policy."""
        return float(self.solution.expected[0])

    @property
    def options(self) -> dict[str, float]:
        """Value of each option of the first decision, best first."""
        root = self.nodes[0]
        if root.kind != "decision":
            raise ValueError("the tree does not start with a decision")
        found = {self.nodes[c].label: float(self.solution.value[c]) for c in root.children}
        return dict(sorted(found.items(), key=lambda kv: kv[1], reverse=self.maximize))

    def path(self, k: int) -> list[tuple[str, str]]:
        """``(node name, branch taken)`` from the root to node ``k``."""
        out = []
        while (parent := self.nodes[k].parent) is not None:
            out.append((self.nodes[parent].name, self.nodes[k].label))
            k = parent
        return out[::-1]

    def _reached(self, start: int = 0) -> list[tuple[int, float]]:
        """Nodes reachable under the optimal policy from ``start``, with their probability."""
        out, stack = [], [(start, 1.0)]
        while stack:
            k, p = stack.pop()
            out.append((k, p))
            node = self.nodes[k]
            if node.kind == "decision":
                stack.append((int(self.solution.choice[k]), p))
            elif node.kind == "chance":
                stack += [(c, p * self.nodes[c].probability) for c in reversed(node.children)
                          if self.nodes[c].probability > 0]
        return out

    def policy(self) -> list[dict]:
        """What to choose at every decision the optimal policy can reach."""
        return [
            {"given": self.path(k), "decision": self.nodes[k].name,
             "choice": self.nodes[int(self.solution.choice[k])].label,
             "value": float(self.solution.value[k]), "probability": p}
            for k, p in self._reached() if self.nodes[k].kind == "decision"
        ]

    def risk_profile(self, option: str | None = None) -> RiskProfile:
        """Distribution of the final amount, choosing optimally.

        ``option`` forces that branch of the first decision and is optimal afterwards.
        """
        start = 0
        if option is not None:
            match = [c for c in self.nodes[0].children if self.nodes[c].label == option]
            if self.nodes[0].kind != "decision" or not match:
                raise KeyError(f"{option!r} is not an option of the first decision")
            start = match[0]
        ends: dict[float, float] = {}
        for k, p in self._reached(start):
            if self.nodes[k].kind == "end":
                v = float(f"{self.nodes[k].total:.12g}")  # merge amounts equal up to rounding
                ends[v] = ends.get(v, 0) + p
        values = sorted(ends)
        return RiskProfile(np.array(values), np.array([ends[v] for v in values]))

    def value_of_perfect_information(self, event: str) -> float:
        """Most it is worth paying to know the outcome of ``event`` before any decision.

        Every chance node with that name is taken as the same event, so they must
        have the same outcomes and probabilities. That rules out events whose
        probabilities depend on a decision or on an earlier signal.
        """
        seen = [k for k, n in enumerate(self.nodes) if n.kind == "chance" and n.name == event]
        if not seen:
            raise KeyError(f"there is no chance event called {event!r}")
        dists = [{self.nodes[c].label: self.nodes[c].probability for c in self.nodes[k].children} for k in seen]
        first = dists[0]
        for d in dists[1:]:
            if d.keys() != first.keys() or any(abs(d[x] - first[x]) > 1e-9 for x in first):
                raise ValueError(f"the probabilities of {event!r} change across the tree, "
                                 "so it cannot be revealed in advance as one event")
        if any((event in [name for name, _ in self.path(k)]) for k in seen):
            raise ValueError(f"{event!r} happens twice along one path; give each occurrence its own name")
        informed = np.array([self._solve({event: x}).value[0] for x in first])
        gain = self._certain(np.array(list(first.values())), informed) - self.value
        return max(0.0, gain if self.maximize else -gain)

    def report(self, path, title: str | None = None, lang: str = "en", tornado=None) -> Path:
        """Write a self-contained interactive HTML report (``lang``: "en" or "es").

        ``tornado`` takes the result of :func:`riskchoice.tree.tornado`.
        """
        from .report import write_report

        return write_report(self, path, title=title, lang=lang, tornado=tornado)
