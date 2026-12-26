"""The decision model: hierarchy, participants, synthesis and diagnostics."""

from __future__ import annotations

import json
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path

import numpy as np

from .core import (
    SCALE_MAX,
    consistency_ratio,
    matrix_from_judgments,
    priorities,
    repair_suggestions,
)
from .uncertainty import RankUncertainty, sample_judgments


@dataclass(frozen=True)
class Evaluation:
    """Result of synthesising one set of judgments."""

    alternatives: tuple[str, ...]
    scores: np.ndarray
    local: dict[str, np.ndarray]
    consistency: dict[str, float]

    @property
    def ranking(self) -> list[tuple[str, float]]:
        order = np.argsort(-self.scores, kind="stable")
        return [(self.alternatives[i], float(self.scores[i])) for i in order]

    @property
    def winner(self) -> str:
        return self.ranking[0][0]


class Model:
    """An AHP hierarchy judged by one or more participants.

    ``criteria`` is a list of names, or a nested dict for sub-criteria::

        Model("Site", ["A", "B"], {"Cost": {}, "Access": {"Transit": {}, "Parking": {}}})

    Alternatives are compared under every criterion that has no sub-criteria.

    ``synthesis`` sets how alternatives are combined across criteria.
    ``"distributive"`` uses their priorities as they are (they sum to 1 under each
    criterion). ``"ideal"`` first divides them by the best one under each criterion,
    then rescales the final scores to sum to 1. The two can rank differently, so
    state which one you used.
    """

    def __init__(self, goal: str, alternatives, criteria, synthesis: str = "distributive"):
        if synthesis not in ("distributive", "ideal"):
            raise ValueError("synthesis must be 'distributive' or 'ideal'")
        self.synthesis = synthesis
        self.goal = goal
        self.alternatives = tuple(alternatives)
        self.children: dict[str, tuple[str, ...]] = {}
        self._judgments: dict[str, dict[str, np.ndarray]] = {}
        self._weights: dict[str, float] = {}
        if len(set(self.alternatives)) != len(self.alternatives) or len(self.alternatives) < 2:
            raise ValueError("at least two alternatives with distinct names are required")
        if not isinstance(criteria, dict):
            criteria = {name: {} for name in criteria}
        if not criteria:
            raise ValueError("at least one criterion is required")
        self._add(goal, criteria)

    def _add(self, name, sub):
        if name in self.children:
            raise ValueError(f"names in the hierarchy must be unique: {name!r} is repeated")
        if not isinstance(sub, dict):
            sub = {child: {} for child in sub}
        self.children[name] = tuple(sub)
        for child, below in sub.items():
            self._add(child, below)

    # ---- structure -----------------------------------------------------

    @property
    def nodes(self) -> tuple[str, ...]:
        """Goal and criteria, parents before children."""
        return tuple(self.children)

    @property
    def participants(self) -> tuple[str, ...]:
        return tuple(self._judgments)

    def items(self, node: str) -> tuple[str, ...]:
        """What is compared under ``node``: its sub-criteria or the alternatives."""
        if node not in self.children:
            raise KeyError(f"unknown node {node!r}; expected one of {list(self.children)}")
        return self.children[node] or self.alternatives

    def pairs(self, node: str) -> list[tuple[str, str]]:
        return list(combinations(self.items(node), 2))

    # ---- input ---------------------------------------------------------

    def add_participant(self, name: str, weight: float = 1.0) -> None:
        """Register a participant; ``weight`` is their influence in the group."""
        if not (np.isfinite(weight) and weight > 0):
            raise ValueError("participant weight must be positive")
        self._judgments.setdefault(name, {})
        self._weights[name] = float(weight)

    def compare(self, participant: str, node: str, judgments: dict) -> None:
        """Record every pairwise judgment of one participant under ``node``.

        ``{("A", "B"): 3}`` means A is 3 times as important (or preferred) as B.
        A value may be ``(low, most_likely, high)`` when the participant is unsure.
        """
        pairs = self.pairs(node)
        index = {frozenset(p): k for k, p in enumerate(pairs)}
        bounds = np.full((len(pairs), 3), np.nan)
        for (a, b), value in judgments.items():
            key = frozenset((a, b))
            if key not in index:
                raise ValueError(f"({a!r}, {b!r}) is not a comparison under {node!r}")
            k = index[key]
            if not np.isnan(bounds[k, 0]):
                raise ValueError(f"({a!r}, {b!r}) is judged twice under {node!r}")
            v = np.broadcast_to(np.asarray(value, dtype=float), (3,))
            if not (np.isfinite(v).all() and 0 < v[0] <= v[1] <= v[2]):
                raise ValueError(f"({a!r}, {b!r}): expected a number or (low, most_likely, high)")
            if v[2] > SCALE_MAX + 1e-9 or v[0] < 1 / SCALE_MAX - 1e-9:
                raise ValueError(f"({a!r}, {b!r}): judgments must lie between 1/9 and 9")
            bounds[k] = v if pairs[k] == (a, b) else 1 / v[::-1]
        missing = [pairs[k] for k in np.flatnonzero(np.isnan(bounds[:, 0]))]
        if missing:
            raise ValueError(f"missing judgments under {node!r}: {missing}")
        if participant not in self._judgments:
            self.add_participant(participant)
        self._judgments[participant][node] = bounds

    # ---- synthesis -----------------------------------------------------

    def _judges(self, node, participant=None):
        if participant is not None and participant not in self._judgments:
            raise KeyError(f"unknown participant {participant!r}")
        who = self.participants if participant is None else (participant,)
        who = [p for p in who if node in self._judgments[p]]
        if not who and len(self.items(node)) > 1:
            raise ValueError(f"no judgments for {node!r}" + (f" by {participant!r}" if participant else ""))
        return who

    def is_complete(self, participant: str) -> bool:
        """Whether the participant judged every node, so they have their own ranking."""
        return all(n in self._judgments[participant] for n in self.nodes if self.pairs(n))

    def _pool(self, node, participant, draw):
        """Weighted geometric mean of the judgments (aggregation of individual judgments)."""
        who = self._judges(node, participant)
        if not who:
            return draw(np.empty((0, 3)))
        w = np.array([self._weights[p] for p in who])
        logs = [np.log(draw(self._judgments[p][node])) for p in who]
        return np.exp(np.tensordot(w / w.sum(), np.array(logs), axes=1))

    def judgments(self, node: str, participant: str | None = None) -> np.ndarray:
        """Most likely judgments under ``node``, pooled over the group by default."""
        return self._pool(node, participant, lambda b: b[:, 1])

    def _synthesize(self, local):
        """Global scores from local priorities; arrays broadcast."""
        ideal = self.synthesis == "ideal"

        def score(node):
            p = local[node]
            if not self.children[node]:
                return p / p.max(-1, keepdims=True) if ideal else p
            return sum(p[..., k, None] * score(c) for k, c in enumerate(self.children[node]))

        s = score(self.goal)
        return s / s.sum(-1, keepdims=True)

    def evaluate(self, participant: str | None = None) -> Evaluation:
        """Scores for the group, or for one participant."""
        local, cr = {}, {}
        for node in self.nodes:
            a = matrix_from_judgments(self.judgments(node, participant), len(self.items(node)))
            local[node] = priorities(a)
            cr[node] = consistency_ratio(a)
        return Evaluation(self.alternatives, self._synthesize(local), local, cr)

    # ---- diagnostics ---------------------------------------------------

    def simulate(self, samples: int = 5000, factor: float = 1.0, seed: int | None = 0,
                 participant: str | None = None) -> RankUncertainty:
        """Propagate judgment uncertainty to the ranking.

        Judgments given as ``(low, most_likely, high)`` use those limits. A judgment
        given as one number v ranges over ``[v / factor, v * factor]``, cut to the
        1/9 to 9 scale; the default factor of 1 treats it as exact. Judgments are
        drawn independently.
        """
        if factor < 1:
            raise ValueError("factor must be at least 1")
        if samples < 1:
            raise ValueError("samples must be at least 1")
        rng = np.random.default_rng(seed)

        def draw(b):
            b = b.copy()
            exact = b[:, 0] == b[:, 2]
            b[exact, 0] = np.maximum(b[exact, 1] / factor, np.minimum(1 / SCALE_MAX, b[exact, 1]))
            b[exact, 2] = np.minimum(b[exact, 1] * factor, np.maximum(SCALE_MAX, b[exact, 1]))
            return sample_judgments(b, samples, rng)

        local = {
            node: priorities(matrix_from_judgments(self._pool(node, participant, draw), len(self.items(node))))
            for node in self.nodes
        }
        return RankUncertainty(self.alternatives, self._synthesize(local))

    def inconsistencies(self) -> list[dict]:
        """Consistency of every matrix, with the single judgment that hurts it most.

        Covers each participant and, when there are several, the pooled group
        (``participant`` is ``None``). Worst first.
        """
        who = list(self.participants) + ([None] if len(self.participants) > 1 else [])
        out = []
        for p in who:
            for node in self.nodes:
                items = self.items(node)
                if len(items) < 3 or (p is not None and node not in self._judgments[p]):
                    continue
                a = matrix_from_judgments(self.judgments(node, p), len(items))
                r = repair_suggestions(a)[0]
                out.append({"participant": p, "node": node, "pair": (items[r["i"]], items[r["j"]]),
                            "current": r["current"], "implied": r["implied"],
                            "cr": r["cr_before"], "cr_after": r["cr_after"]})
        return sorted(out, key=lambda r: -r["cr"])

    def disagreements(self) -> list[dict]:
        """Judgments ordered by how far apart the participants are.

        ``ratio`` is the largest judgment divided by the smallest: 1 is full
        agreement, 81 is the maximum on the 1/9 to 9 scale.
        """
        out = []
        for node in self.nodes:
            who = [p for p in self.participants if node in self._judgments[p]]
            if len(who) < 2:
                continue
            pooled = self.judgments(node)
            for k, pair in enumerate(self.pairs(node)):
                values = {p: float(self._judgments[p][node][k, 1]) for p in who}
                out.append({"node": node, "pair": pair, "values": values, "group": float(pooled[k]),
                            "ratio": max(values.values()) / min(values.values())})
        return sorted(out, key=lambda r: -r["ratio"])

    def tipping_points(self, grid: int = 161) -> list[dict]:
        """Smallest change in each single pooled judgment that changes the winner.

        Each judgment is moved over the 1/9 to 9 scale while the rest stay fixed.
        ``factor`` is how much it must be multiplied or divided by; judgments that
        cannot change the winner on their own are left out. Closest first. Flips
        narrower than one step of the logarithmic grid can be missed.
        """
        base = self.evaluate()
        win = int(np.argmax(base.scores))
        out = []
        for node in self.nodes:
            n = len(self.items(node))
            pooled = self.judgments(node)

            def winners(k, logs):
                u = np.tile(pooled, (len(logs), 1))
                u[:, k] = np.exp(logs)
                local = {**base.local, node: priorities(matrix_from_judgments(u, n))}
                return np.argmax(self._synthesize(local), axis=-1)

            for k, pair in enumerate(self.pairs(node)):
                now = np.log(pooled[k])
                best = None
                for end in (-np.log(SCALE_MAX), np.log(SCALE_MAX)):
                    logs = np.linspace(now, end, grid)
                    flipped = np.flatnonzero(winners(k, logs) != win)
                    if not len(flipped) or flipped[0] == 0:
                        continue
                    keep, flip = logs[flipped[0] - 1], logs[flipped[0]]
                    for _ in range(40):
                        mid = (keep + flip) / 2
                        if winners(k, np.array([mid]))[0] == win:
                            keep = mid
                        else:
                            flip = mid
                    if best is None or abs(flip - now) < abs(best - now):
                        best = flip
                if best is not None:
                    out.append({"node": node, "pair": pair, "current": float(pooled[k]),
                                "tipping": float(np.exp(best)), "factor": float(np.exp(abs(best - now))),
                                "new_winner": self.alternatives[winners(k, np.array([best]))[0]]})
        return sorted(out, key=lambda r: r["factor"])

    def weight_sensitivity(self, criterion: str, weights=None) -> tuple[np.ndarray, np.ndarray]:
        """Scores as the local weight of ``criterion`` goes from 0 to 1.

        Its siblings keep their proportions. Returns ``(weights, scores)``.
        """
        parent = next((n for n, c in self.children.items() if criterion in c), None)
        if parent is None:
            raise KeyError(f"unknown criterion {criterion!r}")
        t = np.linspace(0, 1, 101) if weights is None else np.asarray(weights, dtype=float)
        base = self.evaluate()
        k = self.children[parent].index(criterion)
        w = base.local[parent]
        if len(w) == 1:
            raise ValueError(f"{criterion!r} has no siblings, so its weight is always 1")
        p = w * ((1 - t) / (1 - w[k]))[:, None]
        p[:, k] = t
        return t, self._synthesize({**base.local, parent: p})

    # ---- files ---------------------------------------------------------

    def to_dict(self) -> dict:
        def tree(node):
            return {c: tree(c) for c in self.children[node]}

        return {
            "goal": self.goal,
            "alternatives": list(self.alternatives),
            "criteria": tree(self.goal),
            "synthesis": self.synthesis,
            "participants": [
                {"name": p, "weight": self._weights[p],
                 "judgments": {node: [[a, b, (float(v[1]) if v[0] == v[2] else v.tolist())]
                                      for (a, b), v in zip(self.pairs(node), bounds)]
                               for node, bounds in self._judgments[p].items()}}
                for p in self.participants
            ],
        }

    @classmethod
    def from_dict(cls, data: dict) -> "Model":
        model = cls(data["goal"], data["alternatives"], data["criteria"],
                    data.get("synthesis", "distributive"))
        for p in data["participants"]:
            model.add_participant(p["name"], p.get("weight", 1.0))
            for node, rows in p["judgments"].items():
                if len({frozenset(r[:2]) for r in rows}) != len(rows):
                    raise ValueError(f"a pair is judged twice under {node!r} by {p['name']!r}")
                model.compare(p["name"], node, {(a, b): v for a, b, v in rows})
        return model

    def save(self, path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load(cls, path) -> "Model":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))

    def report(self, path, lang: str = "en", samples: int = 5000, factor: float = 1.5,
               seed: int | None = 0) -> Path:
        """Write a self-contained interactive HTML report (``lang``: "en" or "es")."""
        from .report import write_report

        return write_report(self, path, lang=lang, samples=samples, factor=factor, seed=seed)
