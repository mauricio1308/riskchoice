"""Monte Carlo propagation of uncertain judgments to the final ranking."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def sample_judgments(bounds: np.ndarray, samples: int, rng: np.random.Generator) -> np.ndarray:
    """Draw from a triangular distribution on the log scale.

    ``bounds`` has shape ``(m, 3)`` with low, most likely and high values. The log
    scale makes "a over b" and "b over a" equivalent statements.
    """
    low, mode, high = np.log(bounds).T
    out = np.tile(mode, (samples, 1))
    free = high > low
    if free.any():
        out[:, free] = rng.triangular(low[free], mode[free], high[free], (samples, free.sum()))
    return np.exp(out)


@dataclass(frozen=True)
class RankUncertainty:
    """Simulated scores, shape ``(samples, alternatives)``, and their summaries."""

    alternatives: tuple[str, ...]
    scores: np.ndarray

    @property
    def rank_probability(self) -> np.ndarray:
        """``[a, r]``: share of simulations where alternative a takes rank r (0 = first)."""
        n = len(self.alternatives)
        order = np.argsort(-self.scores, axis=1, kind="stable")
        return np.array([(order == a).mean(axis=0) for a in range(n)])

    @property
    def win_probability(self) -> np.ndarray:
        """``[a, b]``: share of simulations where a scores strictly above b."""
        return (self.scores[:, :, None] > self.scores[:, None, :]).mean(axis=0)

    @property
    def standard_error(self) -> np.ndarray:
        """Monte Carlo standard error of ``rank_probability``."""
        p = self.rank_probability
        return np.sqrt(p * (1 - p) / len(self.scores))

    def interval(self, level: float = 0.9) -> np.ndarray:
        """Central interval of each score, shape ``(alternatives, 2)``."""
        tail = (1 - level) / 2
        return np.quantile(self.scores, [tail, 1 - tail], axis=0).T
