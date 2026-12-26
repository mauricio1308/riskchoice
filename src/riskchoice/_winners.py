"""Ranges of a weight over which each alternative is the best."""

from __future__ import annotations

import numpy as np


def winners(names, at0, at1) -> list[dict]:
    """Scores move in a straight line from ``at0`` (weight 0) to ``at1`` (weight 1)."""
    at0, at1 = np.asarray(at0, dtype=float), np.asarray(at1, dtype=float)
    cuts = {0.0, 1.0}
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            d0, d1 = at0[i] - at0[j], at1[i] - at1[j]
            if d0 * d1 < 0:
                cuts.add(float(d0 / (d0 - d1)))
    cuts = sorted(cuts)
    out: list[dict] = []
    for a, b in zip(cuts, cuts[1:]):
        w = (a + b) / 2
        best = names[int(np.argmax((1 - w) * at0 + w * at1))]
        if out and out[-1]["best"] == best:
            out[-1]["to"] = b
        else:
            out.append({"best": best, "from": a, "to": b})
    return out
