"""Where should a town build its library? Synthetic data: every judgment is invented.

Three participants start from their own weights and scores; each judgment is the
resulting ratio with random noise, rounded to Saaty's 1 to 9 scale.
"""

import sys
from pathlib import Path

import numpy as np

from riskchoice.ahp import Model

SITES = ["Old Station", "Riverside", "Market Square", "North Campus"]
CRITERIA = {"Access": {"Transit": {}, "Walkability": {}}, "Cost": {}, "Space": {}, "Community fit": {}}

IMPORTANCE = {
    "Planner": {"Access": 5, "Cost": 2, "Space": 2, "Community fit": 3, "Transit": 3, "Walkability": 2},
    "Treasurer": {"Access": 2, "Cost": 6, "Space": 2, "Community fit": 1, "Transit": 1, "Walkability": 1},
    "Neighbour": {"Access": 3, "Cost": 1, "Space": 2, "Community fit": 5, "Transit": 1, "Walkability": 3},
}
SITE_QUALITY = {
    "Transit": [6, 2, 5, 2],
    "Walkability": [3, 3, 7, 1],
    "Cost": [3, 4, 1, 5],
    "Space": [3, 5, 1, 6],
    "Community fit": [5, 3, 5, 1],
}


def to_scale(ratio):
    return min(9, max(1, round(ratio))) if ratio >= 1 else 1 / min(9, max(1, round(1 / ratio)))


def build(seed=7):
    rng = np.random.default_rng(seed)
    model = Model("Library site (synthetic example)", SITES, CRITERIA)
    for person, importance in IMPORTANCE.items():
        for node in model.nodes:
            values = importance if model.children[node] else dict(zip(SITES, SITE_QUALITY[node]))
            model.compare(person, node, {
                (a, b): to_scale(values[a] / values[b] * np.exp(rng.normal(0, 0.3)))
                for a, b in model.pairs(node)
            })
    return model


if __name__ == "__main__":
    out = Path(sys.argv[1] if len(sys.argv) > 1 else "ahp_library_site.html")
    model = build()
    for name, score in model.evaluate().ranking:
        print(f"{name:15s} {score:.3f}")
    print(model.report(out, lang=sys.argv[2] if len(sys.argv) > 2 else "en"))
