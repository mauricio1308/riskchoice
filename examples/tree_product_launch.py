"""Should a company test the market before launching? Synthetic data: every number is invented."""

import sys
from pathlib import Path

from riskchoice.tree import Chance, Decision, Tree, revise, tornado

BASE = {"Market is strong": (0.3, 0.45, 0.6), "Revenue if strong": (700, 900, 1100),
        "Revenue if weak": (50, 150, 250), "Launch cost": (350, 450, 550), "Test cost": (10, 25, 60)}


def build(**x):
    prior = {"Strong": x["Market is strong"], "Weak": 1 - x["Market is strong"]}
    signals, posterior = revise(prior, {"Strong": {"Good": 0.85, "Bad": 0.15}, "Weak": {"Good": 0.25, "Bad": 0.75}})

    def launch(p):
        market = Chance("Market", {"Strong": (p["Strong"], x["Revenue if strong"]),
                                   "Weak": (p["Weak"], x["Revenue if weak"])})
        return Decision("Launch?", {"Launch": (-x["Launch cost"], market), "Do not launch": 0})

    test = Chance("Test result", {s: (signals[s], launch(posterior[s])) for s in signals})
    return Tree(Decision("Test the market first?", {"Test": (-x["Test cost"], test), "No test": launch(prior)}))


if __name__ == "__main__":
    out = Path(sys.argv[1] if len(sys.argv) > 1 else "tree_product_launch.html")
    tree = build(**{name: r[1] for name, r in BASE.items()})
    print({k: round(v, 1) for k, v in tree.options.items()})
    for step in tree.policy():
        print(step["given"], "->", step["choice"])
    print(tree.report(out, title="Product launch (synthetic example)", tornado=tornado(build, BASE),
                      lang=sys.argv[2] if len(sys.argv) > 2 else "en"))
