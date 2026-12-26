"""Which way to power a small factory costs less over five years? Synthetic data: every number is invented."""

import sys
from pathlib import Path

from riskchoice.simulation import PERT, Normal, Triangular, Uniform, serial, simulate

YEARS = range(1, 6)
INPUTS = {"Solar investment": Triangular(300, 340, 430), "Generator investment": Uniform(90, 120),
          "Demand growth": PERT(0.0, 0.03, 0.09)} | {
    f"Energy price, year {t}": Normal(0.95 + 0.03 * t, 0.06 + 0.03 * t) for t in YEARS}


def costs(**x):
    """Present value of the costs, in thousands, at 10% a year."""
    out = {"Grid": 0, "Solar": x["Solar investment"], "Generator": x["Generator investment"]}
    for t in YEARS:
        demand = 110 * (1 + x["Demand growth"]) ** t
        price = x[f"Energy price, year {t}"]
        out["Grid"] = out["Grid"] + demand * price / 1.1**t
        out["Solar"] = out["Solar"] + (8 + 0.2 * demand * price) / 1.1**t
        out["Generator"] = out["Generator"] + (12 + 0.75 * demand * price) / 1.1**t
    return out


def run(trials=10_000):
    prices = [f"Energy price, year {t}" for t in YEARS]
    return simulate(costs, INPUTS, trials, correlations=serial(prices, 0.5))


if __name__ == "__main__":
    sim = run()
    for name in sim.outputs:
        print(name, {k: round(v, 2) for k, v in sim.summary(name).items()})
    print(sim.probability_best(maximize=False))
    out = Path(sys.argv[1] if len(sys.argv) > 1 else "simulation_solar_or_grid.html")
    print(sim.report(out, title="Powering a factory (synthetic example)", maximize=False, threshold=450,
                     lang=sys.argv[2] if len(sys.argv) > 2 else "en"))
