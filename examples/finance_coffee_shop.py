"""Is a coffee shop worth opening, and how risky is it? Synthetic data: every number is invented."""

import sys
from pathlib import Path

from riskchoice.finance import Project
from riskchoice.simulation import PERT, Normal, Triangular, simulate

RATE = 0.14


def shop(customers=100.0, growth=0.05, ticket=6.0, investment=260.0):
    """Amounts in thousands. ``customers`` is per day, in the first year."""
    sales = [customers * (1 + growth) ** t * ticket * 330 / 1000 for t in range(5)]
    costs = {"Ingredients": [0.32 * s for s in sales], "Staff": [42 * 1.04**t for t in range(5)], "Rent": 28}
    return Project(investment, sales, costs, depreciation=44, tax_rate=0.3, working_capital=[6, 1, 1, 1, -9],
                   salvage=40)


def simulate_npv(trials=10_000):
    return simulate(lambda **x: {"Net present value": shop(**x).npv(RATE)}, {
        "customers": PERT(60, 100, 130), "growth": Normal(0.05, 0.03), "ticket": Normal(6, 0.5),
        "investment": Triangular(240, 260, 330)}, trials)


if __name__ == "__main__":
    lang = sys.argv[2] if len(sys.argv) > 2 else "en"
    out = Path(sys.argv[1] if len(sys.argv) > 1 else "finance_coffee_shop.html")
    print({k: round(v, 3) for k, v in shop().indicators(RATE).items()})
    print(shop().report(out, RATE, title="Coffee shop (synthetic example)", lang=lang))
    sim = simulate_npv()
    print("Chance of losing value:", sim.probability_below(0))
    print(sim.report(out.with_name(out.stem + "_risk.html"), title="Coffee shop: risk (synthetic example)", threshold=0,
                     lang=lang))
