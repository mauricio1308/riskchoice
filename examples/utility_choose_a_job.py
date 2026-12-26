"""Two views of one choice: how much risk to take, and what matters. Synthetic data: every number is invented."""

import sys
from pathlib import Path

from riskchoice.simulation import Normal, Triangular
from riskchoice.utility import Maut, Prospects

INCOME = Prospects({  # yearly income, in thousands
    "Large company": Normal(60, 3),
    "Startup": {30: 0.35, 70: 0.45, 160: 0.2},
    "Freelance": Triangular(25, 60, 130),
})


def jobs():
    m = Maut("Job", {"Large company": {"Income": 60, "Growth": 4, "Free days": 15, "Commute": 50},
                     "Startup": {"Income": 74, "Growth": 9, "Free days": 10, "Commute": 25},
                     "Freelance": {"Income": 72, "Growth": 6, "Free days": 25, "Commute": 0}},
             {"Career": {"Income": {}, "Growth": {}}, "Life": {"Free days": {}, "Commute": {}}})
    m.scale("Income", curve={50: 0, 65: 0.7, 80: 1})
    m.scale("Growth", worst=1, best=10)
    m.scale("Free days", worst=10, best=30)
    m.scale("Commute", worst=60, best=0)
    m.swing("Job", {"Career": 100, "Life": 70})
    m.swing("Career", {"Income": 100, "Growth": 80})
    m.swing("Life", {"Free days": 100, "Commute": 60})
    return m


if __name__ == "__main__":
    out = Path(sys.argv[1] if len(sys.argv) > 1 else "utility_choose_a_job.html")
    lang = sys.argv[2] if len(sys.argv) > 2 else "en"
    print("On average:", INCOME.expected_values())
    print("Risk tolerance 25:", INCOME.certainty_equivalents(25))
    print("Several attributes:", jobs().utilities())
    print(INCOME.report(out.with_name(out.stem + "_risk.html"), 25, title="Income (synthetic example)", lang=lang))
    print(jobs().report(out, title="Choosing a job (synthetic example)", lang=lang))
