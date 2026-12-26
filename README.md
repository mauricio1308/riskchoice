# riskchoice

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25668456.svg)](https://doi.org/10.5281/zenodo.25668456)

Decision analysis under risk and uncertainty in Python. Every method comes with an interactive report: one HTML file that works offline, in English or Spanish.

| Module | For |
|---|---|
| `riskchoice.tree` | Decisions in stages, with uncertain events |
| `riskchoice.simulation` | Uncertain inputs, by Monte Carlo |
| `riskchoice.bayes` | Causes and evidence, by Bayesian networks |
| `riskchoice.finance` | Investment projects and their indicators |
| `riskchoice.utility` | Attitude to risk, and several attributes (MAUT) |
| `riskchoice.ahp` | Several criteria, several people |

## Install

```bash
pip install riskchoice
```

## `riskchoice.tree`

```python
from riskchoice.tree import Chance, Decision, Tree

demand = Chance("Demand", {"High": (0.4, 900), "Low": (0.6, 150)})   # (probability, amount)
tree = Tree(Decision("Launch?", {"Launch": (-400, demand), "Wait": 0}))  # (amount on the way, what follows)

tree.options                                      # value of each first choice
tree.policy()                                     # what to do at every decision
tree.risk_profile().probability_below(0)          # chance of a loss
tree.value_of_perfect_information("Demand")       # most worth paying to know it first
tree.report("tree.html", lang="en")
```

- `Tree(root, maximize=False)` works with costs; `risk_tolerance=R` compares certainty equivalents under exponential utility instead of expected values.
- `revise(prior, likelihood)` applies Bayes' theorem, for trees with a test or study.
- `tornado(build, ranges)` and `sweep(build, base, name, values)` rebuild the tree with other inputs.

In the report you can fold branches, move probabilities and see the policy change, and read how each node is calculated. Full example: `python examples/tree_product_launch.py`.

## `riskchoice.simulation`

```python
from riskchoice.simulation import Normal, Triangular, simulate

def costs(**x):                                   # one array per input, one value per trial
    return {"Buy": x["Price"], "Rent": 12 * x["Monthly rent"]}

sim = simulate(costs, {"Price": Triangular(80, 100, 150), "Monthly rent": Normal(9, 1.5)}, trials=10_000)

sim.summary("Buy")
sim.percentile(90, "Buy")
sim.probability_above(120, "Buy")
sim.contribution("Buy")                           # which input drives it
sim.probability_best(maximize=False)
sim.report("simulation.html", maximize=False, threshold=120)
```

- Distributions: `Normal`, `Lognormal`, `Uniform`, `Triangular`, `PERT`, `Exponential`, `Gamma`, `Discrete`, `Binomial`, `Poisson`, `Geometric`.
- `correlations={("a", "b"): 0.4}` sets rank correlations. For a series such as a price over the years, use `serial(names, 0.4)`.
- `outcome_interval` is where one result will probably fall; `mean_interval` is how precise the simulated mean is.
- `sim.fit("Buy")` tests which distribution an output resembles. It needs `pip install "riskchoice[fit]"`.

In the report you can set a range and read its probability. Full example: `python examples/simulation_solar_or_grid.py`.

## `riskchoice.bayes`

```python
from riskchoice.bayes import Network

net = Network()
net.add("Rain", {"Yes": 0.2, "No": 0.8})
net.add("Sprinkler", {"On": 0.3, "Off": 0.7})
net.add("Grass", {("Yes", "On"): {"Wet": 0.99, "Dry": 0.01}, ("Yes", "Off"): {"Wet": 0.9, "Dry": 0.1},
                  ("No", "On"): {"Wet": 0.8, "Dry": 0.2}, ("No", "Off"): {"Wet": 0.05, "Dry": 0.95}},
        parents=["Rain", "Sprinkler"])

net.probabilities("Rain", {"Grass": "Wet"})       # from effect back to cause
net.sensitivity("Rain", "Yes")                    # what would be most useful to find out
net.report("network.html", target="Rain", state="Yes")
```

- `Network.from_data(cases, parents={"Rain": [], "Grass": ["Rain"]})` estimates the tables from observed cases, for arrows you already know. It does not search for the arrows.
- `Network.from_hugin("model.oobn")` and `Network.from_bif("model.bif")` read files from other tools.

Probabilities are exact, not sampled; networks where many variables depend on each other can take too much memory.

In the report you can click a state to mark it as known and see the whole network update. Full example: `python examples/bayes_machine_failure.py`.

## `riskchoice.finance`

```python
from riskchoice.finance import Project

shop = Project(investment=260, revenue=[198, 208, 218, 229, 241], costs={"Staff": 45, "Other": [90, 94, 98, 102, 106]},
               depreciation=44, tax_rate=0.3, working_capital=[6, 1, 1, 1, -9], salvage=40)

shop.indicators(0.14)          # NPV, IRR, modified IRR, annual equivalent, benefit/cost, payback
shop.table()                   # EBITDA, EBIT, taxes, free cash flow...
shop.report("project.html", rate=0.14)
```

- `npv`, `irr`, `mirr`, `annual_equivalent`, `benefit_cost` and `payback` also work alone, on any list of flows from period 0.
- `irr` is `nan` when there is none or more than one; `mirr` always has one value.
- Any amount can be uncertain: build the `Project` inside the model of `simulate` to get the chance of losing value.
- A year with a loss pays no tax, and the loss is not carried to other years.

In the report you can change the cost of capital and the estimates, and see how wrong they can be before the project stops paying. Full example: `python examples/finance_coffee_shop.py`.

## `riskchoice.utility`

How much risk to take:

```python
from riskchoice.simulation import Normal
from riskchoice.utility import Prospects, implied_risk_tolerance

jobs = Prospects({"Company": Normal(60, 3), "Startup": {30: 0.35, 70: 0.45, 160: 0.2}})
jobs.expected_values()                                 # Startup is better on average
tolerance = implied_risk_tolerance({100: 0.5, 0: 0.5}, 35)   # "I would take 35 instead of the coin toss"
jobs.certainty_equivalents(tolerance)                  # sure amount worth as much as each one
jobs.dominated()                                       # choices that hold for everyone
jobs.report("risk.html", risk_tolerance=tolerance)
```

Several attributes, each in its own units:

```python
from riskchoice.utility import Maut

m = Maut("Flat", {"Centre": {"Rent": 900, "Light": 3}, "Suburb": {"Rent": 600, "Light": 5}}, ["Rent", "Light"])
m.scale("Rent", worst=1000, best=500)
m.scale("Light", curve={1: 0, 3: 0.8, 5: 1})           # the first improvements matter most
m.swing("Flat", {"Rent": 100, "Light": 60})            # swing weights
m.utilities()
m.winners("Rent")                                      # which one wins over each range of the weight
m.report("maut.html")
```

- Outcomes can be `{amount: probability}`, a list of equally likely amounts, the outputs of a simulation or a distribution.
- `ExponentialUtility` has constant risk aversion; `PowerUtility` suits total wealth.
- The utility over several attributes is additive: preferences for one must not depend on the others.

Full example: `python examples/utility_choose_a_job.py`.

## `riskchoice.ahp`

Group decisions with the Analytic Hierarchy Process (AHP) when people are unsure and disagree. Besides the ranking, it answers:

- **How certain is it?** Uncertain judgments are simulated to give the chance of each alternative taking each place.
- **What would change the winner?** The smallest change to each single judgment that puts another alternative first.
- **Where is the inconsistency?** The judgment that clashes most with the rest, and the value the rest imply.
- **Where does the group disagree?** The comparisons where participants are furthest apart.

`model.report("report.html")` puts all of this in one interactive page that works offline, in English or Spanish. It also has the sensitivity charts people know from commercial AHP software: dynamic, gradient, performance, head-to-head and two criteria at a time.

```python
from riskchoice.ahp import Model

m = Model("Supplier", ["North", "South"], ["Price", "Quality"])

# 3 means "3 times as important"; (low, most likely, high) when unsure
m.compare("Ana", "Supplier", {("Price", "Quality"): (1, 2, 4)})
m.compare("Ana", "Price", {("North", "South"): 3})
m.compare("Ana", "Quality", {("North", "South"): 1 / 4})

m.compare("Luis", "Supplier", {("Price", "Quality"): 1 / 2})
m.compare("Luis", "Price", {("North", "South"): 2})
m.compare("Luis", "Quality", {("North", "South"): 1 / 3})

m.evaluate().ranking               # pooled group
m.evaluate("Ana").ranking          # one participant
m.simulate(factor=1.5).rank_probability
m.tipping_points()
m.inconsistencies()
m.disagreements()
m.report("report.html", lang="en")
```

Sub-criteria are nested dicts: `{"Cost": {}, "Access": {"Transit": {}, "Parking": {}}}`. Save and reload with `m.save("m.json")` and `Model.load("m.json")`; `riskchoice ahp m.json -o report.html` builds the report from the command line.

A full example with synthetic data: `python examples/ahp_library_site.py`.

To weigh benefits against risks or costs, `BenefitRisk` takes two models, or a model and a plain table:

```python
from riskchoice.ahp import BenefitRisk

both = BenefitRisk(m, {"North": 120, "South": 95}, benefit_weight=0.6)
both.ranking
both.winners()      # which alternative wins over each range of the weight
both.report("benefit_cost.html", labels=("Benefits", "Costs"))
```

### Method

| Step | Choice |
|---|---|
| Priorities | Principal eigenvector |
| Consistency | Saaty's consistency ratio |
| Group | Weighted geometric mean of individual judgments |
| Synthesis | `synthesis="distributive"` (default) or `"ideal"`; they can rank differently |
| Uncertainty | Independent triangular draws on the log scale |
| Implied judgment | Harker's method for incomplete matrices, dropping one judgment at a time |
| Tipping point | One pooled judgment moved over 1/9 to 9, the rest fixed |

### Limits

- Every participant must complete all comparisons under a node they judge; they may skip whole nodes.
- Rank probabilities depend on the uncertainty you assume. `factor` is an assumption, not an estimate, and the report uses 1.5 unless told otherwise.
- Judgments are drawn independently, so systematic bias in a participant is not modelled.
- Tipping points look at one judgment at a time and can miss flips narrower than a grid step.

## Tests

```bash
pip install -e ".[test]"
pytest
```

The tests reproduce a published example (Saaty, 2008, *International Journal of Services Sciences* 1(1), 83–98) and check results that can be derived by hand.

## Cite

Delgado-Quintero, M. R. (2026). *riskchoice: decision analysis under risk and uncertainty in Python*. Zenodo. https://doi.org/10.5281/zenodo.25668456
