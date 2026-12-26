# riskchoice

Decision analysis under risk and uncertainty in Python. This first release covers one method; utility theory, decision trees and Monte Carlo simulation are planned.

## `riskchoice.ahp`

Group decisions with the Analytic Hierarchy Process (AHP) when people are unsure and disagree. Besides the ranking, it answers:

- **How certain is it?** Uncertain judgments are simulated to give the chance of each alternative taking each place.
- **What would change the winner?** The smallest change to each single judgment that puts another alternative first.
- **Where is the inconsistency?** The judgment that clashes most with the rest, and the value the rest imply.
- **Where does the group disagree?** The comparisons where participants are furthest apart.

`model.report("report.html")` puts all of this in one interactive page that works offline, in English or Spanish.

## Install

```bash
pip install riskchoice
```

## Use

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

## Method

| Step | Choice |
|---|---|
| Priorities | Principal eigenvector |
| Consistency | Saaty's consistency ratio |
| Group | Weighted geometric mean of individual judgments |
| Synthesis | `synthesis="distributive"` (default) or `"ideal"`; they can rank differently |
| Uncertainty | Independent triangular draws on the log scale |
| Implied judgment | Harker's method for incomplete matrices, dropping one judgment at a time |
| Tipping point | One pooled judgment moved over 1/9 to 9, the rest fixed |

## Limits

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
