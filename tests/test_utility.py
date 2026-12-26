import json
import re
import sys
from pathlib import Path

import numpy as np
import pytest

from riskchoice.simulation import (PERT, Binomial, Exponential, Gamma, Geometric, Lognormal, Normal, Poisson, Triangular,
                                   Uniform, simulate)
from riskchoice.tree import Chance, Tree
from riskchoice.utility import (ExponentialUtility, Maut, PowerUtility, Prospects, certainty_equivalent, dominance,
                                expected_value, implied_risk_tolerance, risk_premium)

sys.path.insert(0, str(Path(__file__).parents[1] / "examples"))
from utility_choose_a_job import INCOME, jobs  # noqa: E402

COIN = {100: 0.5, 0: 0.5}


# ---- risk ---------------------------------------------------------------

def test_certainty_equivalent_by_hand():
    u = ExponentialUtility(50)
    ce = certainty_equivalent(COIN, u)
    assert ce == pytest.approx(-50 * np.log((np.exp(-2) + 1) / 2))
    assert u.utility(ce) == pytest.approx(0.5 * u.utility(100) + 0.5 * u.utility(0))
    assert risk_premium(COIN, u) == pytest.approx(50 - ce)
    assert certainty_equivalent([0, 100], u) == pytest.approx(ce)
    assert Tree(Chance("Coin", {"H": (0.5, 100), "T": (0.5, 0)}), risk_tolerance=50).value == pytest.approx(ce)


@pytest.mark.parametrize("aversion", [0, 0.5, 1, 3])
def test_power_utility(aversion):
    u = PowerUtility(aversion)
    ce = certainty_equivalent({100: 0.5, 25: 0.5}, u)
    assert u.utility(ce) == pytest.approx((u.utility(100) + u.utility(25)) / 2)
    assert certainty_equivalent({1000: 0.5, 250: 0.5}, u) == pytest.approx(10 * ce)
    if aversion == 1:
        assert ce == pytest.approx(50)
    with pytest.raises(ValueError, match="positive amounts"):
        certainty_equivalent(COIN, u)


@pytest.mark.parametrize("d", [Normal(15, 3), Uniform(-13, 50), Exponential(20), Gamma(3, 5), Gamma(0.5, 5),
                               Binomial(10, 0.3), Poisson(4), Geometric(0.2)], ids=repr)
def test_exact_formulas_match_the_grid(d):
    u = ExponentialUtility(15)
    grid = np.asarray(d.quantile((np.arange(400_000) + 0.5) / 400_000))
    assert certainty_equivalent(d, u) == pytest.approx(certainty_equivalent(grid, u), rel=2e-3)
    assert certainty_equivalent(d, ExponentialUtility(1e7)) == pytest.approx(d.mean, rel=1e-4)
    # as a cost, risk aversion makes it worse than its mean
    cost = Prospects({"d": d}, maximize=False).certainty_equivalents(60)["d"]
    assert cost > d.mean
    assert cost == pytest.approx(60 * np.log(np.mean(np.exp(grid / 60))), rel=2e-3)


def test_normal_formula():  # mean - variance / (2 * tolerance)
    assert certainty_equivalent(Normal(15, 10**0.5), ExponentialUtility(15)) == pytest.approx(15 - 10 / 30)


def test_a_cost_without_finite_equivalent():
    assert Prospects({"d": Exponential(20)}, maximize=False).certainty_equivalents(15)["d"] == np.inf


def test_huge_amounts_do_not_overflow():
    assert certainty_equivalent({1e6: 0.5, -1e6: 0.5}, ExponentialUtility(1)) == pytest.approx(-1e6 + np.log(2))
    assert certainty_equivalent(Uniform(-1e6, 1e6), ExponentialUtility(1)) == pytest.approx(-1e6 + np.log(2e6))


@pytest.mark.parametrize("tolerance", [5, 60, 4000])
def test_implied_risk_tolerance_inverts_the_certainty_equivalent(tolerance):
    ce = certainty_equivalent(COIN, ExponentialUtility(tolerance))
    assert implied_risk_tolerance(COIN, ce) == pytest.approx(tolerance, rel=1e-4)


@pytest.mark.parametrize("sure", [0, 50, 70])
def test_answers_that_are_not_risk_averse(sure):
    with pytest.raises(ValueError, match="risk-averse answer"):
        implied_risk_tolerance(COIN, sure)


def test_dominance():
    assert dominance({10: 0.5, 20: 0.5}, {5: 0.5, 20: 0.5}) == 1
    assert dominance({5: 0.5, 20: 0.5}, {10: 0.5, 20: 0.5}) is None
    assert dominance({50: 1}, COIN) == 2  # same mean, no risk
    assert dominance(COIN, {50: 1}) is None
    assert dominance({45: 1}, COIN) is None  # less risk but a lower mean
    assert dominance(COIN, COIN) is None
    assert dominance({10: 0.5, 20: 0.5}, {15: 0.5, 20: 0.5}, maximize=False) == 1
    assert dominance({50: 1}, COIN, maximize=False) == 2


def test_second_order_dominance_agrees_with_every_risk_averse_person():
    rng = np.random.default_rng(0)
    seen = 0
    for _ in range(300):
        a, b = rng.integers(0, 12, 4), rng.integers(0, 12, 4)
        if dominance(a, b):
            seen += 1
            for t in (0.5, 3, 20, 500):
                u = ExponentialUtility(t)
                assert certainty_equivalent(a, u) >= certainty_equivalent(b, u) - 1e-6
    assert seen > 30


def test_prospects_from_a_simulation():
    sim = simulate(lambda a, b: {"A": a, "B": b}, {"a": Normal(10, 1), "b": Normal(11, 8)}, 50_000)
    p = Prospects(sim.outputs)
    assert next(iter(p.expected_values())) == "B"
    assert next(iter(p.certainty_equivalents(5))) == "A"
    costs = Prospects(sim.outputs, maximize=False).certainty_equivalents(20)
    assert list(costs) == ["A", "B"] and costs["B"] > 11


def test_expected_value_accepts_every_kind_of_outcome():
    assert expected_value(COIN) == expected_value([0, 100]) == expected_value(Uniform(0, 100)) == 50
    for bad in ({1: 0.5}, [], [float("nan")], {}):
        with pytest.raises(ValueError):
            expected_value(bad)


@pytest.mark.parametrize("d", [Triangular(0, 10, 40), PERT(0, 10, 40), Lognormal(20, 10)], ids=repr)
def test_distributions_without_a_formula(d):
    ce = certainty_equivalent(d, ExponentialUtility(30))
    assert 0 < ce < d.mean


# ---- several attributes -------------------------------------------------

def flat():
    m = Maut("Flat", {"Centre": {"Rent": 900, "Light": 3}, "Suburb": {"Rent": 600, "Light": 5}}, ["Rent", "Light"])
    m.scale("Rent", worst=1000, best=500)
    m.scale("Light", curve={1: 0, 3: 0.8, 5: 1})
    m.swing("Flat", {"Rent": 100, "Light": 60})
    return m


def test_maut_by_hand():
    m = flat()
    assert m.weights == pytest.approx({"Rent": 0.625, "Light": 0.375})
    assert m.single_utilities()["Centre"] == pytest.approx({"Rent": 0.2, "Light": 0.8})
    assert m.utilities() == pytest.approx({"Suburb": 0.625 * 0.8 + 0.375, "Centre": 0.625 * 0.2 + 0.375 * 0.8})
    assert list(m.utilities()) == ["Suburb", "Centre"]


def test_weights_multiply_down_the_tree():
    w = jobs().weights
    assert w["Growth"] == pytest.approx(100 / 170 * 80 / 180)
    assert sum(w.values()) == pytest.approx(1)


def test_winners_match_changing_the_weight():
    for criterion in ("Career", "Growth", "Commute"):
        ranges = jobs().winners(criterion)
        assert ranges[0]["from"] == 0 and ranges[-1]["to"] == 1
        for r in ranges:
            m = jobs()
            node = m.parent[criterion]
            share, w = {c: m.local[c] for c in m.children[node]}, (r["from"] + r["to"]) / 2
            rest = 1 - share[criterion]
            m.swing(node, {c: w if c == criterion else s * (1 - w) / rest for c, s in share.items()})
            assert next(iter(m.utilities())) == r["best"]


@pytest.mark.parametrize("change, message", [
    (lambda m: m.scale("Rent", worst=800, best=500), "outside the scale"),
    (lambda m: m.scale("Rent", worst=5, best=5), "two different"),
    (lambda m: m.scale("Light", curve={1: 0, 5: 1.2}), "between 0 and 1"),
    (lambda m: m.swing("Flat", {"Rent": 1}), "points must cover"),
    (lambda m: m.swing("Flat", {"Rent": 0, "Light": 0}), "at least one above zero"),
])
def test_bad_scales_and_weights(change, message):
    with pytest.raises(ValueError, match=message):
        change(flat())


def test_unfinished_and_malformed_models():
    a = {"x": {"P": 1, "Q": 2}, "y": {"P": 3, "Q": 4}}
    with pytest.raises(ValueError, match=r"missing scale for \['P', 'Q'\]; missing swing weights under \['G'\]"):
        Maut("G", a, ["P", "Q"]).utilities()
    with pytest.raises(ValueError, match="must have a value"):
        Maut("G", a, ["P"])
    with pytest.raises(ValueError, match="repeated"):
        Maut("G", a, {"P": {}, "Q": {"P": {}}})


def test_a_group_with_one_criterion_needs_no_weights():
    m = Maut("G", {"x": {"P": 0}, "y": {"P": 1}}, {"Only": {"P": {}}})
    m.scale("P", 0, 1)
    assert m.utilities() == {"y": 1, "x": 0}


@pytest.mark.parametrize("lang", ["en", "es"])
@pytest.mark.parametrize("page", [lambda p, **k: INCOME.report(p, 25, **k), lambda p, **k: jobs().report(p, **k)])
def test_reports(tmp_path, lang, page):
    html = page(tmp_path / "u.html", title="</script>", lang=lang).read_text(encoding="utf-8")
    assert not re.search(r"(src|href)=", html)
    data = json.loads(re.search(r'<script type="application/json" id="data">(.*?)</script>', html, re.S)[1])
    assert data["title"] == "</script>"
    assert len(data["alternatives"]) == 3
