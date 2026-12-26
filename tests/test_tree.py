import json
import re
import sys
from itertools import product
from pathlib import Path

import numpy as np
import pytest

from riskchoice.tree import Chance, Decision, Tree, revise, sweep, tornado

sys.path.insert(0, str(Path(__file__).parents[1] / "examples"))
from tree_product_launch import BASE, build  # noqa: E402

CENTRE = {name: r[1] for name, r in BASE.items()}


def umbrella(rain=0.4, **kw):
    weather = lambda dry, wet: Chance("Weather", {"Dry": (1 - rain, dry), "Rain": (rain, wet)})  # noqa: E731
    return Tree(Decision("Umbrella?", {"Take": (-10, weather(80, 70)), "Leave": weather(100, 0)}), **kw)


# ---- roll-back ----------------------------------------------------------

def test_hand_computed_umbrella():
    t = umbrella()  # Take: 0.6 * 70 + 0.4 * 60 = 66. Leave: 60.
    assert t.options == pytest.approx({"Take": 66, "Leave": 60})
    assert t.value == pytest.approx(66)
    assert t.policy() == [{"given": [], "decision": "Umbrella?", "choice": "Take",
                           "value": pytest.approx(66), "probability": 1.0}]


def test_costs_are_minimised():
    t = Tree(Decision("Buy", {"A": Chance("Price", {"Low": (0.5, 10), "High": (0.5, 30)}), "B": 22}), maximize=False)
    assert t.value == pytest.approx(20)
    assert list(t.options) == ["A", "B"]


def random_tree(rng, depth=0):
    if depth == 3 or (depth and rng.random() < 0.25):
        return float(rng.normal(0, 100))
    kids = [random_tree(rng, depth + 1) for _ in range(rng.integers(2, 4))]
    cash = [float(rng.normal(0, 20)) for _ in kids]
    if rng.random() < 0.5:
        return Decision("D", {str(i): (c, k) for i, (c, k) in enumerate(zip(cash, kids))})
    return Chance("C", {str(i): (float(p), c, k) for i, (p, c, k) in
                        enumerate(zip(rng.dirichlet(np.ones(len(kids))), cash, kids))})


@pytest.mark.parametrize("seed", range(20))
@pytest.mark.parametrize("risk_tolerance", [None, 80.0])
def test_roll_back_matches_trying_every_policy(seed, risk_tolerance):
    root = random_tree(np.random.default_rng(seed))
    t = Tree(root, risk_tolerance=risk_tolerance)
    decisions = [k for k, n in enumerate(t.nodes) if n.kind == "decision"]
    best = -np.inf
    for combo in product(*(t.nodes[k].children for k in decisions)):
        choice, ends = dict(zip(decisions, combo)), []

        def walk(k, p):
            n = t.nodes[k]
            if n.kind == "end":
                ends.append((p, n.total))
            elif n.kind == "decision":
                walk(choice[k], p)
            else:
                for c in n.children:
                    walk(c, p * t.nodes[c].probability)

        walk(0, 1.0)
        p, v = np.array(ends).T
        worth = p @ v if risk_tolerance is None else -risk_tolerance * np.log(p @ np.exp(-v / risk_tolerance))
        best = max(best, worth)
    assert t.value == pytest.approx(best)
    assert t.risk_profile().mean == pytest.approx(t.expected_value)


# ---- risk ---------------------------------------------------------------

def test_risk_profile_merges_equal_outcomes():
    t = Tree(Chance("X", {"a": (0.2, -5), "b": (0.3, 7), "c": (0.5, 7)}))
    r = t.risk_profile()
    np.testing.assert_allclose(r.values, [-5, 7])
    np.testing.assert_allclose(r.probabilities, [0.2, 0.8])
    assert r.mean == pytest.approx(4.6)
    assert r.std == pytest.approx(4.8)
    assert r.probability_below(0) == pytest.approx(0.2)
    assert r.probability_below(-5) == 0
    assert r.probability_above(0) == pytest.approx(0.8)


def test_risk_profile_of_a_rejected_option():
    r = umbrella().risk_profile("Leave")
    np.testing.assert_allclose(r.values, [0, 100])
    assert r.mean == pytest.approx(60)


def test_risk_aversion_changes_the_choice():
    root = Decision("D", {"Safe": 45, "Bet": Chance("Coin", {"Heads": (0.5, 100), "Tails": (0.5, 0)})})
    assert next(iter(Tree(root).options)) == "Bet"
    averse = Tree(root, risk_tolerance=50)
    assert averse.options["Bet"] == pytest.approx(-50 * np.log(0.5 * np.exp(-2) + 0.5))
    assert next(iter(averse.options)) == "Safe"


def test_large_risk_tolerance_approaches_expected_value_and_amounts_do_not_overflow():
    assert umbrella(risk_tolerance=1e7).value == pytest.approx(umbrella().value, abs=1e-3)
    t = Tree(Chance("X", {"a": (0.5, 1e6), "b": (0.5, -1e6)}), risk_tolerance=1)
    assert t.value == pytest.approx(-1e6 + np.log(2))


def test_risk_averse_costs_mirror_gains():
    gain = Tree(Chance("X", {"a": (0.3, -10), "b": (0.7, -40)}), risk_tolerance=20)
    cost = Tree(Chance("X", {"a": (0.3, 10), "b": (0.7, 40)}), risk_tolerance=20, maximize=False)
    assert cost.value == pytest.approx(-gain.value)


# ---- information --------------------------------------------------------

def test_perfect_information():
    # Knowing the weather: leave it when dry (100), take it in rain (60) -> 84 against 66.
    assert umbrella().value_of_perfect_information("Weather") == pytest.approx(18)


def test_perfect_information_is_worth_nothing_when_it_cannot_change_the_choice():
    t = Tree(Decision("D", {"A": Chance("X", {"u": (0.5, 10), "d": (0.5, 8)}), "B": 1}))
    assert t.value_of_perfect_information("X") == pytest.approx(0)


def test_perfect_information_lowers_costs():
    x = lambda u, d: Chance("X", {"u": (0.5, u), "d": (0.5, d)})  # noqa: E731
    t = Tree(Decision("D", {"A": x(10, 30), "B": x(30, 12)}), maximize=False)
    assert t.value_of_perfect_information("X") == pytest.approx(20 - 11)


def test_perfect_information_rejects_events_whose_odds_change():
    with pytest.raises(ValueError, match="change across the tree"):
        build(**CENTRE).value_of_perfect_information("Market")
    with pytest.raises(KeyError):
        umbrella().value_of_perfect_information("Snow")


def test_revise_is_bayes_theorem():
    signals, post = revise({"S": 0.45, "W": 0.55}, {"S": {"G": 0.85, "B": 0.15}, "W": {"G": 0.25, "B": 0.75}})
    assert signals["G"] == pytest.approx(0.52)
    assert post["G"]["S"] == pytest.approx(0.3825 / 0.52)
    assert sum(signals[s] * post[s]["S"] for s in signals) == pytest.approx(0.45)


# ---- sensitivity --------------------------------------------------------

def test_tornado_is_sorted_and_reports_changed_choices():
    rows = tornado(build, BASE)
    swings = [abs(r["value_high"] - r["value_low"]) for r in rows]
    assert swings == sorted(swings, reverse=True)
    for r in rows:
        assert r["value_low"] == pytest.approx(build(**{**CENTRE, r["input"]: r["low"]}).value)
    with pytest.raises(ValueError, match="low <= base <= high"):
        tornado(umbrella, {"rain": (0.5, 0.4, 0.6)})


def test_sweep_finds_the_switch():
    # Take is worth 70 - 10 r and Leave 100 - 100 r: they cross at r = 1/3.
    rows = sweep(umbrella, {"rain": 0.4}, "rain", [0.33, 0.34])
    assert [r["best"] for r in rows] == ["Leave", "Take"]


# ---- input checks and report --------------------------------------------

@pytest.mark.parametrize("root, message", [
    (Chance("X", {"a": (0.5, 1), "b": (0.4, 1)}), "add up to 0.9"),
    (Chance("X", {"a": (1.5, 1), "b": (-0.5, 1)}), "between 0 and 1"),
    (Chance("X", {"a": 3}), "expected \\(probability"),
    (Decision("D", {}), "no branches"),
    (Decision("D", {"a": float("nan")}), "finite"),
])
def test_bad_trees_are_rejected(root, message):
    with pytest.raises(ValueError, match=message):
        Tree(root)


@pytest.mark.parametrize("lang", ["en", "es"])
def test_report(tmp_path, lang):
    t = Tree(Decision("</script>__CSS__", {"A": 1, "B": 2}))
    html = t.report(tmp_path / "t.html", lang=lang, tornado=tornado(build, BASE)).read_text(encoding="utf-8")
    assert not re.search(r"(src|href)=", html)
    data = json.loads(re.search(r'<script type="application/json" id="data">(.*?)</script>', html, re.S)[1])
    assert data["title"] == "</script>__CSS__"
    assert len(data["tornado"]) == 5
