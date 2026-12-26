import json
import re
import sys
from itertools import product
from pathlib import Path

import numpy as np
import pytest

from riskchoice.bayes import Network

sys.path.insert(0, str(Path(__file__).parents[1] / "examples"))
from bayes_machine_failure import build  # noqa: E402


def test_bayes_theorem_by_hand():
    net = Network()
    net.add("Ill", {"Yes": 0.01, "No": 0.99})
    net.add("Test", {"Yes": {"+": 0.9, "-": 0.1}, "No": {"+": 0.05, "-": 0.95}}, "Ill")
    assert net.probabilities("Test")["+"] == pytest.approx(0.0585)
    assert net.probabilities("Ill", {"Test": "+"})["Yes"] == pytest.approx(0.009 / 0.0585)
    assert net.probability_of({"Ill": "Yes", "Test": "-"}) == pytest.approx(0.001)
    assert net.probability_of({}) == pytest.approx(1)


def test_explaining_away():
    net = build()
    worn = net.probabilities("Wear", {"Bad parts": "Many"})["High"]
    assert net.probabilities("Wear", {"Bad parts": "Many", "Material": "Poor"})["High"] < worn
    assert net.probabilities("Wear", {"Material": "Poor"}) == pytest.approx(net.probabilities("Wear"))


def random_network(rng):
    net = Network()
    for i in range(7):
        parents = [f"v{j}" for j in range(i) if rng.random() < 0.4][:3]
        states = [f"s{k}" for k in range(rng.integers(2, 4))]
        rows = {c: dict(zip(states, rng.dirichlet(np.ones(len(states))).tolist()))
                for c in product(*(net.variables[p].states for p in parents))}
        net.add(f"v{i}", rows if parents else rows[()], parents)
    return net


@pytest.mark.parametrize("seed", range(20))
def test_inference_matches_the_full_joint_distribution(seed):
    rng = np.random.default_rng(seed)
    net = random_network(rng)
    names = list(net.variables)
    joint = {}
    for combo in product(*(net.variables[n].states for n in names)):
        x, p = dict(zip(names, combo)), 1.0
        for v in net.variables.values():
            p *= v.table[tuple(net.variables[n].states.index(x[n]) for n in (*v.parents, v.name))]
        joint[combo] = p
    known = rng.choice(names, 2, replace=False)
    evidence = {str(n): str(rng.choice(net.variables[n].states)) for n in known}
    keep = {c: p for c, p in joint.items() if all(c[names.index(n)] == s for n, s in evidence.items())}
    total = sum(keep.values())
    assert net.probability_of(evidence) == pytest.approx(total)
    for i, n in enumerate(names):
        expected = {s: sum(p for c, p in keep.items() if c[i] == s) / total for s in net.variables[n].states}
        assert net.probabilities(n, evidence) == pytest.approx(expected)


def test_sensitivity():
    rows = build().sensitivity("Bad parts", "Many")
    assert [r["high"] - r["low"] for r in rows] == sorted((r["high"] - r["low"] for r in rows), reverse=True)
    assert rows[0]["variable"] == "Wear"
    assert rows[0]["by_state"]["High"] == pytest.approx(build().probabilities("Bad parts", {"Wear": "High"})["Many"])
    left = {r["variable"] for r in build().sensitivity("Bad parts", "Many", {"Wear": "High"})}
    assert "Wear" not in left and "Bad parts" not in left


def test_impossible_evidence():
    net = Network()
    net.add("A", {"x": 1, "y": 0})
    net.add("B", {"x": {"u": 1, "v": 0}, "y": {"u": 0.5, "v": 0.5}}, "A")
    for target in "AB":
        with pytest.raises(ValueError, match="impossible"):
            net.probabilities(target, {"B": "v"})
    assert net.sensitivity("B", "u")[0]["by_state"] == {"x": 1}


@pytest.mark.parametrize("args, message", [
    (("B", {"x": {"u": 0.5, "v": 0.5}}, "A"), "missing"),
    (("B", {"x": {"u": 0.5, "v": 0.4}, "y": {"u": 0.5, "v": 0.5}}, "A"), "add up to 1"),
    (("B", {"x": {"u": 0.5, "v": 0.5}, "y": {"u": 0.5, "w": 0.5}}, "A"), "every row"),
    (("B", {"u": 0.5, "v": 0.5}, "Z"), "add its parent"), (("A", {"u": 0.5, "v": 0.5}), "already"),
    (("B", {"u": 1.0}), "at least two"),
])
def test_bad_tables_are_rejected(args, message):
    net = Network()
    net.add("A", {"x": 0.3, "y": 0.7})
    with pytest.raises(ValueError, match=message):
        net.add(*args)


def test_unknown_names():
    with pytest.raises(KeyError, match="choose from"):
        build().probabilities("Wear", {"Bad parts": "Some"})
    with pytest.raises(KeyError, match="not in the network"):
        build().probabilities("Weather")


HUGIN = """net { node_size = (80 40); }
node C { label = "Grass"; states = ("Wet" "Dry"); }
node A { label = ""; position = (1 2); states = ("Yes" "No"); }
node B { label = "Sprinkler (h)"; states = ("On" "Off" "Broken"); }
potential (C | A B) { data = ((( 0.9 0.1 ) % A=Yes B=On
  ( 0.8 0.2 ) ( 7e-1 0.3 )) (( 0.6 0.4 ) ( 0.0 1.0 ) ( 0.5 0.5 ))); }
potential (A) { data = ( 0.2 0.8 ); }
potential (B | A) { data = (( 0.1 0.8 0.1 ) ( 0.5 0.4 0.1 )); }
"""


def test_read_hugin(tmp_path):
    path = tmp_path / "n.net"
    path.write_text(HUGIN)
    net = Network.from_hugin(path)
    assert net.variables["Grass"].parents == ("A", "Sprinkler (h)")
    assert net.probabilities("Grass", {"A": "Yes", "Sprinkler (h)": "Broken"})["Wet"] == pytest.approx(0.7)
    assert net.probabilities("Grass", {"A": "No"})["Wet"] == pytest.approx(0.3 + 0 + 0.05)
    path.write_text(HUGIN.replace("node A", "utility U {}\nnode A"))
    with pytest.raises(ValueError, match="only discrete"):
        Network.from_hugin(path)


BIF = """network unknown { }
variable Grass { type discrete [ 2 ] { Wet, Quite dry }; }
variable Rain { type discrete [ 3 ] { 0-2, 2-4, >4 }; }
probability ( Grass | Rain ) {
  ( 0-2 ) 0.1, 0.9;
  ( >4 ) 1.0, 0.0;
  ( 2-4 ) 5e-1, 0.5;
}
probability ( Rain ) { table 0.7, 0.2, 0.1 ; }
"""


def test_read_bif(tmp_path):
    path = tmp_path / "n.bif"
    path.write_text(BIF)
    net = Network.from_bif(path)
    assert net.probabilities("Grass")["Wet"] == pytest.approx(0.07 + 0.1 + 0.1)
    assert net.probabilities("Rain", {"Grass": "Wet"})[">4"] == pytest.approx(0.1 / 0.27)
    path.write_text(BIF.replace("( >4 ) 1.0, 0.0;", ""))
    with pytest.raises(ValueError, match="missing"):
        Network.from_bif(path)


def test_tables_from_data():
    data = {"Wet": ["y", "y", "n", "n", "n"], "Rain": [1, 1, 1, 0, 0]}
    net = Network.from_data(data, {"Wet": "Rain", "Rain": []})
    assert net.probabilities("Rain") == pytest.approx({"0": 0.4, "1": 0.6})
    assert net.probabilities("Wet", {"Rain": "1"})["y"] == pytest.approx(2 / 3)
    smooth = Network.from_data(data, {"Wet": "Rain", "Rain": []}, prior=1)
    assert smooth.probabilities("Wet", {"Rain": "0"})["y"] == pytest.approx(1 / 4)
    assert smooth.probabilities("Rain")["1"] == pytest.approx(4 / 7)


def test_tables_from_many_cases_recover_the_network():
    net, rng, n = build(), np.random.default_rng(0), 200_000
    data = {}
    for v in net.variables.values():
        p = v.table[tuple(data[x] for x in v.parents)] if v.parents else np.broadcast_to(v.table, (n, len(v.states)))
        data[v.name] = (rng.random((n, 1)) > p.cumsum(axis=1)).sum(axis=1)
    named = {k: np.array(net.variables[k].states)[c] for k, c in data.items()}
    learned = Network.from_data(named, {v.name: v.parents for v in net.variables.values()})
    e = {"Bad parts": "Many"}
    assert learned.probabilities("Wear", e) == pytest.approx(net.probabilities("Wear", e), abs=0.01)


@pytest.mark.parametrize("data, parents, message", [
    ({"a": [1, 0], "b": [1, 0], "c": [1, 0]}, {"a": [], "b": [], "c": ["a", "b"]}, "use prior=1"),
    ({"a": [1, 0], "b": [1, 0]}, {"a": ["b"], "b": ["a"]}, "cycle"),
    ({"a": [1, 0], "b": [1, 0]}, {"a": ["b"]}, "missing from parents"),
    ({"a": [1, float("nan")]}, {"a": []}, "missing values"), ({"a": [1, 1]}, {"a": []}, "same value"),
    ({"a": [1, 0], "b": [1, 0, 1]}, {"a": [], "b": []}, "same number of cases"),
])
def test_bad_data_is_explained(data, parents, message):
    with pytest.raises(ValueError, match=message):
        Network.from_data(data, parents)


@pytest.mark.parametrize("lang", ["en", "es"])
def test_report(tmp_path, lang):
    html = build().report(tmp_path / "b.html", title="</script>", lang=lang).read_text(encoding="utf-8")
    assert not re.search(r"(src|href)=", html)
    data = json.loads(re.search(r'<script type="application/json" id="data">(.*?)</script>', html, re.S)[1])
    assert (data["target"], data["state"]) == ("Bad parts", "Many")
