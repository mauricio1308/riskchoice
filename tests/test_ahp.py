import json
import re
import sys
from pathlib import Path

import numpy as np
import pytest

from riskchoice.ahp import BenefitRisk, Model, consistency_ratio, matrix_from_judgments, priorities, repair_suggestions
from riskchoice.__main__ import main

sys.path.insert(0, str(Path(__file__).parents[1] / "examples"))
from ahp_library_site import build  # noqa: E402


@pytest.fixture(scope="module")
def library():
    return build()


def two_people():
    m = Model("G", ["A", "B"], ["X", "Y"])
    for who, x_over_y in (("p", 4), ("q", 1)):
        m.compare(who, "G", {("X", "Y"): x_over_y})
        m.compare(who, "X", {("A", "B"): 3})
        m.compare(who, "Y", {("A", "B"): 1 / 3})
    return m


# ---- published results --------------------------------------------------

def test_saaty_2008_drinks():
    """Saaty (2008), Int. J. Services Sciences 1(1), 83-98, table 2."""
    a = matrix_from_judgments(
        [9, 5, 2, 1, 1, 1 / 2, 1 / 3, 1 / 9, 1 / 9, 1 / 9, 1 / 9, 1 / 3, 1 / 4, 1 / 3, 1 / 9,
         1 / 2, 1, 1 / 3, 2, 1 / 2, 1 / 3], 7)
    np.testing.assert_allclose(
        priorities(a), [0.177, 0.019, 0.042, 0.116, 0.190, 0.129, 0.327], atol=6e-4)
    assert consistency_ratio(a) == pytest.approx(0.022, abs=6e-4)


# ---- mathematical properties --------------------------------------------

def test_consistent_matrix_is_recovered():
    w = np.array([0.4, 0.3, 0.2, 0.1])
    a = w[:, None] / w
    np.testing.assert_allclose(priorities(a), w)
    assert consistency_ratio(a) == pytest.approx(0, abs=1e-9)


def test_priorities_match_eigendecomposition():
    rng = np.random.default_rng(1)
    a = matrix_from_judgments(np.exp(rng.uniform(-np.log(9), np.log(9), (200, 10))), 5)
    values, vectors = np.linalg.eig(a)
    best = values.real.argmax(-1)
    v = np.abs(vectors[np.arange(200), :, best].real)
    np.testing.assert_allclose(priorities(a), v / v.sum(-1, keepdims=True), atol=1e-9)


def test_repair_finds_the_planted_error():
    w = np.array([0.4, 0.3, 0.2, 0.1])
    a = w[:, None] / w
    a[0, 3], a[3, 0] = 1 / 4, 4
    top = repair_suggestions(a)[0]
    assert (top["i"], top["j"]) == (0, 3)
    assert top["implied"] == pytest.approx(4)
    assert top["cr_after"] == pytest.approx(0, abs=1e-9)


def test_group_uses_weighted_geometric_mean():
    m = two_people()
    assert m.judgments("G")[0] == pytest.approx(2)
    m.add_participant("p", weight=3)
    assert m.judgments("G")[0] == pytest.approx(4 ** 0.75)


def test_hand_computed_scores():
    # X weighs 2/3, Y 1/3; A gets 3/4 under X and 1/4 under Y.
    np.testing.assert_allclose(two_people().evaluate().scores, [7 / 12, 5 / 12])
    np.testing.assert_allclose(two_people().evaluate("p").scores, [0.65, 0.35])


def test_ideal_and_distributive_synthesis():
    # Equal weights; A is 3 times B under X and equal under Y.
    # Distributive: (3/4 + 1/2) / 2. Ideal: 1 against (1/3 + 1) / 2, rescaled.
    for mode, expected in (("distributive", [0.625, 0.375]), ("ideal", [0.6, 0.4])):
        m = Model("G", ["A", "B"], ["X", "Y"], synthesis=mode)
        for node, v in (("G", {("X", "Y"): 1}), ("X", {("A", "B"): 3}), ("Y", {("A", "B"): 1})):
            m.compare("p", node, v)
        np.testing.assert_allclose(m.evaluate().scores, expected)
        assert Model.from_dict(m.to_dict()).synthesis == mode


def test_judgment_direction_does_not_matter():
    a, b = Model("G", ["A", "B"], ["X"]), Model("G", ["A", "B"], ["X"])
    a.compare("p", "X", {("A", "B"): (2, 3, 5)})
    b.compare("p", "X", {("B", "A"): (1 / 5, 1 / 3, 1 / 2)})
    np.testing.assert_allclose(a._judgments["p"]["X"], b._judgments["p"]["X"])


# ---- diagnostics --------------------------------------------------------

def test_tipping_point_matches_the_exact_answer():
    # The winner changes when X and Y weigh the same, i.e. at a judgment of 1.
    tip = next(t for t in two_people().tipping_points() if t["node"] == "G")
    assert tip["tipping"] == pytest.approx(1, abs=1e-6)
    assert tip["factor"] == pytest.approx(2, abs=1e-6)
    assert tip["new_winner"] == "B"


def test_tipping_points_really_flip_the_winner(library):
    base = library.evaluate()
    tips = library.tipping_points()
    assert tips
    for t in tips:
        k = library.pairs(t["node"]).index(t["pair"])
        for push, flips in ((0.999, False), (1.001, True)):
            u = library.judgments(t["node"])
            u[k] *= (t["tipping"] / t["current"]) ** push
            local = {**base.local, t["node"]: priorities(matrix_from_judgments(u, len(library.items(t["node"]))))}
            winner = library.alternatives[int(np.argmax(library._synthesize(local)))]
            assert (winner != base.winner) is flips


def test_disagreement_ratio():
    top = two_people().disagreements()[0]
    assert top["node"] == "G" and top["ratio"] == pytest.approx(4)


def test_weight_sensitivity(library):
    base = library.evaluate()
    w = base.local["Library site (synthetic example)"][1]
    _, s = library.weight_sensitivity("Cost", [0, w, 1])
    np.testing.assert_allclose(s[1], base.scores)
    np.testing.assert_allclose(s[2], base.local["Cost"])
    np.testing.assert_allclose(s.sum(axis=1), 1)


def test_exact_judgments_give_a_certain_ranking(library):
    u = library.simulate(samples=50)
    np.testing.assert_allclose(u.scores, np.tile(library.evaluate().scores, (50, 1)))


def test_simulation_is_a_probability_and_reproducible(library):
    u = library.simulate(samples=2000, factor=1.5)
    np.testing.assert_allclose(u.rank_probability.sum(0), 1)
    np.testing.assert_allclose(u.rank_probability.sum(1), 1)
    np.testing.assert_array_equal(u.scores, library.simulate(samples=2000, factor=1.5).scores)
    assert (u.interval()[:, 0] <= u.interval()[:, 1]).all()


def test_simulated_win_probability_matches_theory():
    # A wins when its log judgment, triangular on [-ln 2, ln 4] with mode ln 2, exceeds 0.
    m = Model("G", ["A", "B"], ["X"])
    m.compare("p", "X", {("A", "B"): (1 / 2, 2, 4)})
    lo, mode, hi = np.log([1 / 2, 2, 4])
    expected = 1 - lo ** 2 / ((hi - lo) * (mode - lo))
    assert m.simulate(samples=200_000).win_probability[0, 1] == pytest.approx(expected, abs=0.005)


# ---- input checks -------------------------------------------------------

@pytest.mark.parametrize("judgments, message", [
    ({}, "missing"),
    ({("A", "B"): 10}, "between"),
    ({("A", "B"): -1}, "expected"),
    ({("A", "B"): (3, 2, 1)}, "expected"),
    ({("A", "Z"): 2}, "not a comparison"),
    ({("A", "B"): 2, ("B", "A"): 2}, "twice"),
])
def test_bad_judgments_are_rejected(judgments, message):
    with pytest.raises(ValueError, match=message):
        Model("G", ["A", "B"], ["X"]).compare("p", "X", judgments)


def test_repeated_names_and_missing_nodes_are_rejected():
    with pytest.raises(ValueError, match="unique"):
        Model("G", ["A", "B"], {"X": {"Y": {}}, "Y": {}})
    with pytest.raises(ValueError, match="no judgments"):
        Model("G", ["A", "B"], ["X", "Y"]).evaluate()


# ---- files --------------------------------------------------------------

def test_round_trip(tmp_path, library):
    library.save(tmp_path / "m.json")
    again = Model.load(tmp_path / "m.json")
    np.testing.assert_allclose(again.evaluate().scores, library.evaluate().scores)
    assert again.to_dict() == library.to_dict()


def test_report_is_self_contained_and_escapes_names(tmp_path):
    m = Model("G", ["</script><b>A", "B"], ["X"])
    m.compare("p", "X", {("</script><b>A", "B"): 2})
    html = m.report(tmp_path / "r.html", samples=100).read_text(encoding="utf-8")
    assert "<b>A" not in html
    assert not re.search(r"(src|href)=", html)
    data = json.loads(re.search(r'<script type="application/json" id="data">(.*?)</script>', html, re.S)[1])
    assert data["alternatives"][0] == "</script><b>A"


def test_command_line(tmp_path, library):
    library.save(tmp_path / "m.json")
    main(["ahp", str(tmp_path / "m.json"), "-o", str(tmp_path / "r.html"), "--lang", "es", "--samples", "100"])
    assert 'lang="es"' in (tmp_path / "r.html").read_text(encoding="utf-8")


# ---- benefits against risks ---------------------------------------------

def test_benefit_risk_index_by_hand():
    m = BenefitRisk({"A": 4, "B": 2}, {"B": 1, "A": 4}, benefit_weight=0.6)
    np.testing.assert_allclose(m.index(), [0.6 - 0.4, 0.3 - 0.1])
    # A leads by w/2 and trails by 0.75 (1 - w), so they tie at w = 0.6.
    assert [r["best"] for r in m.winners()] == ["B", "A"]
    assert m.winners()[0]["to"] == pytest.approx(0.6)


def test_benefit_risk_accepts_models(tmp_path, library):
    costs = {"Old Station": 3.1, "Riverside": 2.4, "Market Square": 5.0, "North Campus": 1.9}
    m = BenefitRisk(library, costs, 1)
    np.testing.assert_allclose(m.index(), library.evaluate().scores / library.evaluate().scores.max())
    for r in m.winners():
        mid = m.index((r["from"] + r["to"]) / 2)
        assert m.alternatives[int(np.argmax(mid))] == r["best"]
    assert "Costs" in m.report(tmp_path / "m.html", labels=("Benefits", "Costs")).read_text(encoding="utf-8")


def test_benefit_risk_rejects_bad_input():
    with pytest.raises(ValueError, match="same alternatives"):
        BenefitRisk({"A": 1}, {"B": 1})
    with pytest.raises(ValueError, match="between 0 and 1"):
        BenefitRisk({"A": 1}, {"A": 1}, 70)
