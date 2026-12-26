import json
import re
import sys
from pathlib import Path

import numpy as np
import pytest

from riskchoice.simulation import (PERT, Binomial, Discrete, Exponential, Gamma, Geometric, Lognormal, Normal, Poisson,
                                   Triangular, Uniform, serial, simulate)

sys.path.insert(0, str(Path(__file__).parents[1] / "examples"))
from simulation_solar_or_grid import run  # noqa: E402

stats = pytest.importorskip("scipy.stats")

SAME = [
    (Normal(10, 3), stats.norm(10, 3)), (Uniform(-2, 5), stats.uniform(-2, 7)),
    (Triangular(1, 2, 7), stats.triang(1 / 6, 1, 6)), (Triangular(1, 1, 7), stats.triang(0, 1, 6)),
    (PERT(0, 3, 10), stats.beta(2.2, 3.8, 0, 10)), (Exponential(4), stats.expon(scale=4)),
    (Gamma(0.4, 3), stats.gamma(0.4, scale=3)), (Gamma(5, 2), stats.gamma(5, scale=2)),
    (Gamma(900, 2), stats.gamma(900, scale=2)), (Binomial(12, 0.3), stats.binom(12, 0.3)),
    (Poisson(3.5), stats.poisson(3.5)), (Geometric(0.2), stats.geom(0.2)),
]


@pytest.mark.parametrize("ours, theirs", SAME, ids=lambda d: repr(d)[:22])
def test_quantiles_match_scipy(ours, theirs):
    u = np.array([0.001, 0.0333, 0.25, 0.51, 0.7777, 0.95, 0.999])
    np.testing.assert_allclose(ours.quantile(u), theirs.ppf(u), rtol=2e-3, atol=1e-6)
    assert ours.mean == pytest.approx(theirs.mean())


def test_lognormal_uses_the_mean_and_sd_of_the_values():
    x = Lognormal(50, 20).quantile((np.arange(200_000) + 0.5) / 200_000)
    assert x.mean() == pytest.approx(50, rel=1e-3)
    assert x.std() == pytest.approx(20, rel=5e-3)


def test_discrete():
    d = Discrete({10: 0.3, 0: 0.7})
    assert d.mean == pytest.approx(3)
    np.testing.assert_array_equal(d.quantile(np.array([0.1, 0.69, 0.71, 1])), [0, 0, 10, 10])


@pytest.mark.parametrize("bad", [lambda: Normal(0, 0), lambda: Uniform(2, 1), lambda: Triangular(0, 5, 4),
                                 lambda: Discrete({1: 0.5}), lambda: Binomial(3, 1.2), lambda: Normal(0, float("nan")),
                                 lambda: PERT(1, 1, 1), lambda: Lognormal(-1, 1), lambda: Geometric(0)])
def test_bad_parameters_are_rejected(bad):
    with pytest.raises(ValueError):
        bad()


@pytest.fixture(scope="module")
def total():
    return simulate(lambda a, b: a + 2 * b, {"a": Normal(10, 3), "b": Normal(5, 2)}, 100_000)


def test_sum_of_normals(total):  # normal with mean 20 and sd 5
    s = total.summary()
    assert s["mean"] == pytest.approx(20, abs=0.08)
    assert s["sd"] == pytest.approx(5, rel=0.01)
    assert s["skewness"] == pytest.approx(0, abs=0.04)
    assert s["kurtosis"] == pytest.approx(3, abs=0.08)
    assert total.probability_above(25) == pytest.approx(0.1587, abs=0.005)
    assert total.probability_below(25) == pytest.approx(0.8413, abs=0.005)
    assert total.percentile(90) == pytest.approx(26.41, abs=0.08)
    np.testing.assert_allclose(total.outcome_interval(0.95), [10.2, 29.8], atol=0.15)


def test_contribution_to_variance(total):  # exact shares are 9 / 25 and 16 / 25
    c = total.contribution()
    assert list(c) == ["b", "a"]
    assert c["b"] == pytest.approx(0.64, abs=0.01)
    down = simulate(lambda a, b: a - 2 * b, {"a": Normal(10, 3), "b": Normal(5, 2)}, 50_000).contribution()
    assert down["b"] == pytest.approx(-0.64, abs=0.015)


def test_mean_interval_covers_the_mean_as_often_as_it_says():
    hits = 0
    for seed in range(400):
        lo, hi = simulate(lambda a: a, {"a": Uniform(0, 1)}, 200, seed=seed).mean_interval(0.9)
        hits += lo <= 0.5 <= hi
    assert hits / 400 == pytest.approx(0.9, abs=0.045)


def test_correlations_are_rank_correlations():
    sim = simulate(lambda a, b, c: a, {"a": Exponential(3), "b": Uniform(0, 1), "c": Normal(0, 1)}, 100_000,
                   correlations={("a", "b"): 0.6, ("b", "c"): -0.3})
    r = stats.spearmanr(np.column_stack(list(sim.inputs.values()))).statistic
    assert r[0, 1] == pytest.approx(0.6, abs=0.01)
    assert r[1, 2] == pytest.approx(-0.3, abs=0.01)
    assert r[0, 2] == pytest.approx(0, abs=0.01)
    assert sim.inputs["a"].mean() == pytest.approx(3, abs=0.05)  # the distributions do not change


def test_serial():
    assert serial(["p1", "p2", "p3"], 0.5) == {("p1", "p2"): 0.5, ("p1", "p3"): 0.25, ("p2", "p3"): 0.5}


def test_impossible_correlations():
    x = {k: Normal(0, 1) for k in "abc"}
    with pytest.raises(ValueError, match="contradict"):
        simulate(lambda a, b, c: a, x, correlations={("a", "b"): 0.9, ("b", "c"): 0.9, ("a", "c"): -0.9})
    with pytest.raises(KeyError):
        simulate(lambda a, b, c: a, x, correlations={("a", "z"): 0.9})
    with pytest.raises(ValueError, match="two different correlations"):
        simulate(lambda a, b, c: a, x, correlations={("a", "b"): 0.9, ("b", "a"): 0.2})


def test_same_seed_same_draws_and_one_by_one_models():
    x = {"a": Normal(0, 1), "b": Uniform(0, 2)}
    fast = simulate(lambda a, b: {"m": np.maximum(a, b)}, x, 500)
    slow = simulate(lambda a, b: {"m": a if a > b else b}, x, 500, vectorized=False)
    np.testing.assert_array_equal(fast.outputs["m"], slow.outputs["m"])


def test_probability_best_and_ties():
    sim = simulate(lambda a: {"x": a, "y": -a, "z": a}, {"a": Normal(0, 1)}, 50_000)
    best = sim.probability_best()
    assert best == pytest.approx({"x": 0.25, "y": 0.5, "z": 0.25}, abs=0.01)
    assert sum(best.values()) == pytest.approx(1)


def test_bad_models_are_explained():
    x = {"a": Normal(0, 1)}
    with pytest.raises(ValueError, match="one value per trial"):
        simulate(lambda a: a[:5], x)
    with pytest.raises(ValueError, match="not a finite number"), np.errstate(all="ignore"):
        simulate(lambda a: np.log(a), x)
    with pytest.raises(ValueError, match="choose an output"):
        simulate(lambda a: {"p": a, "q": a}, x).summary()
    with pytest.raises(TypeError, match="must be a distribution"):
        simulate(lambda a: a, {"a": 3})


@pytest.mark.parametrize("family, name", [(Normal(100, 8), "Normal"), (Uniform(2, 9), "Uniform"),
                                          (Triangular(0, 2, 10), "Triangular"), (Lognormal(10, 9), "Lognormal")])
def test_fit_keeps_the_true_distribution(family, name):
    fits = {r["distribution"]: r for r in simulate(lambda a: a, {"a": family}, 5000, seed=3).fit()}
    assert fits[name]["p_value"] > 0.01
    assert fits["Logistic"]["p_value"] < 0.01


def test_fit_does_not_reject_the_truth_too_often():
    p = [next(r for r in simulate(lambda a: a, {"a": Normal(5, 1)}, 1000, seed=s).fit() if r["distribution"] == "Normal")
         ["p_value"] for s in range(60)]
    assert np.mean(np.array(p) < 0.05) < 0.15


def test_constant_output(tmp_path):
    sim = simulate(lambda a: {"fixed": 3, "a": a}, {"a": Normal(0, 1)}, 100)
    assert sim.summary("fixed")["sd"] == 0
    assert sim.contribution("fixed") == {"a": 0}
    assert "NaN" not in sim.report(tmp_path / "c.html").read_text(encoding="utf-8")


@pytest.mark.parametrize("lang", ["en", "es"])
def test_report(tmp_path, lang):
    html = run(2000).report(tmp_path / "s.html", title="</script>", lang=lang, fit=True).read_text(encoding="utf-8")
    assert not re.search(r"(src|href)=", html)
    data = json.loads(re.search(r'<script type="application/json" id="data">(.*?)</script>', html, re.S)[1])
    assert [o["name"] for o in data["outputs"]] == ["Grid", "Solar", "Generator"]
    assert len(data["outputs"][0]["values"]) == 2000
    assert data["outputs"][0]["fit"]
