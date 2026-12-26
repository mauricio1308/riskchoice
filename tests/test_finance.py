import json
import re
import sys
from pathlib import Path

import numpy as np
import pytest

from riskchoice.finance import Project, annual_equivalent, benefit_cost, irr, mirr, npv, payback

sys.path.insert(0, str(Path(__file__).parents[1] / "examples"))
from finance_coffee_shop import RATE, shop, simulate_npv  # noqa: E402


def test_indicators_by_hand():
    f = [-100, 60, 60]
    assert npv(0.1, f) == pytest.approx(-100 + 60 / 1.1 + 60 / 1.21)
    assert irr(f) == pytest.approx((60 + (3600 + 24000) ** 0.5) / 200 - 1)
    assert mirr(0.1, f) == pytest.approx((126 / 100) ** 0.5 - 1)
    assert mirr(0.1, f, reinvestment_rate=0) == pytest.approx(1.2**0.5 - 1)
    assert benefit_cost(0.1, f) == pytest.approx((60 / 1.1 + 60 / 1.21) / 100)
    assert annual_equivalent(0.1, f) * (1 / 1.1 + 1 / 1.21) == pytest.approx(npv(0.1, f))
    assert payback(f) == pytest.approx(1 + 40 / 60)
    assert payback(f, 0.1) == pytest.approx(1 + (100 - 60 / 1.1) / (60 / 1.21))
    assert npv(0, f) == 20
    assert annual_equivalent(0, f) == 10


def test_irr_zeroes_the_net_present_value():
    rng = np.random.default_rng(0)
    f = np.column_stack([-rng.uniform(50, 200, 500), rng.uniform(1, 80, (500, 6))])
    r = irr(f)
    assert np.isfinite(r).all()
    np.testing.assert_allclose(npv(r, f), 0, atol=1e-8)


def test_irr_that_does_not_exist_or_is_not_unique():
    assert np.isnan(irr([100, 50]))
    assert np.isnan(irr([-100, 230, -132]))  # both 10% and 20%
    assert npv(0.1, [-100, 230, -132]) == pytest.approx(0, abs=1e-9)
    assert np.isfinite(mirr(0.1, [-100, 230, -132]))
    assert irr([-100, 10, 10]) == pytest.approx(-0.6298, abs=1e-3)
    assert irr([-1e9, 1.05e9]) == pytest.approx(0.05)


def test_payback_edge_cases():
    assert np.isnan(payback([-100, 20, 30]))
    assert payback([10, 5]) == 0
    assert payback([-10, 20, -15, 10]) == pytest.approx(2.5)  # it goes below zero again


def test_indicators_work_trial_by_trial():
    f = np.array([[-100, 60, 60], [-50, 10, 90]])
    for fn in (lambda x: npv(0.1, x), irr, lambda x: mirr(0.1, x), payback, lambda x: annual_equivalent(0.1, x)):
        np.testing.assert_allclose(fn(f), [fn(f[0]), fn(f[1])])
    np.testing.assert_allclose(npv(np.array([0.1, 0.2]), f), [npv(0.1, f[0]), npv(0.2, f[1])])


@pytest.mark.parametrize("call, message", [
    (lambda: npv(-1, [1, 2]), "above -1"), (lambda: npv(0.1, [1]), "two finite"),
    (lambda: npv(0.1, [1, float("nan")]), "two finite"), (lambda: Project(10, [5, 5], [1]), "expected 2"),
    (lambda: Project(10, [5, 5], tax_rate=30), "between 0 and 1"), (lambda: Project([1, 2, 3, 4], [5, 5]), "years 0 to 2"),
    (lambda: Project(10, 5), "one amount per year"),
])
def test_bad_input_is_explained(call, message):
    with pytest.raises(ValueError, match=message):
        call()


def test_free_cash_flow_by_hand():
    p = Project([100, 20], {"A": [60, 90], "B": [10, 10]}, {"C": 15, "D": [5, 100]}, depreciation=30, tax_rate=0.25,
                working_capital=[8, -8], salvage=12)
    t = p.table()
    assert t["EBITDA"] == [0, 50, -15]
    assert t["EBIT"] == [0, 20, -45]
    assert t["Taxes"] == [0, 5, 0]  # no tax in a year with a loss
    assert t["Free cash flow"] == [-100, 50 - 5 - 8 - 20, -15 + 8 + 12]


def test_projects_inside_a_simulation():
    sim = simulate_npv(500)
    one = {k: float(v[7]) for k, v in sim.inputs.items()}
    assert sim.outputs["Net present value"][7] == pytest.approx(shop(**one).npv(RATE))
    many = shop(**sim.inputs)
    assert many.free_cash_flow.shape == (500, 6)
    assert many.indicators(RATE)["irr"].shape == (500,)
    with pytest.raises(ValueError, match="many trials"):
        many.table()


def test_a_single_uncertain_amount():
    p = Project(np.array([90.0, 100.0, 110.0]), [80, 80], costs=np.array([10.0, 20.0, 30.0]))
    np.testing.assert_allclose(p.free_cash_flow, [[-90, 70, 70], [-100, 60, 60], [-110, 50, 50]])


@pytest.mark.parametrize("lang", ["en", "es"])
def test_report(tmp_path, lang):
    html = shop().report(tmp_path / "f.html", RATE, title="</script>", lang=lang).read_text(encoding="utf-8")
    assert not re.search(r"(src|href)=", html)
    data = json.loads(re.search(r'<script type="application/json" id="data">(.*?)</script>', html, re.S)[1])
    assert data["indicators"]["npv"] == pytest.approx(shop().npv(RATE))
    assert [x["name"] for x in data["costs"]] == ["Ingredients", "Staff", "Rent"]
