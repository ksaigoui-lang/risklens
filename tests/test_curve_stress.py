import pytest

from risklens.curve_stress import CurveProfile, curve_stress
from risklens.compound_stress import CompoundStressScenario, calculate_compound_stress
from risklens.shock import AssetClass, HoldingInput, InvalidShockInputError

H = [HoldingInput("U", "U", AssetClass.US_EQUITY, 100),
     HoldingInput("J", "J", AssetClass.JP_EQUITY, 10000),
     HoldingInput("Y", "Y", AssetClass.JPY_CASH, 1000)]
P = {"U": CurveProfile("U", 1, -5, .25), "J": CurveProfile("J", 1, -2, 1)}
S = CompoundStressScenario(-.1, -.05, .1)


def test_legacy():
    expected = calculate_compound_stress(H, CompoundStressScenario(-.1, -.05, .1, .01),
                                         usdjpy=100, sensitivities=P, valuation_as_of="fixed")
    actual = curve_stress(H, S, usdjpy=100, short=.01, long=.01, profiles=P, valuation_as_of="fixed")
    assert expected == actual


def test_twist():
    profiles = dict(P, U=CurveProfile("U", 1, -5, .25, 40))
    r = curve_stress(H, S, usdjpy=100, short=-.02, long=.02, profiles=profiles)
    u, j, cash = r.holdings
    assert u.local_rate_return == -.048
    assert u.rate_pnl_jpy == -480 and u.cross_term_pnl_jpy == -148
    assert j.rate_pnl_jpy == 400 and cash.total_pnl_jpy == 0
    assert r.total_pnl_jpy == -728
    assert r.total_pnl_jpy == (r.total_equity_pnl_jpy + r.total_rate_pnl_jpy
                               + r.total_fx_pnl_jpy + r.total_cross_term_pnl_jpy)
    assert r.scenario.short_shift == -.02 and u.rate_sensitivity == -5


def test_convexity():
    r = curve_stress(H, CompoundStressScenario(interest_rate_shock=.01), usdjpy=100,
                     profiles={"U": CurveProfile("U", rate_sensitivity=-5, convexity=40)})
    assert r.holdings[0].rate_pnl_jpy == -480


@pytest.mark.parametrize("short,long", [(None, .02), (.01, None), (.6, 0)])
def test_shift(short, long):
    with pytest.raises(InvalidShockInputError):
        curve_stress(H, S, usdjpy=100, short=short, long=long, profiles=P)


def test_missing_exposure():
    with pytest.raises(ValueError):
        curve_stress(H, S, usdjpy=100, short=0, long=.01, profiles={})


def test_missing_weight():
    with pytest.raises(ValueError, match="short_weight"):
        curve_stress(H, S, usdjpy=100, short=0, long=.01, profiles=dict(P, U=CurveProfile("U")))
