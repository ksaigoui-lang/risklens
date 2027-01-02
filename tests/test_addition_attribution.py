import json

import numpy as np
import pandas as pd
import pytest

from risklens.addition_attribution import benchmark_attribution, simulate_addition


@pytest.fixture
def history():
    return pd.DataFrame({"A": [-.04, -.02, .02, .04], "B": [.02, -.02, -.02, .02]},
                        index=pd.bdate_range("2025-01-06", periods=4))


def simulate(r, weight=.5):
    return simulate_addition(r, {"A": 1}, r.A/2, "B", weight, base_value_jpy=100000)


def test_addition(history):
    result = simulate(history)
    assert result["ok"]
    assert result["weights_after"] == {"A": .5, "B": .5}
    assert result["before"] == pytest.approx(dict(var_jpy=4000, es_jpy=4000, beta=2, hhi=1,
                                                  benchmark_correlation=1, candidate_correlation=0))
    assert result["after"] == pytest.approx(dict(var_jpy=2000, es_jpy=2000, beta=1, hhi=.5,
                                                 benchmark_correlation=(5/7)**.5,
                                                 candidate_correlation=(2/7)**.5))
    assert result["delta"]["es_jpy"] == pytest.approx(-2000)
    assert len(result["interpretation"].splitlines()) == 1
    json.dumps(result, allow_nan=False)


def test_proportional(history):
    r = history.assign(C=.01)
    result = simulate_addition(r, {"A": .6, "B": .4}, history.A, "C", .25, base_value_jpy=100)
    assert result["weights_after"] == pytest.approx({"A": .45, "B": .3, "C": .25})
    assert result["before"]["candidate_correlation"] is None
    assert result["delta"]["candidate_correlation"] is None
    json.dumps(result, allow_nan=False)


def test_tail_fraction():
    # 30 days -> 1.5 observations in the 5% tail.
    result = simulate(pd.DataFrame({"A": [-.04, -.01]+[0]*28, "B": [0]*30}))
    assert result["before"]["var_jpy"] == pytest.approx(1000)
    assert result["before"]["es_jpy"] == pytest.approx(3000)
    assert result["after"]["es_jpy"] == pytest.approx(1500)


@pytest.mark.parametrize("bad", [None, np.nan, np.inf, -1.1, "invalid"])
def test_missing_candidate(history, bad):
    if bad is None:
        history = history.drop(columns="B")
    else:
        history["B"] = [bad, .01, .02, .03]
    out = simulate(history)
    assert not out["ok"] and out["error"] and "候補銘柄" in out["reason"]
    assert "after" not in out


@pytest.mark.parametrize("weight", [-.1, 0, 1.01])
def test_invalid_allocation(history, weight):
    with pytest.raises(ValueError):
        simulate(history, weight)


def test_benchmark_constant(history):
    out = simulate_addition(history, {"A": 1}, history.A*0, "B", .2, base_value_jpy=100)
    assert out["before"]["beta"] is out["after"]["benchmark_correlation"] is None


def test_compound_hand_example():
    r = pd.DataFrame({"A": [.10, -.05], "B": [-.05, .10]})
    result = benchmark_attribution(r, {"B": .4, "A": .6}, pd.Series([.01, .02]))
    assert result["daily"][0]["contributions"] == pytest.approx({"A": .054, "B": -.024})
    assert result["portfolio_return"] == pytest.approx(.0504)
    assert result["benchmark_return"] == pytest.approx(.0302)
    assert result["difference"] == pytest.approx(.0202)
    assert result["contributions"] == pytest.approx({"A": .0114, "B": .0088})
    assert len(result["interpretation"].splitlines()) == 1
    json.dumps(result, allow_nan=False)


def test_conservation():
    r = pd.DataFrame(np.random.default_rng(123).normal(0, .02, (250, 4)))
    out = benchmark_attribution(r, {0: .3, 1: .5, 2: .2}, r[3])
    for row in out["daily"]:
        assert sum(row["contributions"].values()) == pytest.approx(row["difference"])
    assert sum(out["contributions"].values()) == pytest.approx(out["difference"])


def test_same_benchmark(history):
    out = benchmark_attribution(history, {"A": .5, "B": .5}, history.mean(axis=1))
    assert sum(out["contributions"].values()) == pytest.approx(0)


def test_misaligned(history):
    with pytest.raises(ValueError):
        benchmark_attribution(history, {"A": 1}, history.B.iloc[1:])
