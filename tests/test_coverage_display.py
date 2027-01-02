import json

import pytest

from risklens import AssetClass, HoldingInput, build_jpy_return_panel, generate_demo_price_history
from risklens.backtest import run_historical_var_backtest
from risklens.conditional_coverage import backtest_coverage, coverage
from risklens.coverage_display import backtest_display, coverage_display


def display(hits, confidence=.95, **kwargs):
    return coverage_display(coverage(hits, confidence), evaluation_days=len(hits),
                            exceedance_count=sum(hits), confidence_level=confidence, **kwargs)


def test_spaced():
    row = display(([0]*19 + [1])*10)
    assert row["exceedance_count"] == 10
    assert row["exceedance_rate"] == pytest.approx(.05)
    assert row["expected_exceedance_rate"] == pytest.approx(.05)
    assert row["kupiec_pof"] == {"p_value": 1., "decision": "棄却できない"}
    ind = row["christoffersen_independence"]
    assert ind["p_value"] == pytest.approx(.329651230252614)
    assert ind["decision"] == "棄却できない"
    assert "独立性は棄却できません" in row["interpretation"]


def test_cluster_same_frequency():
    row = display(([0]*95 + [1]*5)*2)
    assert row["kupiec_pof"]["p_value"] == 1
    ind = row["christoffersen_independence"]
    assert ind["p_value"] == pytest.approx(1.007281208977287e-12, abs=1e-20)
    assert ind["decision"] == "棄却"
    assert "連続する傾向" in row["interpretation"]
    assert row["warning"]
    assert len(row["interpretation"].splitlines()) == 1


def test_no_breaches_hides_raw_p_values():
    row = display([0]*200)
    assert row["exceedance_rate"] == 0
    for key in ("kupiec_pof", "christoffersen_independence"):
        assert row[key] == {"decision": "検定不能", "p_value": None}
    assert "検定不能" in row["interpretation"]


def test_alternating_is_not_clustering():
    row = display([0, 1]*100)
    assert row["kupiec_pof"]["decision"] == "棄却"
    assert "有意に高く" in row["interpretation"]
    assert "連続しにくい" in row["interpretation"]


def test_boundary():
    hits = ([0]*19 + [1])*10
    row = display(hits, alpha=coverage(hits)["p_ind"])
    assert row["christoffersen_independence"]["decision"] == "棄却できない"


def test_one_sided_transitions():
    row = display([0]*99 + [1])
    assert row["christoffersen_independence"]["p_value"] is None
    assert row["kupiec_pof"]["p_value"] is not None


def test_mismatched_counts():
    with pytest.raises(ValueError):
        coverage_display(coverage([0, 1, 0]), evaluation_days=10, exceedance_count=1,
                         confidence_level=.95)


@pytest.fixture
def demo():
    prices, _ = generate_demo_price_history()
    holdings = [HoldingInput("DEMO-JP-A", "合成", AssetClass.JP_EQUITY, 1)]
    return build_jpy_return_panel(holdings, prices, usdjpy_spot=None, usdjpy_history=None,
                                  is_synthetic_history=True), holdings


def test_existing_results(demo):
    report = run_historical_var_backtest(*demo)
    results = backtest_coverage(*demo)
    out = backtest_display(report, results)
    for key, stats in (("equal", report.equal_stats), ("ewma", report.ewma_stats)):
        assert out[key]["exceedance_count"] == stats.exceedance_count > 0
        assert out[key]["kupiec_pof"]["p_value"] == stats.kupiec_p_value
        assert out[key]["christoffersen_independence"]["p_value"] == results[key]["p_ind"]
    json.dumps(out, allow_nan=False)


def test_unavailable_report(demo):
    report = run_historical_var_backtest(*demo, estimation_window=500)
    out = backtest_display(report)
    assert not out["is_available"] and out["unavailable_reason"]
    assert out["equal"] is out["ewma"] is None
