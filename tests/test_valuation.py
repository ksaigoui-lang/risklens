from unittest.mock import Mock

import pandas as pd
import pytest

from risklens.valuation import YahooMetrics, valuation


def source():
    s = YahooMetrics()
    obj = Mock()
    s._ticker = Mock(return_value=obj)
    obj.get_info.return_value = dict(regularMarketTime=1735828200, trailingPE=20, forwardPE=15,
                                     priceToBook=2, priceToSalesTrailing12Months=3,
                                     trailingAnnualDividendYield=.025, marketCap=100, freeCashflow=-4,
                                     financialCurrency="USD", currency="USD")
    obj.get_valuation_measures.return_value = pd.DataFrame(
        [[300, 10, 20, 20, 30, None, 1, 2]], index=["Trailing P/E"],
        columns=["Current", "3/31/2023", "6/30/2023", "9/30/2023", "12/31/2023",
                 "3/31/2024", "1/2/2025", "1/3/2025"])
    return s, obj


def test_snapshot():
    s, _ = source()
    result = valuation(s, "X")
    assert result["as_of"] == "2025-01-02"
    m = result["metrics"]
    assert m["per"]["history_count"] == 4
    assert m["per"]["percentile"] == 50
    assert m["provider_per"]["value"] == 15
    assert m["pbr"]["status"] == "履歴不足"
    assert m["psr"]["value"] == 3
    assert m["dividend_yield_pct"]["value"] == 2.5
    assert m["fcf_yield_pct"]["value"] == -4


@pytest.mark.parametrize("change", [{"currency": "JPY"}, {"marketCap": 0}, {"freeCashflow": None}])
def test_unavailable(change):
    s, obj = source()
    obj.get_info.return_value.update(change)
    assert valuation(s, "X")["metrics"]["fcf_yield_pct"]["value"] is None


def test_history_failure():
    s, obj = source()
    obj.get_valuation_measures.side_effect = TimeoutError
    p = valuation(s, "X")["metrics"]["per"]
    assert p["value"] == 20 and p["percentile"] is None
    assert p["status"] == "履歴取得不可"


def test_current_failure():
    s, obj = source()
    obj.get_info.side_effect = TimeoutError
    result = valuation(s, "X")
    assert all(m["status"] == "取得不可" for m in result["metrics"].values())


def test_zero_and_invalid():
    s, obj = source()
    obj.get_info.return_value.update(trailingAnnualDividendYield=0, trailingPE=float("inf"))
    m = valuation(s, "X")["metrics"]
    assert m["dividend_yield_pct"]["value"] == 0
    assert m["per"]["value"] is None
