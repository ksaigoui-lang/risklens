import sys
from unittest.mock import Mock

import pandas as pd
import pytest

from risklens import AssetClass, HoldingInput, build_jpy_return_panel
from risklens.prices import FX, PriceError, YahooSource, load_prices

DATES = ("2025-01-01", "2025-01-05")


def test_yahoo_calendar_and_panel(monkeypatch):
    yf = Mock()
    monkeypatch.setitem(sys.modules, "yfinance", yf)
    jp = pd.date_range(DATES[0], periods=5, tz="Asia/Tokyo")
    us = pd.date_range(DATES[0], periods=4, tz="America/New_York")
    yf.Ticker.return_value.history.side_effect = [
        pd.DataFrame({"Adj Close": [10, None, 20, 12, 50]}, index=jp),
        pd.DataFrame({"Adj Close": [110, 90, 100]}, index=us[[3, 1, 0]]),
        pd.DataFrame({"Close": [100, 103, 104, 105]}, index=us),
    ]
    px, fx = load_prices(YahooSource(), ["J.T", "U"], *DATES)
    yf.Ticker.assert_called_with(FX)
    args = yf.Ticker.return_value.history.call_args.kwargs
    assert (args["start"], args["end"], args["auto_adjust"]) == (*DATES, False)
    assert len(px["J.T"]) == 4
    panel = build_jpy_return_panel([
        HoldingInput("J.T", "J", AssetClass.JP_EQUITY, 105),
        HoldingInput("U", "U", AssetClass.US_EQUITY, 1),
    ], px, usdjpy_spot=105, usdjpy_history=fx)
    assert panel.dropped_missing_days == 2
    assert panel.portfolio_returns.tolist() == pytest.approx([(.2 + .155) / 2])


@pytest.mark.parametrize("values", [[], [None, None], [1], [1, 0], [1, -2], [1, float("inf")]])
def test_bad_prices(values):
    source = Mock()
    source.close.return_value = pd.Series(values, index=pd.date_range(DATES[0], periods=len(values)))
    with pytest.raises(PriceError):
        load_prices(source, ["U"], *DATES, include_fx=False)


def test_missing_fx():
    source = Mock()
    source.close.side_effect = [pd.Series([1, 2], index=pd.date_range(DATES[0], periods=2)),
                                TimeoutError("timeout")]
    with pytest.raises(PriceError, match="USDJPY=X.*timeout"):
        load_prices(source, ["U"], *DATES)


def test_duplicate_session():
    source = Mock()
    source.close.return_value = pd.Series([1, 2], index=pd.to_datetime([DATES[0]] * 2))
    with pytest.raises(PriceError, match="duplicate"):
        load_prices(source, ["J.T"], *DATES, include_fx=False)
