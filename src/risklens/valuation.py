"""Current provider ratios and historical midrank percentiles, no price backfill."""
from __future__ import annotations

import math
from datetime import date, datetime
from typing import Mapping, Protocol
from zoneinfo import ZoneInfo

import pandas as pd

from risklens.prices import YahooSource

RATIOS = {
    "per": ("trailingPE", "Trailing P/E"),
    "provider_per": ("forwardPE", "Forward P/E"),
    "pbr": ("priceToBook", "Price/Book"),
    "psr": ("priceToSalesTrailing12Months", "Price/Sales"),
}
METRICS = (*RATIOS, "dividend_yield_pct", "fcf_yield_pct")


class ValuationSource(Protocol):
    def current(self, ticker: str) -> tuple[date | None, Mapping]: ...
    def history(self, ticker: str) -> Mapping[str, Mapping[date, float]]: ...


def _number(raw):
    if isinstance(raw, bool):
        return None
    try:
        value = float(raw)
    except (TypeError, ValueError, OverflowError):
        return None
    return value if math.isfinite(value) else None


class YahooMetrics(YahooSource):
    """Extend the existing daily price adapter. No I/O until explicitly requested."""

    def _ticker(self, ticker):
        import yfinance as yf
        return yf.Ticker(ticker)

    def current(self, ticker):
        info = self._ticker(ticker).get_info()
        stamp = info.get("regularMarketTime")
        zone = ZoneInfo(info.get("exchangeTimezoneName") or
                        ("Asia/Tokyo" if ticker.endswith(".T") else "America/New_York"))
        day = datetime.fromtimestamp(stamp, zone).date() if isinstance(stamp, (int, float)) else None
        values = {key: _number(info.get(field)) for key, (field, _) in RATIOS.items()}
        # trailingAnnualDividendYield is a fraction. dividendYield has inconsistent units.
        dividend = _number(info.get("trailingAnnualDividendYield"))
        if dividend is not None and dividend >= 0:
            values["dividend_yield_pct"] = dividend * 100
        cap = _number(info.get("marketCap"))
        fcf = _number(info.get("freeCashflow"))
        if (fcf is not None and cap and cap > 0 and info.get("currency")
                and info["currency"] == info.get("financialCurrency")):
            values["fcf_yield_pct"] = fcf / cap * 100
        return day, values

    def history(self, ticker):
        table = self._ticker(ticker).get_valuation_measures(freq="quarterly", periods=None)
        history = {}
        for key, (_, label) in RATIOS.items():
            if label not in table.index:
                continue
            series = {}
            for col, raw in table.loc[label].items():
                if col == "Current":
                    continue
                try:
                    day = pd.Timestamp(col).date()
                except (ValueError, TypeError):
                    continue
                if not pd.isna(day):
                    series[day] = _number(raw)
            history[key] = series
        return history


def valuation(source: ValuationSource, ticker: str, *, minimum=4) -> dict:
    """Rank against strictly earlier valid observations. Return quality per metric."""
    if minimum < 1:
        raise ValueError("minimum must be positive")
    try:
        day, values = source.current(ticker)
    except Exception:
        day, values = None, {}
    try:
        history = source.history(ticker)
        failure = None
    except Exception:
        history = {}
        failure = "履歴取得不可"
    result = {}
    for key in METRICS:
        value = _number(values.get(key))
        earlier = {d: _number(x) for d, x in history.get(key, {}).items() if day and d < day}
        valid = sorted(d for d, x in earlier.items() if x is not None)
        n = len(valid)
        rank = None
        if value is None:
            status = "取得不可"
        elif not day:
            status = "基準日取得不可"
        elif n < minimum:
            status = failure or "履歴不足"
        else:
            rank = 100 * sum((earlier[d] < value) + .5*(earlier[d] == value) for d in valid) / n
            status = "ok"
        result[key] = dict(value=value, percentile=rank, status=status, history_count=n,
                           history_start=valid[0].isoformat() if n else None,
                           history_end=valid[-1].isoformat() if n else None)
    return {"as_of": day.isoformat() if day else None, "metrics": result}
