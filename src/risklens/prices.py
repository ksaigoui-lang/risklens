"""Daily closes by local session date. Only explicit source calls perform I/O."""
from __future__ import annotations

from datetime import date
from typing import Protocol, Sequence

import numpy as np
import pandas as pd

FX = "USDJPY=X"


class PriceError(ValueError):
    """Source failure or unusable daily observations."""


class PriceSource(Protocol):
    def close(self, ticker: str, start: str, end: str) -> pd.Series:
        """Adjusted equity close or FX spot, indexed by session date, [start, end)."""
        ...


class YahooSource:
    """Optional unofficial provider. Install yfinance separately."""

    def close(self, ticker: str, start: str, end: str) -> pd.Series:
        import yfinance as yf

        frame = yf.Ticker(ticker).history(
            start=start, end=end, interval="1d", auto_adjust=False,
            actions=False, keepna=True, raise_errors=True, timeout=15,
        )
        return frame["Close" if ticker == FX else "Adj Close"]


def load_prices(
    source: PriceSource, tickers: Sequence[str], start: str, end: str, *,
    include_fx: bool = True,
) -> tuple[dict[str, pd.Series], pd.Series | None]:
    """Return inputs for build_jpy_return_panel. Set include_fx=False for JP only.

    Request ISO dates (exclusive end). Preserve gaps for the panel's common-date
    alignment and dropped-day accounting. Never infer spot for portfolio valuation.
    """
    if date.fromisoformat(start) >= date.fromisoformat(end):
        raise PriceError("start must precede end")
    if isinstance(tickers, str) or not tickers or len(set(tickers)) != len(tickers):
        raise PriceError("expected a non-empty sequence of unique equity tickers")
    if any(not t or t.strip() != t or t == FX for t in tickers):
        raise PriceError("invalid equity ticker")
    series = {}
    for ticker in [*tickers, *([FX] if include_fx else [])]:
        try:
            raw = source.close(ticker, start, end)
            if not isinstance(raw.index, pd.DatetimeIndex) or raw.index.hasnans:
                raise ValueError("expected non-null session dates")
            # Converting Tokyo midnight via UTC would shift the session back one day.
            s = raw.copy()
            s.index = raw.index.tz_localize(None).normalize()
            s = s[(s.index >= start) & (s.index < end)].astype(float).sort_index()
            valid = s.dropna()
            if s.index.has_duplicates or valid.empty:
                raise ValueError("duplicate dates or no prices")
            if not np.isfinite(valid).all() or (valid <= 0).any():
                raise ValueError("expected finite positive prices")
            series[ticker] = s.rename(ticker)
        except Exception as exc:
            raise PriceError(f"{type(source).__name__} {ticker} [{start}, {end}): {exc}") from exc
    if len(pd.concat(series, axis=1).dropna()) < 2:
        raise PriceError("need at least two common price dates")
    fx = series.pop(FX, None)
    return series, fx
