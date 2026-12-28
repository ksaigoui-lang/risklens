"""Stooq daily CSV price adapter and Yahoo->Stooq fallback PriceSource.

Conforms strictly to `risklens.prices.PriceSource` (`close(ticker, start, end) -> pd.Series`).
- Never zero-fills missing dates or invalid prices.
- Raises `PriceError` with explicit provider/ticker context on any fetch or parse failure.
- Supports dependency injection (`opener`) so unit tests run 100% offline from saved CSV fixtures.
"""
from __future__ import annotations

from datetime import date, timedelta
from io import BytesIO
from typing import Callable
from urllib.parse import quote
from urllib.request import urlopen

import numpy as np
import pandas as pd

from risklens.prices import FX, PriceError, PriceSource, YahooSource

_INDEX_MAP: dict[str, str] = {
    "^N225": "^nkx",
    "^GSPC": "^spx",
    "^DJI": "^dji",
    "^IXIC": "^ndq",
}


def to_stooq_symbol(ticker: str) -> str:
    """Map standard RiskLens / Yahoo-style tickers to Stooq daily CSV symbols."""
    cleaned = ticker.strip()
    if not cleaned:
        raise PriceError("empty ticker cannot be mapped to Stooq symbol")
    upper = cleaned.upper()
    if upper in (FX, "JPY=X", "USDJPY"):
        return "usdjpy"
    if upper in _INDEX_MAP:
        return _INDEX_MAP[upper]
    if upper.startswith("^"):
        return cleaned.lower()
    if upper.endswith(".T"):
        return f"{cleaned[:-2].lower()}.jp"
    if "." in cleaned and cleaned.rsplit(".", 1)[1].lower() in ("us", "jp", "uk", "de", "hk"):
        return cleaned.lower()
    return f"{cleaned.lower()}.us"


def parse_stooq_csv(
    raw_csv: str | bytes,
    *,
    ticker: str,
    start: str,
    end: str,
) -> pd.Series:
    """Parse Stooq daily CSV payload into a `[start, end)` close Series (no zero-fill)."""
    start_d = date.fromisoformat(start)
    end_d = date.fromisoformat(end)
    if start_d >= end_d:
        raise PriceError("start must precede end")

    text = raw_csv.decode("utf-8-sig") if isinstance(raw_csv, (bytes, bytearray)) else str(raw_csv)
    stripped = text.strip()
    if not stripped or stripped.lower().startswith("no data"):
        raise PriceError(f"Stooq {ticker}: no data returned")

    try:
        frame = pd.read_csv(
            BytesIO(stripped.encode("utf-8")),
            dtype=str,
            keep_default_na=False,
        )
    except Exception as exc:
        raise PriceError(f"Stooq {ticker}: CSV parse failed: {exc}") from exc

    if "Date" not in frame.columns or "Close" not in frame.columns:
        raise PriceError(f"Stooq {ticker}: expected Date and Close columns, got {list(frame.columns)}")
    if frame.empty:
        raise PriceError(f"Stooq {ticker}: empty CSV body")

    dates = pd.to_datetime(frame["Date"].str.strip(), format="%Y-%m-%d", errors="coerce")
    if dates.isna().any() or dates.duplicated().any():
        raise PriceError(f"Stooq {ticker}: invalid or duplicate session dates")

    closes = pd.to_numeric(frame["Close"].str.strip().replace("", np.nan), errors="raise")
    series = pd.Series(closes.to_numpy(dtype=float), index=dates, name=ticker).sort_index()
    series = series[(series.index >= start) & (series.index < end)]
    valid = series.dropna()
    if valid.empty:
        raise PriceError(f"Stooq {ticker}: no valid observations in [{start}, {end})")
    if not np.isfinite(valid).all() or (valid <= 0).any():
        raise PriceError(f"Stooq {ticker}: expected finite positive closes")
    return series


class StooqSource:
    """Stooq keyless daily CSV provider implementing `risklens.prices.PriceSource`."""

    base_url = "https://stooq.com/q/d/l/"

    def __init__(
        self,
        *,
        timeout: float = 15.0,
        opener: Callable[..., object] | None = None,
    ) -> None:
        self.timeout = timeout
        self._opener = opener if opener is not None else urlopen

    def build_url(self, ticker: str, start: str, end: str) -> str:
        start_d = date.fromisoformat(start)
        end_d = date.fromisoformat(end)
        if start_d >= end_d:
            raise PriceError("start must precede end")
        stooq_sym = to_stooq_symbol(ticker)
        # Stooq d2 is inclusive; RiskLens `end` is exclusive [start, end).
        inclusive_end = (end_d - timedelta(days=1)).strftime("%Y%m%d")
        return (
            f"{self.base_url}?s={quote(stooq_sym, safe='^.-')}"
            f"&d1={start_d.strftime('%Y%m%d')}&d2={inclusive_end}&i=d"
        )

    def close(self, ticker: str, start: str, end: str) -> pd.Series:
        url = self.build_url(ticker, start, end)
        try:
            with self._opener(url, timeout=self.timeout) as resp:  # type: ignore[union-attr]
                raw = resp.read()
        except PriceError:
            raise
        except Exception as exc:
            raise PriceError(f"StooqSource {ticker} [{start}, {end}): {exc}") from exc
        return parse_stooq_csv(raw, ticker=ticker, start=start, end=end)


class FallbackPriceSource:
    """Primary-with-fallback PriceSource (default: YahooSource -> StooqSource)."""

    def __init__(
        self,
        primary: PriceSource | None = None,
        fallback: PriceSource | None = None,
    ) -> None:
        self.primary: PriceSource = primary if primary is not None else YahooSource()
        self.fallback: PriceSource = fallback if fallback is not None else StooqSource()
        self.last_provider_by_ticker: dict[str, str] = {}

    def close(self, ticker: str, start: str, end: str) -> pd.Series:
        primary_name = type(self.primary).__name__
        fallback_name = type(self.fallback).__name__
        try:
            series = self.primary.close(ticker, start, end)
            if series is None or series.dropna().empty:
                raise PriceError(f"{primary_name} returned empty series for {ticker}")
            self.last_provider_by_ticker[ticker] = primary_name
            return series
        except Exception as primary_exc:
            try:
                fb_series = self.fallback.close(ticker, start, end)
                if fb_series is None or fb_series.dropna().empty:
                    raise PriceError(f"{fallback_name} returned empty series for {ticker}")
                self.last_provider_by_ticker[ticker] = fallback_name
                return fb_series
            except Exception as fb_exc:
                raise PriceError(
                    f"{primary_name} failed ({primary_exc}); "
                    f"{fallback_name} fallback also failed ({fb_exc})"
                ) from fb_exc
