"""Unified market index strip acquisition layer (yfinance + JPX official).

Normalizes S&P 500, NASDAQ, Nikkei 225 (via yfinance / PriceSource) and TOPIX
(via JPX official `indices_stock_price3.txt`) behind a single provider interface
and response schema with `last_close`, `change_pct`, `sparkline`, `fetched_at`,
and `source` / `source_label`. Missing or failed indices are never filled with
0 or estimated values.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, timedelta
from enum import Enum
import threading
from typing import Any, Callable, Mapping, Optional, Protocol
import urllib.error

import pandas as pd

from risklens.jpx import (
    JST,
    JpxFormatError,
    JpxTopixQuote,
    fetch_jpx_topix,
)
from risklens.prices import PriceError, PriceSource, YahooSource, load_prices

MARKET_INDEX_SPARKLINE_DAYS = 30


@dataclass(frozen=True)
class IndexSpec:
    """Metadata describing one entry in the dashboard market index strip."""

    key: str
    symbol: str
    label: str
    unit: str


MARKET_INDEX_SPECS: tuple[IndexSpec, ...] = (
    IndexSpec("sp500", "^GSPC", "S&P 500", "pt"),
    IndexSpec("nasdaq", "^IXIC", "NASDAQ", "pt"),
    IndexSpec("nikkei", "^N225", "日経平均", "円"),
    IndexSpec("topix", "TOPIX", "TOPIX", "pt"),
)


@dataclass(frozen=True)
class IndexSnapshot:
    """Unified schema for one market index across yfinance and JPX providers."""

    key: str
    symbol: str
    label: str
    unit: str
    available: bool
    last_close: Optional[float]
    change_pct: Optional[float]
    as_of: Optional[str]
    fetched_at: str
    source: str
    source_label: str
    sparkline: tuple[float, ...] = ()
    status_label: Optional[str] = None
    reason_label: Optional[str] = None
    error_category: Optional[str] = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "key": self.key,
            "symbol": self.symbol,
            "label": self.label,
            "unit": self.unit,
            "available": self.available,
            "last_close": self.last_close,
            "change_pct": self.change_pct,
            "as_of": self.as_of,
            "fetched_at": self.fetched_at,
            "source": self.source,
            "source_label": self.source_label,
            "sparkline": list(self.sparkline),
            "status_label": self.status_label,
            "reason_label": self.reason_label,
            "error_category": self.error_category,
        }


class MarketIndexProvider(Protocol):
    """Common provider interface for fetching a single normalized `IndexSnapshot`."""

    def fetch(
        self,
        spec: IndexSpec,
        *,
        start: str,
        end: str,
        sparkline_days: int,
        now_fn: Callable[[], datetime],
    ) -> IndexSnapshot:
        ...


class IndexErrorCategory(str, Enum):
    """Unified error classification across market index fetchers (yfinance & JPX)."""

    NETWORK = "network"
    FORMAT = "format"
    MISSING_DEPENDENCY = "missing_dependency"


INDEX_ERROR_LABELS: dict[IndexErrorCategory, str] = {
    IndexErrorCategory.NETWORK: "通信失敗",
    IndexErrorCategory.FORMAT: "形式変更",
    IndexErrorCategory.MISSING_DEPENDENCY: "未導入",
}


def _to_jst_datetime(dt: datetime) -> datetime:
    if dt.tzinfo is None:
        return dt.replace(tzinfo=JST)
    return dt.astimezone(JST)


def _format_jst_iso(dt: datetime) -> str:
    return _to_jst_datetime(dt).isoformat(timespec="seconds")


def classify_index_error(exc: Exception) -> tuple[IndexErrorCategory, str]:
    """Classify an acquisition exception into `(IndexErrorCategory, Japanese label)`.

    Unified across yfinance (`PriceSource`) and JPX (`indices_stock_price3.txt`):
    - `IndexErrorCategory.MISSING_DEPENDENCY` -> `"未導入"`
    - `IndexErrorCategory.FORMAT` -> `"形式変更"`
    - `IndexErrorCategory.NETWORK` -> `"通信失敗"`
    """
    cause = exc.__cause__ if exc.__cause__ is not None else exc
    msg = str(exc).lower()
    if (
        isinstance(exc, (ModuleNotFoundError, ImportError))
        or isinstance(cause, (ModuleNotFoundError, ImportError))
        or "no module named" in msg
        or ("yfinance" in msg and "module" in msg)
    ):
        cat = IndexErrorCategory.MISSING_DEPENDENCY
        return (cat, INDEX_ERROR_LABELS[cat])
    if isinstance(exc, (JpxFormatError, UnicodeDecodeError)) or isinstance(
        cause, (JpxFormatError, UnicodeDecodeError)
    ):
        cat = IndexErrorCategory.FORMAT
        return (cat, INDEX_ERROR_LABELS[cat])
    if isinstance(exc, (urllib.error.URLError, TimeoutError, OSError)) or isinstance(
        cause, (urllib.error.URLError, TimeoutError, OSError)
    ):
        cat = IndexErrorCategory.NETWORK
        return (cat, INDEX_ERROR_LABELS[cat])
    if any(
        tok in msg
        for tok in (
            "connection",
            "network",
            "dns",
            "nameresolution",
            "urlopen",
            "failed to perform",
            "offline",
            "timed out",
            "timeout",
            "possibly delisted",
            "not found",
            "no timezone found",
            "404",
            "http error",
            "unavailable",
        )
    ):
        cat = IndexErrorCategory.NETWORK
        return (cat, INDEX_ERROR_LABELS[cat])
    if any(
        tok in msg
        for tok in (
            "unexpected",
            "invalid",
            "json",
            "parse",
            "expected non-null",
            "duplicate dates",
            "non-positive",
            "finite positive",
            "at least 2",
            "need at least two",
            "no prices",
            "empty",
            "missing",
            "keyerror",
        )
    ):
        cat = IndexErrorCategory.FORMAT
        return (cat, INDEX_ERROR_LABELS[cat])
    cat = IndexErrorCategory.NETWORK
    return (cat, INDEX_ERROR_LABELS[cat])


def _classify_fetch_error(exc: Exception) -> tuple[str, str]:
    category, label = classify_index_error(exc)
    return (category.value, label)


class PriceSourceIndexProvider:
    """Adapter wrapping a `PriceSource` (e.g. `YahooSource`) as a `MarketIndexProvider`."""

    def __init__(
        self,
        price_source: Optional[PriceSource] = None,
        *,
        symbol_overrides: Optional[Mapping[str, str]] = None,
    ) -> None:
        self._price_source: PriceSource = price_source if price_source is not None else YahooSource()
        self._symbol_overrides = dict(symbol_overrides or {})
        if isinstance(self._price_source, YahooSource):
            self.source_id = "yfinance"
            self.source_label = "Yahoo Finance (yfinance)"
        else:
            self.source_id = "custom"
            self.source_label = type(self._price_source).__name__

    def fetch(
        self,
        spec: IndexSpec,
        *,
        start: str,
        end: str,
        sparkline_days: int,
        now_fn: Callable[[], datetime],
    ) -> IndexSnapshot:
        fetched_at = _format_jst_iso(now_fn())
        query_symbol = self._symbol_overrides.get(spec.key, spec.symbol)
        try:
            series_map, _ = load_prices(
                self._price_source,
                [query_symbol],
                start,
                end,
                include_fx=False,
            )
            valid = series_map[query_symbol].dropna()
            if len(valid) < 2:
                raise PriceError("at least 2 daily closes required")
            last_close = float(valid.iloc[-1])
            prev_close = float(valid.iloc[-2])
            if prev_close <= 0.0:
                raise PriceError("non-positive previous close")
            change_pct = (last_close - prev_close) / prev_close
            spark = tuple(round(float(v), 4) for v in valid.tail(sparkline_days).tolist())
            as_of = pd.Timestamp(valid.index[-1]).strftime("%Y-%m-%d")
            return IndexSnapshot(
                key=spec.key,
                symbol=query_symbol,
                label=spec.label,
                unit=spec.unit,
                available=True,
                last_close=round(last_close, 2),
                change_pct=float(change_pct),
                as_of=as_of,
                fetched_at=fetched_at,
                source=self.source_id,
                source_label=self.source_label,
                sparkline=spark,
                status_label=None,
                reason_label=None,
                error_category=None,
            )
        except Exception as exc:
            category, reason = _classify_fetch_error(exc)
            return IndexSnapshot(
                key=spec.key,
                symbol=query_symbol,
                label=spec.label,
                unit=spec.unit,
                available=False,
                last_close=None,
                change_pct=None,
                as_of=None,
                fetched_at=fetched_at,
                source=self.source_id,
                source_label=self.source_label,
                sparkline=(),
                status_label="取得不可",
                reason_label=reason,
                error_category=category,
            )


class JpxTopixIndexProvider:
    """Adapter wrapping JPX official TOPIX retrieval as a `MarketIndexProvider`."""

    def __init__(self, *, fetcher: Optional[Callable[[], JpxTopixQuote]] = None) -> None:
        self._fetcher = fetcher

    def fetch(
        self,
        spec: IndexSpec,
        *,
        start: str,
        end: str,
        sparkline_days: int,
        now_fn: Callable[[], datetime],
    ) -> IndexSnapshot:
        del start, end, sparkline_days  # JPX file is a single-day snapshot without date range query.
        if self._fetcher is not None:
            quote = self._fetcher()
        else:
            quote = fetch_jpx_topix(now_fn=now_fn)

        return IndexSnapshot(
            key=spec.key,
            symbol=quote.symbol,
            label=spec.label,
            unit=spec.unit,
            available=quote.available,
            last_close=quote.last_close,
            change_pct=quote.change_pct,
            as_of=None,
            fetched_at=quote.fetched_at,
            source=quote.source,
            source_label=quote.source_label,
            sparkline=(),
            status_label=quote.status_label,
            reason_label=quote.reason_label,
            error_category=quote.error_category,
        )


def fetch_market_index_strip(
    source: Optional[PriceSource] = None,
    *,
    topix_fetcher: Optional[Callable[[], JpxTopixQuote]] = None,
    providers: Optional[Mapping[str, MarketIndexProvider]] = None,
    start: Optional[str] = None,
    end: Optional[str] = None,
    sparkline_days: int = MARKET_INDEX_SPARKLINE_DAYS,
    now_fn: Optional[Callable[[], datetime]] = None,
) -> dict[str, Any]:
    """Fetch unified market index strip (S&P 500, NASDAQ, Nikkei 225, TOPIX).

    By default (`source=None` and `topix_fetcher=None`), S&P 500 / NASDAQ /
    Nikkei 225 are fetched via `YahooSource` (yfinance) and TOPIX is fetched
    via JPX official `indices_stock_price3.txt`.
    """
    clock = now_fn if now_fn is not None else (lambda: datetime.now(JST))
    now_dt = clock()
    today_jst = (now_dt.astimezone(JST) if now_dt.tzinfo is not None else now_dt.replace(tzinfo=JST)).date()
    req_start = start or (today_jst - timedelta(days=75)).isoformat()
    req_end = end or (today_jst + timedelta(days=1)).isoformat()

    price_provider = PriceSourceIndexProvider(
        source if source is not None else YahooSource(),
        symbol_overrides={"topix": "^TOPX"},
    )
    jpx_provider = JpxTopixIndexProvider(fetcher=topix_fetcher)
    provider_map = dict(providers or {})

    items: list[dict[str, Any]] = []
    for spec in MARKET_INDEX_SPECS:
        if spec.key in provider_map:
            provider = provider_map[spec.key]
        elif spec.key == "topix":
            if topix_fetcher is not None or source is None:
                provider = jpx_provider
            else:
                provider = price_provider
        else:
            provider = price_provider

        snapshot = provider.fetch(
            spec,
            start=req_start,
            end=req_end,
            sparkline_days=sparkline_days,
            now_fn=clock,
        )
        items.append(snapshot.to_dict())

    return {
        "basis": "daily_close",
        "basis_label": "指数は実データ（日次終値・リアルタイムではありません）",
        "sparkline_days": sparkline_days,
        "fetched_at": _format_jst_iso(now_dt),
        "indices": items,
    }


class SameDayIndexCache:
    """Thread-safe same-day (JST) cache for the market index strip.

    - Supports startup preloading via `preload=True` (or explicit `warm_up()`).
    - Reuses the cached payload for all calls on the same JST calendar date
      without re-fetching from upstream providers.
    - Automatically refreshes once the JST calendar date advances.
    """

    def __init__(
        self,
        fetcher: Callable[[], dict[str, Any]],
        *,
        now_fn: Optional[Callable[[], datetime]] = None,
        preload: bool = False,
    ) -> None:
        self._fetcher = fetcher
        self._now_fn = now_fn if now_fn is not None else (lambda: datetime.now(JST))
        self._lock = threading.Lock()
        self._cache_date: Optional[date] = None
        self._cached_payload: Optional[dict[str, Any]] = None
        if preload:
            self.warm_up()

    @property
    def cached_date(self) -> Optional[date]:
        with self._lock:
            return self._cache_date

    def warm_up(self) -> dict[str, Any]:
        """Fetch and cache today's index strip at startup."""
        return self.get()

    def invalidate(self) -> None:
        """Clear the cached payload so the next `get()` fetches fresh data."""
        with self._lock:
            self._cache_date = None
            self._cached_payload = None

    def get(self) -> dict[str, Any]:
        """Return today's cached payload or fetch once if missing or stale."""
        today = _to_jst_datetime(self._now_fn()).date()
        with self._lock:
            if self._cache_date == today and self._cached_payload is not None:
                return {
                    **self._cached_payload,
                    "cache_date": today.isoformat(),
                    "cache_hit": True,
                }

        fresh = self._fetcher()
        stored = {
            **fresh,
            "cache_date": today.isoformat(),
        }
        with self._lock:
            self._cache_date = today
            self._cached_payload = stored
        return {
            **stored,
            "cache_hit": False,
        }

