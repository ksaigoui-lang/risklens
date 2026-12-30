"""Tests for unified market index strip layer (yfinance + JPX official)."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from risklens.jpx import JpxFormatError, JpxTopixQuote, parse_jpx_topix_text
from risklens.market_indices import (
    INDEX_ERROR_LABELS,
    MARKET_INDEX_SPARKLINE_DAYS,
    IndexErrorCategory,
    JpxTopixIndexProvider,
    PriceSourceIndexProvider,
    SameDayIndexCache,
    classify_index_error,
    fetch_market_index_strip,
)
from risklens.network_guard import block_network
from risklens.prices import PriceError

FIXTURE_PATH = Path(__file__).parent / "fixtures" / "jpx" / "indices_stock_price3_sample.txt"
JST = timezone(timedelta(hours=9))


class _StubPriceSource:
    def __init__(self, *, fail_map: dict[str, Exception] | None = None) -> None:
        self.fail_map = dict(fail_map or {})
        self.calls: list[str] = []

    def close(self, ticker: str, start: str, end: str) -> pd.Series:
        self.calls.append(ticker)
        if ticker in self.fail_map:
            raise self.fail_map[ticker]
        dates = pd.bdate_range(end="2026-12-29", periods=40)
        bases = {
            "^GSPC": 5950.0,
            "^IXIC": 19200.0,
            "^N225": 39100.0,
            "^TOPX": 2750.0,
        }
        base = bases.get(ticker, 1000.0)
        steps = np.linspace(0.0, 0.03, len(dates))
        vals = base * (1.0 + steps)
        if ticker == "^N225":
            vals[-1] = vals[-2] * 0.985
        return pd.Series(vals, index=dates, name=ticker)


def _sample_jpx_quote(fetched_dt: datetime) -> JpxTopixQuote:
    return parse_jpx_topix_text(
        FIXTURE_PATH.read_text(encoding="utf-8"),
        fetched_at=fetched_dt,
        last_modified="Wed, 30 Dec 2026 07:59:30 GMT",
    )


def test_fetch_market_index_strip_unifies_yfinance_and_jpx_schema() -> None:
    """4指数（S&P 500, NASDAQ, 日経225, TOPIX）を同一スキーマで返し、TOPIXはJPXから取得すること。"""
    fixed_dt = datetime(2026, 12, 30, 15, 45, 0, tzinfo=JST)
    stub_src = _StubPriceSource()

    with block_network():
        payload = fetch_market_index_strip(
            source=stub_src,
            topix_fetcher=lambda: _sample_jpx_quote(fixed_dt),
            start="2026-10-01",
            end="2026-12-31",
            now_fn=lambda: fixed_dt,
        )

    assert payload["basis"] == "daily_close"
    assert payload["sparkline_days"] == MARKET_INDEX_SPARKLINE_DAYS
    assert payload["fetched_at"] == "2026-12-30T15:45:00+09:00"
    assert [item["key"] for item in payload["indices"]] == ["sp500", "nasdaq", "nikkei", "topix"]

    # PriceSource was queried only for the 3 non-TOPIX indices (never Yahoo ^TOPX).
    assert stub_src.calls == ["^GSPC", "^IXIC", "^N225"]

    required_keys = {
        "key",
        "symbol",
        "label",
        "unit",
        "available",
        "last_close",
        "change_pct",
        "as_of",
        "fetched_at",
        "source",
        "source_label",
        "sparkline",
        "status_label",
        "reason_label",
        "error_category",
    }
    by_key = {item["key"]: item for item in payload["indices"]}
    for item in payload["indices"]:
        assert set(item.keys()) == required_keys
        assert item["available"] is True
        assert item["last_close"] is not None and item["last_close"] > 0.0
        assert item["change_pct"] is not None
        assert item["fetched_at"] == "2026-12-30T15:45:00+09:00"
        assert item["source"]
        assert item["source_label"]
        assert item["status_label"] is None
        assert item["reason_label"] is None

    for k in ("sp500", "nasdaq", "nikkei"):
        assert len(by_key[k]["sparkline"]) == 30
        assert by_key[k]["as_of"] == "2026-12-29"

    assert by_key["nikkei"]["change_pct"] == pytest.approx(-0.015, abs=1e-9)

    topix = by_key["topix"]
    assert topix["symbol"] == "TOPIX"
    assert topix["source"] == "jpx"
    assert "JPX" in topix["source_label"]
    assert topix["last_close"] == pytest.approx(3981.45)
    assert topix["change_pct"] == pytest.approx(0.0063, abs=1e-9)
    assert topix["as_of"] is None
    assert topix["sparkline"] == []


def test_providers_share_common_interface_and_never_zero_fill_on_failure() -> None:
    """PriceSourceIndexProvider と JpxTopixIndexProvider が同一インターフェースで失敗時に0埋めしないこと。"""
    fixed_dt = datetime(2026, 12, 30, 16, 0, 0, tzinfo=JST)
    stub_src = _StubPriceSource(fail_map={"^GSPC": TimeoutError("timed out")})

    unavailable_topix = JpxTopixQuote(
        available=False,
        symbol="TOPIX",
        market_name=None,
        last_close=None,
        change_points=None,
        change_pct=None,
        change_pct_points=None,
        fetched_at="2026-12-30T16:00:00+09:00",
        status_label="取得不可",
        reason_label="通信失敗",
        error_category="network",
        error_detail="URLError",
    )

    with block_network():
        payload = fetch_market_index_strip(
            providers={
                "sp500": PriceSourceIndexProvider(stub_src),
                "nasdaq": PriceSourceIndexProvider(stub_src),
                "nikkei": PriceSourceIndexProvider(stub_src),
                "topix": JpxTopixIndexProvider(fetcher=lambda: unavailable_topix),
            },
            start="2026-10-01",
            end="2026-12-31",
            now_fn=lambda: fixed_dt,
        )

    by_key = {item["key"]: item for item in payload["indices"]}
    for failed_key in ("sp500", "topix"):
        row = by_key[failed_key]
        assert row["available"] is False
        assert row["last_close"] is None
        assert row["change_pct"] is None
        assert row["sparkline"] == []
        assert row["status_label"] == "取得不可"
        assert row["reason_label"] == "通信失敗"
        assert row["error_category"] == "network"

    assert by_key["nasdaq"]["available"] is True
    assert by_key["nikkei"]["available"] is True


def test_same_day_index_cache_preloads_at_startup_and_skips_refetch_same_day() -> None:
    """起動時プリロードで1回取得し、同一日（JST）内の再取得を行わないこと。"""
    current_dt = [datetime(2026, 12, 30, 9, 0, 0, tzinfo=JST)]
    fetch_count = [0]

    def _fetcher() -> dict:
        fetch_count[0] += 1
        return {
            "basis": "daily_close",
            "fetched_at": current_dt[0].isoformat(timespec="seconds"),
            "indices": [],
        }

    with block_network():
        cache = SameDayIndexCache(_fetcher, now_fn=lambda: current_dt[0], preload=True)
        assert fetch_count[0] == 1
        assert cache.cached_date == datetime(2026, 12, 30, tzinfo=JST).date()

        # Same day later in evening -> cache hit, no re-fetch
        current_dt[0] = datetime(2026, 12, 30, 23, 59, 59, tzinfo=JST)
        hit = cache.get()
        assert fetch_count[0] == 1
        assert hit["cache_hit"] is True
        assert hit["cache_date"] == "2026-12-30"
        assert hit["fetched_at"] == "2026-12-30T09:00:00+09:00"

        # Next JST calendar day -> re-fetches once
        current_dt[0] = datetime(2026, 12, 31, 0, 0, 1, tzinfo=JST)
        refreshed = cache.get()
        assert fetch_count[0] == 2
        assert refreshed["cache_hit"] is False
        assert refreshed["cache_date"] == "2026-12-31"
        assert refreshed["fetched_at"] == "2026-12-31T00:00:01+09:00"

        # Subsequent call on new day -> cache hit again
        again = cache.get()
        assert fetch_count[0] == 2
        assert again["cache_hit"] is True


@pytest.mark.parametrize(
    ("exc", "expected_cat", "expected_label"),
    [
        (ModuleNotFoundError("No module named 'yfinance'"), IndexErrorCategory.MISSING_DEPENDENCY, "未導入"),
        (PriceError("YahooSource ^GSPC: No module named 'yfinance'"), IndexErrorCategory.MISSING_DEPENDENCY, "未導入"),
        (JpxFormatError("missing MainStockIndex.Topix"), IndexErrorCategory.FORMAT, "形式変更"),
        (UnicodeDecodeError("utf-8", b"\xff", 0, 1, "invalid"), IndexErrorCategory.FORMAT, "形式変更"),
        (PriceError("at least 2 daily closes required"), IndexErrorCategory.FORMAT, "形式変更"),
        (PriceError("YahooSource ^GSPC: duplicate dates or no prices"), IndexErrorCategory.FORMAT, "形式変更"),
        (TimeoutError("timed out"), IndexErrorCategory.NETWORK, "通信失敗"),
        (ConnectionError("DNS resolution failed"), IndexErrorCategory.NETWORK, "通信失敗"),
        (PriceError("HTTP Error 404: Not Found"), IndexErrorCategory.NETWORK, "通信失敗"),
    ],
)
def test_classify_index_error_unifies_three_canonical_categories(
    exc: Exception,
    expected_cat: IndexErrorCategory,
    expected_label: str,
) -> None:
    """取得層エラーが『通信失敗・形式変更・未導入』の3分類に統一されること。"""
    cat, label = classify_index_error(exc)
    assert cat is expected_cat
    assert label == expected_label
    assert INDEX_ERROR_LABELS[cat] == expected_label

