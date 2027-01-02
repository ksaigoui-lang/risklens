"""Tests for the Dashboard top Market Index Strip (NASDAQ, S&P 500, Nikkei 225, TOPIX)."""

from __future__ import annotations

import json
import threading
import urllib.request

import numpy as np
import pandas as pd
import pytest

from risklens.dashboard_server import build_market_index_strip, create_dashboard_server
from risklens.jpx import JpxTopixQuote
from risklens.market_indices import SameDayIndexCache


class _StubIndexSource:
    def __init__(self, *, fail_symbols: set[str] | None = None) -> None:
        self.fail_symbols = set(fail_symbols or ())

    def close(self, ticker: str, start: str, end: str) -> pd.Series:
        if ticker in self.fail_symbols:
            raise RuntimeError(f"unavailable: {ticker}")
        dates = pd.bdate_range(end="2026-12-25", periods=40)
        bases = {
            "^IXIC": 19000.0,
            "^GSPC": 5900.0,
            "^N225": 38500.0,
            "^TOPX": 2700.0,
        }
        base = bases.get(ticker, 1000.0)
        steps = np.linspace(0.0, 0.04, len(dates))
        if ticker == "^N225":
            # Last day down (-1.0%) to test negative sign handling
            vals = base * (1.0 + steps)
            vals[-1] = vals[-2] * 0.99
        else:
            vals = base * (1.0 + steps)
        return pd.Series(vals, index=dates, name=ticker)


def test_build_market_index_strip_computes_daily_close_change_and_30d_sparkline() -> None:
    """4指数（NASDAQ・S&P 500・日経平均・TOPIX）の日次終値・前日比%・30日スパークラインを算出できること。"""
    src = _StubIndexSource()
    data = build_market_index_strip(src, start="2026-10-01", end="2026-12-30")

    assert data["basis"] == "daily_close"
    assert data["sparkline_days"] == 30
    assert [x["key"] for x in data["indices"]] == ["sp500", "nasdaq", "nikkei", "topix"]
    assert [x["label"] for x in data["indices"]] == ["S&P 500", "NASDAQ", "日経平均", "TOPIX"]

    by_key = {x["key"]: x for x in data["indices"]}
    for item in data["indices"]:
        assert item["available"] is True
        assert item["last_close"] is not None and item["last_close"] > 0.0
        assert item["as_of"] == "2026-12-25"
        assert len(item["sparkline"]) == 30
        assert item["status_label"] is None
        assert item["reason_label"] is None

    assert by_key["nasdaq"]["change_pct"] > 0.0
    assert by_key["nikkei"]["change_pct"] == pytest.approx(-0.01, abs=1e-9)


def test_build_market_index_strip_marks_unavailable_without_zero_fill() -> None:
    """取得できない指数は『取得不可』とし、0や推定値で埋めないこと。"""
    src = _StubIndexSource(fail_symbols={"^TOPX"})
    data = build_market_index_strip(src, start="2026-10-01", end="2026-12-30")
    by_key = {x["key"]: x for x in data["indices"]}

    assert by_key["nasdaq"]["available"] is True
    assert by_key["sp500"]["available"] is True
    assert by_key["nikkei"]["available"] is True

    topix = by_key["topix"]
    assert topix["available"] is False
    assert topix["last_close"] is None
    assert topix["change_pct"] is None
    assert topix["as_of"] is None
    assert topix["sparkline"] == []
    assert topix["status_label"] == "取得不可"
    assert topix["reason_label"] == "通信失敗"


def test_dashboard_server_market_indices_endpoint_and_html_mobile_2col_rules() -> None:
    """GET /api/market-indices 応答および HTML の4指数・390px 2列×2行ルールを検証。"""
    src = _StubIndexSource(fail_symbols={"^IXIC", "^GSPC", "^N225", "^TOPX"})
    server = create_dashboard_server(
        host="127.0.0.1",
        port=0,
        index_source=src,
        holdings_store_path=None,
    )
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{port}"
    try:
        with urllib.request.urlopen(f"{base}/api/market-indices", timeout=5) as resp:
            assert resp.status == 200
            body = json.loads(resp.read().decode("utf-8"))
        assert len(body["indices"]) == 4
        assert all(item["available"] is False and item["status_label"] == "取得不可" for item in body["indices"])
        assert all(item["last_close"] is None and item["sparkline"] == [] for item in body["indices"])

        with urllib.request.urlopen(f"{base}/", timeout=5) as resp:
            html = resp.read().decode("utf-8")
        for marker in (
            'id="marketIndexStrip"',
            "Live close",
            "S&amp;P 500",
            "NASDAQ",
            "Nikkei 225",
            "TOPIX",
            "Equity Curve",
            "Concentration",
            "/api/market-indices",
            ".index-strip { grid-template-columns: repeat(2, minmax(0, 1fr));",
        ):
            assert marker in html
        strip_html = html[html.index('id="marketIndexStrip"') :]
        assert strip_html.index("S&amp;P 500") < strip_html.index("NASDAQ") < strip_html.index("Nikkei 225") < strip_html.index("TOPIX")
        assert "linear-gradient" not in html
        assert "backdrop-filter" not in html
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=3)


def test_dashboard_server_wires_jpx_topix_and_same_day_index_cache() -> None:
    """GET /api/market-indices が market_indices.fetch_market_index_strip + SameDayIndexCache 経由で JPX TOPIX を返しキャッシュすること。"""
    src = _StubIndexSource(fail_symbols={"^TOPX"})
    calls = {"topix": 0}

    def _stub_jpx_topix() -> JpxTopixQuote:
        calls["topix"] += 1
        return JpxTopixQuote(
            available=True,
            symbol="TOPIX",
            market_name="TOPIX",
            last_close=2780.5,
            change_points=23.5,
            change_pct=0.0085237577,
            change_pct_points=0.85,
            fetched_at="2026-12-25T15:30:00+09:00",
        )

    server = create_dashboard_server(
        host="127.0.0.1",
        port=0,
        index_source=src,
        topix_fetcher=_stub_jpx_topix,
        holdings_store_path=None,
    )
    assert isinstance(server._index_strip_cache, SameDayIndexCache)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{port}"
    try:
        with urllib.request.urlopen(f"{base}/api/market-indices", timeout=5) as resp:
            assert resp.status == 200
            first = json.loads(resp.read().decode("utf-8"))
        with urllib.request.urlopen(f"{base}/api/market-indices", timeout=5) as resp:
            assert resp.status == 200
            second = json.loads(resp.read().decode("utf-8"))

        assert first["cache_hit"] is False
        assert second["cache_hit"] is True
        assert calls["topix"] == 1

        by_key = {x["key"]: x for x in first["indices"]}
        topix = by_key["topix"]
        assert topix["available"] is True
        assert topix["source"] == "jpx"
        assert topix["last_close"] == pytest.approx(2780.5)
        assert topix["change_pct"] == pytest.approx(0.0085237577)
        assert topix["sparkline"] == []

        for key in ("sp500", "nasdaq", "nikkei"):
            assert by_key[key]["available"] is True
            assert len(by_key[key]["sparkline"]) == 30
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=3)
