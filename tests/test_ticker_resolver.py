"""Tests for server-side company name / Japanese name / ticker resolution on /history and /api/stock-detail."""
from __future__ import annotations

from datetime import date
import json
import threading
import urllib.error
import urllib.parse
import urllib.request
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
import pytest

from risklens.dashboard_server import build_stock_detail_payload, create_dashboard_server
from risklens.prices import FX
from risklens.ticker_resolver import (
    AmbiguousTickerError,
    TickerNotFoundError,
    TickerResolutionError,
    resolve_ticker,
)


class _StubSearchProvider:
    def __init__(self, table: Mapping[str, Sequence[Mapping[str, Any]]]) -> None:
        self.table = dict(table)
        self.calls: list[str] = []

    def search(self, query: str, *, max_results: int = 10) -> Sequence[Mapping[str, Any]]:
        self.calls.append(query)
        return self.table.get(query, [])


class _StubPriceSource:
    def close(self, ticker: str, start: str, end: str) -> pd.Series:
        dates = pd.bdate_range(end="2026-12-25", periods=280)
        if ticker == FX:
            return pd.Series(np.full(len(dates), 150.0, dtype="float64"), index=dates, name=FX)
        seed = sum(ord(ch) for ch in ticker)
        rng = np.random.default_rng(seed)
        base = 5000.0 if ticker.endswith(".T") else 120.0
        vals = base * np.exp(np.cumsum(rng.normal(0.0005, 0.015, len(dates))))
        return pd.Series(vals, index=dates, name=ticker)


class _StubValuationSource:
    def current(self, ticker: str):
        return date(2026, 12, 25), {
            "per": 30.0 if ticker == "NVDA" else 18.0,
            "provider_per": 25.0,
            "pbr": 5.0,
            "psr": 4.0,
            "dividend_yield_pct": 1.2,
            "fcf_yield_pct": 2.5,
        }

    def history(self, ticker: str):
        return {
            "per": {
                date(2025, 12, 31): 22.0,
                date(2026, 3, 31): 24.0,
                date(2026, 6, 30): 26.0,
                date(2026, 9, 30): 28.0,
            }
        }


def _http_get(url: str) -> tuple[int, dict[str, str], Any]:
    try:
        with urllib.request.urlopen(url, timeout=5) as resp:
            headers = {k.lower(): v for k, v in resp.headers.items()}
            return resp.status, headers, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as err:
        headers = {k.lower(): v for k, v in err.headers.items()}
        return err.code, headers, json.loads(err.read().decode("utf-8"))


def test_resolve_ticker_aliases_codes_and_direct_symbols_without_network() -> None:
    """主要エイリアス・東証4桁コード・ティッカー・DEMOが検索APIを呼ばずに即時変換されること。"""
    stub_search = _StubSearchProvider({})

    # NVIDIA variants
    for q in ("NVIDIA", "nvidia", "エヌビディア", "NVIDIA Corporation", "NVDA", "ｎｖｄａ"):
        res = resolve_ticker(q, search_provider=stub_search)
        assert res.symbol == "NVDA"

    # Fujikura variants
    for q in ("フジクラ", "株式会社フジクラ", "Fujikura", "5803", "５８０３", "5803.T"):
        res = resolve_ticker(q, search_provider=stub_search)
        assert res.symbol == "5803.T"

    # Apple & existing DEMO / 7203.T
    for q in ("Apple", "アップル", "AAPL"):
        assert resolve_ticker(q, search_provider=stub_search).symbol == "AAPL"
    assert resolve_ticker("7203.T", search_provider=stub_search).symbol == "7203.T"
    assert resolve_ticker("DEMO", search_provider=stub_search).symbol == "DEMO"

    # Alias and direct resolutions must never invoke external search API
    assert stub_search.calls == []


def test_resolve_ticker_yahoo_search_single_ambiguous_and_not_found() -> None:
    """辞書外の会社名は検索APIを使い、単一一致は確定・複数候補はAmbiguousTickerError・未一致は分かりやすいエラーを返すこと。"""
    stub_search = _StubSearchProvider(
        {
            "Shopify": [
                {"symbol": "SHOP", "shortname": "Shopify Inc.", "exchDisp": "NASDAQ", "quoteType": "EQUITY"},
                {"symbol": "SHOP.TO", "shortname": "SHOPIFY INC", "exchDisp": "Toronto", "quoteType": "EQUITY"},
            ],
            "Mitsubishi": [
                {"symbol": "8058.T", "shortname": "Mitsubishi Corporation", "exchDisp": "Tokyo", "quoteType": "EQUITY"},
                {"symbol": "7011.T", "shortname": "Mitsubishi Heavy Industries", "exchDisp": "Tokyo", "quoteType": "EQUITY"},
                {"symbol": "8306.T", "shortname": "Mitsubishi UFJ Financial", "exchDisp": "Tokyo", "quoteType": "EQUITY"},
            ],
            "存在しない架空会社XYZ": [],
        }
    )

    # Single supported US/TSE match after filtering out .TO
    res = resolve_ticker("Shopify", search_provider=stub_search)
    assert res.symbol == "SHOP"
    assert res.source == "yahoo_search"

    # Multiple candidates -> never silently guess
    with pytest.raises(AmbiguousTickerError) as exc_info:
        resolve_ticker("Mitsubishi", search_provider=stub_search)
    assert exc_info.value.error_code == "ambiguous_ticker"
    assert [c.symbol for c in exc_info.value.candidates] == ["8058.T", "7011.T", "8306.T"]

    # Non-existent name -> clear Japanese error
    with pytest.raises(TickerNotFoundError, match="一致する銘柄が見つかりませんでした"):
        resolve_ticker("存在しない架空会社XYZ", search_provider=stub_search)

    # Empty input -> clear error
    with pytest.raises(TickerResolutionError, match="入力してください"):
        resolve_ticker("   ", search_provider=stub_search)


def test_http_history_and_stock_detail_return_identical_results_for_name_jp_and_ticker() -> None:
    """/history と /api/stock-detail で NVIDIA=エヌビディア=NVDA、フジクラ=5803=5803.T が完全一致し、曖昧・不存在も正しく応答すること。"""
    stub_search = _StubSearchProvider(
        {
            "Mitsubishi": [
                {"symbol": "8058.T", "shortname": "Mitsubishi Corporation", "exchDisp": "Tokyo", "quoteType": "EQUITY"},
                {"symbol": "7011.T", "shortname": "Mitsubishi Heavy Industries", "exchDisp": "Tokyo", "quoteType": "EQUITY"},
            ],
            "存在しない銘柄テスト": [],
        }
    )
    server = create_dashboard_server(
        host="127.0.0.1",
        port=0,
        market_source=_StubPriceSource(),
        valuation_source=_StubValuationSource(),
        holdings_store_path=None,
        ticker_search_provider=stub_search,
    )
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{port}"
    try:
        # 1. NVIDIA / エヌビディア / NVDA -> identical /history and /api/stock-detail
        nvda_histories = []
        nvda_details = []
        for q in ("NVIDIA", "エヌビディア", "NVDA"):
            enc = urllib.parse.quote(q)
            st_h, hdr_h, body_h = _http_get(f"{base}/history?ticker={enc}")
            assert st_h == 200
            assert hdr_h.get("x-resolved-ticker") == "NVDA"
            nvda_histories.append(body_h)

            st_d, hdr_d, body_d = _http_get(f"{base}/api/stock-detail?ticker={enc}")
            assert st_d == 200
            assert hdr_d.get("x-resolved-ticker") == "NVDA"
            assert body_d["ticker"] == "NVDA"
            nvda_details.append((body_d["stretch"], body_d["valuation"]))

        assert nvda_histories[0] == nvda_histories[1] == nvda_histories[2]
        assert nvda_details[0] == nvda_details[1] == nvda_details[2]

        # 2. フジクラ / 5803 / 5803.T -> identical /history and /api/stock-detail
        fuji_histories = []
        fuji_details = []
        for q in ("フジクラ", "5803", "5803.T"):
            enc = urllib.parse.quote(q)
            st_h, hdr_h, body_h = _http_get(f"{base}/history?ticker={enc}")
            assert st_h == 200
            assert hdr_h.get("x-resolved-ticker") == "5803.T"
            fuji_histories.append(body_h)

            st_d, hdr_d, body_d = _http_get(f"{base}/api/stock-detail?ticker={enc}")
            assert st_d == 200
            assert hdr_d.get("x-resolved-ticker") == "5803.T"
            assert body_d["ticker"] == "5803.T"
            fuji_details.append((body_d["stretch"], body_d["valuation"]))

        assert fuji_histories[0] == fuji_histories[1] == fuji_histories[2]
        assert fuji_details[0] == fuji_details[1] == fuji_details[2]

        # 3. Multiple candidates -> 400 + candidates list on both endpoints
        for ep in ("/history", "/api/stock-detail"):
            st, _, body = _http_get(f"{base}{ep}?ticker=Mitsubishi")
            assert st == 400
            assert body["error_code"] == "ambiguous_ticker"
            assert [c["symbol"] for c in body["candidates"]] == ["8058.T", "7011.T"]

        # 4. Non-existent name -> 400 + clear Japanese error message
        enc_missing = urllib.parse.quote("存在しない銘柄テスト")
        st_m, _, body_m = _http_get(f"{base}/history?ticker={enc_missing}")
        assert st_m == 400
        assert body_m["error_code"] == "ticker_not_found"
        assert "一致する銘柄が見つかりませんでした" in body_m["error"]

        # 5. Charts HTML removes maxlength="10" and includes examples + candidate container
        with urllib.request.urlopen(f"{base}/charts", timeout=5) as resp:
            html = resp.read().decode("utf-8")
        assert 'maxlength="10"' not in html
        assert "NVIDIA・フジクラ・NVDA・5803.T" in html
        assert 'id="candidatesBox"' in html
        assert "X-Resolved-Ticker" in html
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=3)


def test_build_stock_detail_payload_resolves_company_name_directly() -> None:
    """build_stock_detail_payload 単体呼び出しでも会社名変換が機能すること。"""
    data = build_stock_detail_payload(
        "エヌビディア",
        price_source=_StubPriceSource(),
        valuation_source=_StubValuationSource(),
    )
    assert data["ticker"] == "NVDA"
    assert data["query"] == "エヌビディア"
    assert data["stretch"]["rsi14"]["status"] == "ok"
