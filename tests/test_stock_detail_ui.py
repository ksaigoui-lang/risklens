"""Tests for Task 2: Stock detail stretch gauges & valuation historical distribution UI wiring."""

from __future__ import annotations

from datetime import date
import json
import threading
import urllib.request

import numpy as np
import pandas as pd
import pytest

from risklens.dashboard_server import build_stock_detail_payload, create_dashboard_server


class _StubPriceSource:
    def close(self, ticker: str, start: str, end: str) -> pd.Series:
        dates = pd.bdate_range(end="2026-12-25", periods=280)
        rng = np.random.default_rng(7)
        vals = 100.0 * np.exp(np.cumsum(rng.normal(0.0005, 0.015, len(dates))))
        return pd.Series(vals, index=dates, name=ticker)


class _StubValuationSource:
    def current(self, ticker: str):
        return date(2026, 12, 25), {
            "per": 24.5,
            "provider_per": 21.0,
            "pbr": 6.2,
            "psr": 5.8,
            "dividend_yield_pct": 0.55,
            "fcf_yield_pct": None,  # unavailable metric
        }

    def history(self, ticker: str):
        # 5 quarterly observations -> honest small-sample rank display
        return {
            "per": {
                date(2025, 9, 30): 20.0,
                date(2025, 12, 31): 22.0,
                date(2026, 3, 31): 23.0,
                date(2026, 6, 30): 26.0,
                date(2026, 9, 30): 28.0,
            },
            "pbr": {
                date(2025, 9, 30): 5.0,
                date(2025, 12, 31): 5.5,
                date(2026, 3, 31): 5.8,
                date(2026, 6, 30): 6.0,
                date(2026, 9, 30): 6.5,
            },
        }


def test_build_stock_detail_payload_demo_computes_stretch_and_marks_valuation_unavailable() -> None:
    """DEMO は stretch の4指標を算出し、公開財務データのない valuation は null + 理由を返すこと。"""
    data = build_stock_detail_payload("DEMO")
    assert data["ticker"] == "DEMO"
    assert data["is_demo"] is True
    for k in ("rsi14", "sma200_gap_pct", "percent_b", "z20"):
        assert data["stretch"][k]["status"] == "ok"
        assert data["stretch"][k]["value"] is not None
    for k in ("per", "provider_per", "pbr", "psr", "dividend_yield_pct", "fcf_yield_pct"):
        assert data["valuation"]["metrics"][k]["value"] is None
        assert "合成デモ" in data["valuation"]["metrics"][k]["status"]


def test_build_stock_detail_payload_real_connects_stretch_and_5quarter_valuation() -> None:
    """実銘柄で stretch 4指標と valuation 6指標（5四半期履歴・取得不能指標は null+理由）を返すこと。"""
    data = build_stock_detail_payload(
        "AAPL",
        price_source=_StubPriceSource(),
        valuation_source=_StubValuationSource(),
    )
    assert data["ticker"] == "AAPL"
    assert data["is_demo"] is False
    for k in ("rsi14", "sma200_gap_pct", "percent_b", "z20"):
        assert data["stretch"][k]["status"] == "ok"

    per = data["valuation"]["metrics"]["per"]
    assert per["value"] == pytest.approx(24.5)
    assert per["status"] == "ok"
    assert per["history_count"] == 5
    assert per["percentile"] == pytest.approx(60.0)

    fcf = data["valuation"]["metrics"]["fcf_yield_pct"]
    assert fcf["value"] is None
    assert fcf["status"] == "取得不可"


def test_charts_page_and_stock_detail_api_endpoints() -> None:
    """GET /api/stock-detail および /charts HTML のゲージ・過去分布・少数四半期表記を検証。"""
    server = create_dashboard_server(
        host="127.0.0.1",
        port=0,
        market_source=_StubPriceSource(),
        valuation_source=_StubValuationSource(),
        holdings_store_path=None,
    )
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{port}"
    try:
        with urllib.request.urlopen(f"{base}/api/stock-detail?ticker=AAPL", timeout=5) as resp:
            assert resp.status == 200
            body = json.loads(resp.read().decode("utf-8"))
        assert body["stretch"]["rsi14"]["status"] == "ok"
        assert body["valuation"]["metrics"]["per"]["history_count"] == 5
        assert body["valuation"]["metrics"]["fcf_yield_pct"]["value"] is None

        with urllib.request.urlopen(f"{base}/charts", timeout=5) as resp:
            html = resp.read().decode("utf-8")
        for marker in (
            'id="stretchSection"',
            'id="valuationSection"',
            "/api/stock-detail",
            "RSI（14日）",
            "200日線乖離率",
            "ボリンジャー %B",
            "20日リターン zスコア",
            "PER（実績）",
            "PBR",
            "PSR",
            "配当利回り",
            "FCF利回り",
            "四半期中 ",
        ):
            assert marker in html
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=3)
