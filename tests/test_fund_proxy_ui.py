"""Tests for Task 3: Fund proxy (`指数近似` badge + benchmark & separated unmapped fund warning)."""

from __future__ import annotations

import json
from pathlib import Path
import threading
import urllib.request

from risklens.dashboard_server import build_dashboard_payload, create_dashboard_server
from risklens.fund_proxy import Benchmark
from risklens.local_loader import LocalHoldingsSnapshot, LocalPortfolioBundle
from risklens.shock import AssetClass, DataMode, HoldingInput


def _make_bundle_with_funds() -> LocalPortfolioBundle:
    snap = LocalHoldingsSnapshot(
        holdings=(
            HoldingInput("AAPL", "Apple", AssetClass.US_EQUITY, 3000.0),
            HoldingInput("FUND-CASH-1", "eMAXIS Slim 米国株式(S&P500)", AssetClass.JPY_CASH, 400_000.0),
            HoldingInput("FUND-CASH-2", "未設定アクティブ投信", AssetClass.JPY_CASH, 150_000.0),
        ),
        usdjpy=150.0,
        valuation_as_of="2026-12-26 15:30 JST",
        data_mode=DataMode.LOCAL,
        source_path=Path("local_data/mock.csv"),
        warnings=(),
    )
    return LocalPortfolioBundle(
        holdings_snapshot=snap,
        price_bundle=None,
        effective_usdjpy=150.0,
        effective_as_of="2026-12-26 15:30 JST",
        warnings=(),
    )


def test_dashboard_payload_separates_mapped_fund_proxy_and_unmapped_fund_warning() -> None:
    """指数近似の投信は『指数近似』バッジ＋連動指数名、未設定投信は分離＋警告で返ること。"""
    bundle = _make_bundle_with_funds()
    mapping = {"eMAXIS Slim 米国株式(S&P500)": Benchmark("^GSPC", currency="USD", fx_hedged=False)}
    payload = build_dashboard_payload(mode="local", local_bundle=bundle, fund_mapping=mapping)

    fp = payload["fund_proxy"]
    assert fp["has_funds"] is True
    assert len(fp["approximations"]) == 1
    assert fp["approximations"][0]["badge"] == "指数近似"
    assert fp["approximations"][0]["benchmark"] == "^GSPC"
    assert fp["approximations"][0]["is_approximation"] is True

    assert len(fp["unmapped_funds"]) == 1
    assert fp["unmapped_funds"][0]["symbol"] == "FUND-CASH-2"
    assert "除外" in fp["unmapped_funds"][0]["warning"]


def test_dashboard_server_exposes_fund_proxy_payload_and_ui_markers() -> None:
    """GET /api/dashboard?mode=local と / HTML に投信近似・未設定警告の要素があること。"""
    bundle = _make_bundle_with_funds()
    mapping = {"eMAXIS Slim 米国株式(S&P500)": "^GSPC"}
    server = create_dashboard_server(
        host="127.0.0.1",
        port=0,
        local_bundle=bundle,
        fund_mapping=mapping,
        holdings_store_path=None,
    )
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{port}"
    try:
        with urllib.request.urlopen(f"{base}/api/dashboard?mode=local", timeout=5) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        assert body["fund_proxy"]["has_funds"] is True
        assert body["fund_proxy"]["approximations"][0]["benchmark"] == "^GSPC"
        assert len(body["fund_proxy"]["unmapped_funds"]) == 1

        with urllib.request.urlopen(f"{base}/", timeout=5) as resp:
            html = resp.read().decode("utf-8")
        for marker in (
            'id="cardFundProxy"',
            "Index proxy",
            "Benchmark:",
            "Unmapped Funds",
        ):
            assert marker in html
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=3)
