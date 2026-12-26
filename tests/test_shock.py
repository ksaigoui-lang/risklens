"""Automated tests for Stage 1 shock scenario engine and local HTTP API."""

from __future__ import annotations

import json
import math
import threading
import urllib.error
import urllib.request
from typing import Any

import pytest

from risklens.shock import (
    AssetClass,
    DataMode,
    HoldingInput,
    InvalidHoldingError,
    InvalidShockInputError,
    MissingFxRateError,
    SHOCK_PRESETS,
    ShockScenario,
    calculate_shock,
    get_demo_portfolio,
)
from risklens.shock_server import create_server


# ---------------------------------------------------------------------------
# 1. Mandatory calculation & verification tests
# ---------------------------------------------------------------------------


def test_mandatory_verification_example_us600k_jp400k() -> None:
    """検算例: 米株60万円・国内株40万円、米株-10%・国内株0%・ドル円-5%
    => 米株要因 -60,000円、為替要因 -30,000円、交差項 +3,000円、合計 -87,000円
    """
    holdings = [
        HoldingInput(
            symbol="US-TEST",
            name="テスト米国株",
            asset_class=AssetClass.US_EQUITY,
            market_value_native=4000.0,  # $4,000 * 150 JPY/USD = 600,000 JPY
        ),
        HoldingInput(
            symbol="JP-TEST",
            name="テスト国内株",
            asset_class=AssetClass.JP_EQUITY,
            market_value_native=400000.0,
        ),
    ]
    scenario = ShockScenario(
        us_equity_shock=-0.10,
        jp_equity_shock=0.0,
        fx_shock=-0.05,
        label="米株-10%＋ドル円-5%",
    )

    result = calculate_shock(holdings, scenario, usdjpy=150.0, data_mode=DataMode.LOCAL)

    assert result.total_base_value_jpy == pytest.approx(1_000_000.0, abs=1e-9)
    assert result.total_local_equity_pnl_jpy == pytest.approx(-60_000.0, abs=1e-9)
    assert result.total_fx_pnl_jpy == pytest.approx(-30_000.0, abs=1e-9)
    assert result.total_cross_term_pnl_jpy == pytest.approx(3_000.0, abs=1e-9)
    assert result.total_pnl_jpy == pytest.approx(-87_000.0, abs=1e-9)
    assert result.total_post_shock_value_jpy == pytest.approx(913_000.0, abs=1e-9)
    # Internal rate unit is decimal: -87,000 / 1,000,000 = -0.087 (-8.7%)
    assert result.total_return_jpy == pytest.approx(-0.087, abs=1e-12)

    us_row, jp_row = result.holdings
    assert us_row.base_value_jpy == pytest.approx(600_000.0, abs=1e-9)
    assert us_row.local_equity_pnl_jpy == pytest.approx(-60_000.0, abs=1e-9)
    assert us_row.fx_pnl_jpy == pytest.approx(-30_000.0, abs=1e-9)
    assert us_row.cross_term_pnl_jpy == pytest.approx(3_000.0, abs=1e-9)
    assert us_row.total_pnl_jpy == pytest.approx(-87_000.0, abs=1e-9)
    # (1 - 0.10) * (1 - 0.05) - 1 = -0.145 (-14.5%)
    assert us_row.total_return_jpy == pytest.approx(-0.145, abs=1e-12)

    assert jp_row.base_value_jpy == pytest.approx(400_000.0, abs=1e-9)
    assert jp_row.local_equity_pnl_jpy == 0.0
    assert jp_row.fx_pnl_jpy == 0.0
    assert jp_row.cross_term_pnl_jpy == 0.0
    assert jp_row.total_pnl_jpy == 0.0
    assert jp_row.total_return_jpy == 0.0


def test_all_zero_shocks_produce_zero_pnl() -> None:
    """全ショック0% -> 損益0円（全銘柄・全要因とも0）"""
    demo = get_demo_portfolio()
    scenario = ShockScenario(us_equity_shock=0.0, jp_equity_shock=0.0, fx_shock=0.0)
    result = calculate_shock(
        demo["holdings"],
        scenario,
        usdjpy=demo["usdjpy"],
        data_mode=demo["data_mode"],
        valuation_as_of=demo["valuation_as_of"],
    )

    assert result.is_demo is True
    assert result.data_mode == DataMode.DEMO
    assert result.total_local_equity_pnl_jpy == 0.0
    assert result.total_fx_pnl_jpy == 0.0
    assert result.total_cross_term_pnl_jpy == 0.0
    assert result.total_pnl_jpy == 0.0
    assert result.total_return_jpy == 0.0
    assert result.total_post_shock_value_jpy == result.total_base_value_jpy
    for h in result.holdings:
        assert h.total_pnl_jpy == 0.0
        assert h.total_return_jpy == 0.0


def test_jpy_cash_only_produces_zero_pnl() -> None:
    """円現金のみ -> 強い株・為替ショックでも損益0円（usdjpy未入力でも0で埋めず算出可）"""
    holdings = [
        HoldingInput(
            symbol="CASH",
            name="円現金",
            asset_class=AssetClass.JPY_CASH,
            market_value_native=500_000.0,
        )
    ]
    scenario = ShockScenario(us_equity_shock=-0.30, jp_equity_shock=-0.25, fx_shock=-0.15)

    res_no_fx = calculate_shock(holdings, scenario, usdjpy=None, data_mode=DataMode.LOCAL)
    assert res_no_fx.usdjpy is None  # Never filled with 0
    assert res_no_fx.total_base_value_jpy == 500_000.0
    assert res_no_fx.total_local_equity_pnl_jpy == 0.0
    assert res_no_fx.total_fx_pnl_jpy == 0.0
    assert res_no_fx.total_cross_term_pnl_jpy == 0.0
    assert res_no_fx.total_pnl_jpy == 0.0
    assert res_no_fx.total_return_jpy == 0.0
    assert res_no_fx.total_post_shock_value_jpy == 500_000.0

    res_with_fx = calculate_shock(holdings, scenario, usdjpy=150.0, data_mode=DataMode.LOCAL)
    assert res_with_fx.total_pnl_jpy == 0.0


@pytest.mark.parametrize("bad_fx", [None, 0.0, -150.0, float("nan"), float("inf")])
def test_missing_or_invalid_usdjpy_raises_error_never_fills_zero(bad_fx: Any) -> None:
    """為替欠損（USD/JPY未入力・0以下・NaN）-> 明示エラーを送出しゼロで埋めない"""
    holdings = [
        HoldingInput(
            symbol="US-1",
            name="米国株A",
            asset_class=AssetClass.US_EQUITY,
            market_value_native=1000.0,
        )
    ]
    scenario = ShockScenario(us_equity_shock=-0.10, jp_equity_shock=0.0, fx_shock=-0.05)

    with pytest.raises(MissingFxRateError):
        calculate_shock(holdings, scenario, usdjpy=bad_fx, data_mode=DataMode.LOCAL)


def test_missing_fx_shock_raises_error_never_fills_zero() -> None:
    """USD/JPY変化率の欠損（None/NaN）も明示エラーとし、0で埋めない"""
    holdings = [
        HoldingInput(
            symbol="US-1",
            name="米国株A",
            asset_class=AssetClass.US_EQUITY,
            market_value_native=1000.0,
        )
    ]
    with pytest.raises(InvalidShockInputError):
        calculate_shock(
            holdings,
            ShockScenario(us_equity_shock=-0.10, jp_equity_shock=0.0, fx_shock=None),
            usdjpy=150.0,
        )
    with pytest.raises(InvalidShockInputError):
        calculate_shock(
            holdings,
            ShockScenario(us_equity_shock=-0.10, jp_equity_shock=0.0, fx_shock=float("nan")),
            usdjpy=150.0,
        )


def test_us_equity_only_case() -> None:
    """米株のみのケース: 現地株・為替・交差項すべてが正しく計算される"""
    holdings = [
        HoldingInput("US-A", "米株A", AssetClass.US_EQUITY, 2000.0),  # 300,000 JPY @ 150
        HoldingInput("US-B", "米株B", AssetClass.US_EQUITY, 1000.0),  # 150,000 JPY @ 150
    ]
    scenario = ShockScenario(us_equity_shock=-0.10, jp_equity_shock=-0.20, fx_shock=-0.05)
    result = calculate_shock(holdings, scenario, usdjpy=150.0)

    # JP shock must not leak into US equity
    assert result.total_base_value_jpy == pytest.approx(450_000.0, abs=1e-9)
    assert result.total_local_equity_pnl_jpy == pytest.approx(-45_000.0, abs=1e-9)
    assert result.total_fx_pnl_jpy == pytest.approx(-22_500.0, abs=1e-9)
    assert result.total_cross_term_pnl_jpy == pytest.approx(2_250.0, abs=1e-9)
    assert result.total_pnl_jpy == pytest.approx(-65_250.0, abs=1e-9)
    assert result.total_return_jpy == pytest.approx(-0.145, abs=1e-12)


def test_jp_equity_only_case() -> None:
    """国内株のみのケース: 現地要因のみ適用、為替要因・交差項は0円（間接為替影響を含めない）"""
    holdings = [
        HoldingInput("JP-A", "国内株A", AssetClass.JP_EQUITY, 300_000.0),
        HoldingInput("JP-B", "国内株B", AssetClass.JP_EQUITY, 200_000.0),
    ]
    scenario = ShockScenario(us_equity_shock=-0.15, jp_equity_shock=-0.08, fx_shock=-0.10)
    result = calculate_shock(holdings, scenario, usdjpy=None)

    assert result.usdjpy is None
    assert result.total_base_value_jpy == pytest.approx(500_000.0, abs=1e-9)
    assert result.total_local_equity_pnl_jpy == pytest.approx(-40_000.0, abs=1e-9)
    assert result.total_fx_pnl_jpy == 0.0
    assert result.total_cross_term_pnl_jpy == 0.0
    assert result.total_pnl_jpy == pytest.approx(-40_000.0, abs=1e-9)
    assert result.total_return_jpy == pytest.approx(-0.08, abs=1e-12)


def test_per_holding_sums_match_portfolio_totals() -> None:
    """銘柄別合計と全体損益（基準額・各要因・合計・試算後額）が厳密一致すること"""
    holdings = [
        HoldingInput("US-1", "米株1", AssetClass.US_EQUITY, 1234.56),
        HoldingInput("US-2", "米株2", AssetClass.US_EQUITY, 2765.44),
        HoldingInput("JP-1", "国内株1", AssetClass.JP_EQUITY, 333_333.0),
        HoldingInput("JP-2", "国内株2", AssetClass.JP_EQUITY, 166_667.0),
        HoldingInput("CASH-1", "円現金", AssetClass.JPY_CASH, 250_000.0),
    ]
    scenario = ShockScenario(us_equity_shock=-0.125, jp_equity_shock=-0.042, fx_shock=-0.063)
    result = calculate_shock(holdings, scenario, usdjpy=153.25)

    assert math.fsum(h.base_value_jpy for h in result.holdings) == pytest.approx(
        result.total_base_value_jpy, abs=1e-9
    )
    assert math.fsum(h.local_equity_pnl_jpy for h in result.holdings) == pytest.approx(
        result.total_local_equity_pnl_jpy, abs=1e-9
    )
    assert math.fsum(h.fx_pnl_jpy for h in result.holdings) == pytest.approx(
        result.total_fx_pnl_jpy, abs=1e-9
    )
    assert math.fsum(h.cross_term_pnl_jpy for h in result.holdings) == pytest.approx(
        result.total_cross_term_pnl_jpy, abs=1e-9
    )
    assert math.fsum(h.total_pnl_jpy for h in result.holdings) == pytest.approx(
        result.total_pnl_jpy, abs=1e-9
    )
    assert math.fsum(h.post_shock_value_jpy for h in result.holdings) == pytest.approx(
        result.total_post_shock_value_jpy, abs=1e-9
    )
    assert (
        result.total_local_equity_pnl_jpy
        + result.total_fx_pnl_jpy
        + result.total_cross_term_pnl_jpy
    ) == pytest.approx(result.total_pnl_jpy, abs=1e-9)
    for h in result.holdings:
        assert (
            h.local_equity_pnl_jpy + h.fx_pnl_jpy + h.cross_term_pnl_jpy
        ) == pytest.approx(h.total_pnl_jpy, abs=1e-9)


def test_demo_portfolio_under_stress_preset_matches_verification_numbers() -> None:
    """合成デモデータ＋プリセット（米株-10%＋ドル円-5%）で検算値（-87,000円）と一致"""
    demo = get_demo_portfolio()
    preset = next(p for p in SHOCK_PRESETS if p.preset_id == "us_down10_fx_down5")
    scenario = ShockScenario(
        us_equity_shock=preset.us_equity_shock,
        jp_equity_shock=preset.jp_equity_shock,
        fx_shock=preset.fx_shock,
        label=preset.label,
    )
    result = calculate_shock(
        demo["holdings"],
        scenario,
        usdjpy=demo["usdjpy"],
        data_mode=demo["data_mode"],
        valuation_as_of=demo["valuation_as_of"],
    )

    assert result.is_demo is True
    assert result.total_base_value_jpy == pytest.approx(1_200_000.0, abs=1e-9)
    assert result.total_local_equity_pnl_jpy == pytest.approx(-60_000.0, abs=1e-9)
    assert result.total_fx_pnl_jpy == pytest.approx(-30_000.0, abs=1e-9)
    assert result.total_cross_term_pnl_jpy == pytest.approx(3_000.0, abs=1e-9)
    assert result.total_pnl_jpy == pytest.approx(-87_000.0, abs=1e-9)
    assert result.total_return_jpy == pytest.approx(-87_000.0 / 1_200_000.0, abs=1e-12)


def test_invalid_holdings_and_out_of_range_shocks_raise() -> None:
    with pytest.raises(InvalidHoldingError):
        calculate_shock([], ShockScenario(), usdjpy=150.0)
    with pytest.raises(InvalidHoldingError):
        calculate_shock(
            [HoldingInput("JP-1", "国内株", AssetClass.JP_EQUITY, -100.0)],
            ShockScenario(),
            usdjpy=150.0,
        )
    with pytest.raises(InvalidShockInputError):
        calculate_shock(
            [HoldingInput("JP-1", "国内株", AssetClass.JP_EQUITY, 100_000.0)],
            ShockScenario(us_equity_shock=0.0, jp_equity_shock=-1.05, fx_shock=0.0),
            usdjpy=150.0,
        )


# ---------------------------------------------------------------------------
# 2. Local HTTP server & API integration tests (127.0.0.1 only)
# ---------------------------------------------------------------------------


def test_server_refuses_non_loopback_host() -> None:
    """外部公開を防ぐため 0.0.0.0 等の非ループバックバインドを拒否する"""
    with pytest.raises(ValueError, match="ループバック"):
        create_server(host="0.0.0.0", port=0)


@pytest.fixture(scope="module")
def local_server_url():
    server = create_server(host="127.0.0.1", port=0)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{port}"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def test_http_initial_and_html_endpoints(local_server_url: str) -> None:
    with urllib.request.urlopen(f"{local_server_url}/") as resp:
        assert resp.status == 200
        html = resp.read().decode("utf-8")
        assert "合成デモデータ表示中" in html
        assert "米株-10%＋ドル円-5%" in html
        assert "事実・基準値" in html
        assert "仮定に基づく試算" in html

    with urllib.request.urlopen(f"{local_server_url}/api/initial") as resp:
        assert resp.status == 200
        data = json.loads(resp.read().decode("utf-8"))
        assert data["initial_result"]["is_demo"] is True
        assert data["initial_result"]["scenario"]["us_equity_shock"] == 0.0
        assert data["initial_result"]["scenario"]["jp_equity_shock"] == 0.0
        assert data["initial_result"]["scenario"]["fx_shock"] == 0.0
        assert data["initial_result"]["summary"]["total_pnl_jpy"] == 0.0
        preset_ids = {p["preset_id"] for p in data["presets"]}
        assert "us_down10_fx_down5" in preset_ids


def test_http_calculate_success_and_missing_fx_400(local_server_url: str) -> None:
    def _post(payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        body = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            f"{local_server_url}/api/calculate",
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req) as resp:
                return resp.status, json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as err:
            return err.code, json.loads(err.read().decode("utf-8"))

    # Valid stress case (matches mandatory verification example)
    status, data = _post(
        {
            "data_mode": "local",
            "valuation_as_of": "2026-12-27 00:10 JST",
            "usdjpy": 150.0,
            "shocks": {
                "us_equity_shock": -0.10,
                "jp_equity_shock": 0.0,
                "fx_shock": -0.05,
                "label": "米株-10%＋ドル円-5%",
            },
            "holdings": [
                {"symbol": "US1", "name": "米株", "asset_class": "us_equity", "market_value_native": 4000},
                {"symbol": "JP1", "name": "国内株", "asset_class": "jp_equity", "market_value_native": 400000},
            ],
        }
    )
    assert status == 200
    assert data["is_demo"] is False
    assert data["summary"]["total_local_equity_pnl_jpy"] == pytest.approx(-60_000.0)
    assert data["summary"]["total_fx_pnl_jpy"] == pytest.approx(-30_000.0)
    assert data["summary"]["total_cross_term_pnl_jpy"] == pytest.approx(3_000.0)
    assert data["summary"]["total_pnl_jpy"] == pytest.approx(-87_000.0)
    assert data["summary"]["total_return_jpy"] == pytest.approx(-0.087)

    # Missing USD/JPY with US stock => HTTP 400 (must NOT return 0 PnL)
    err_status, err_data = _post(
        {
            "data_mode": "local",
            "usdjpy": None,
            "shocks": {"us_equity_shock": -0.10, "jp_equity_shock": 0.0, "fx_shock": -0.05},
            "holdings": [
                {"symbol": "US1", "name": "米株", "asset_class": "us_equity", "market_value_native": 4000},
            ],
        }
    )
    assert err_status == 400
    assert err_data["error_code"] == "missing_fx_rate"
    assert "summary" not in err_data
