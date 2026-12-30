"""Tests for Task 1: Unified Dashboard Home payload, exact cross-checks, market mode, and loopback guard."""

from __future__ import annotations

import json
import threading
import urllib.error
import urllib.request
from typing import Any

import numpy as np
import pandas as pd
import pytest

from risklens.comparison import compare
from risklens.comparison_data import INDICES, demo_levels
from risklens.dashboard_server import build_dashboard_payload, create_dashboard_server
from risklens.prices import FX, PriceError
from risklens.shock import SHOCK_PRESETS, ShockScenario, calculate_shock, get_demo_portfolio
from risklens.shock_server import build_initial_payload


class _StubDashboardMarketSource:
    """Offline deterministic PriceSource supplying equities, ^IXIC, ^N225, and USDJPY=X."""

    def __init__(self, n_days: int = 320, *, fail: bool = False) -> None:
        self.fail = fail
        rng = np.random.default_rng(20261228)
        dates = pd.bdate_range(end="2026-12-25", periods=n_days)
        g = rng.normal(0.0003, 0.009, size=n_days)
        us_f = g + rng.normal(0.0, 0.005, size=n_days)
        jp_f = 0.7 * g + rng.normal(0.0, 0.005, size=n_days)
        fx_r = rng.normal(0.0001, 0.004, size=n_days)

        def _path(r: np.ndarray, p0: float) -> pd.Series:
            return pd.Series(p0 * np.exp(np.cumsum(r)), index=dates, dtype=float)

        self.series: dict[str, pd.Series] = {
            FX: _path(fx_r, 150.0),
            "^IXIC": _path(us_f, 18000.0),
            "^N225": _path(jp_f, 39000.0),
            "AAPL": _path(1.1 * us_f + rng.normal(0.0, 0.007, size=n_days), 220.0),
            "MSFT": _path(0.95 * us_f + rng.normal(0.0, 0.006, size=n_days), 420.0),
            "7203.T": _path(1.05 * jp_f + rng.normal(0.0, 0.007, size=n_days), 2800.0),
            "6758.T": _path(0.9 * jp_f + rng.normal(0.0, 0.008, size=n_days), 3100.0),
        }

    def close(self, ticker: str, start: str, end: str) -> pd.Series:
        if self.fail:
            raise PriceError("offline stub error")
        if ticker not in self.series:
            raise PriceError(f"unknown stub ticker: {ticker}")
        s = self.series[ticker]
        return s.loc[(s.index >= start) & (s.index < end)]


def test_demo_dashboard_exact_verification_matches_existing_shock_and_var_es() -> None:
    """検算: 合成デモの総額・95%/99% VaR/ES・リスク寄与度・ショック損失が既存画面と完全一致すること。"""
    dash = build_dashboard_payload(mode="demo")
    existing = build_initial_payload()
    ex_hr = existing["historical_risk"]

    # Mode metadata
    assert dash["view_mode"] == "demo"
    assert dash["mode_badge"] == "合成デモ"
    assert dash["is_demo"] is True
    assert dash["is_real_holdings"] is False

    # 1. Portfolio total matches existing initial_result (1,200,000 JPY)
    assert dash["portfolio"]["total_base_value_jpy"] == pytest.approx(1_200_000.0, abs=1e-9)
    assert dash["portfolio"]["total_base_value_jpy"] == pytest.approx(
        existing["initial_result"]["summary"]["total_base_value_jpy"], abs=1e-9
    )

    # 2. 95% and 99% VaR / ES (JPY & rate) match existing shock_server bit-for-bit
    for key in ("var_es_95", "var_es_99"):
        for field in ("var_jpy", "es_jpy", "var_rate", "es_rate", "n_observations", "tail_obs_count"):
            assert dash[key][field] == pytest.approx(ex_hr[key][field], abs=1e-12)
        assert dash[key]["es_jpy"] >= dash[key]["var_jpy"]

    # 3. Risk contribution shares and rankings match existing shock_server
    ex_by_sym = {h["symbol"]: h for h in ex_hr["risk_contribution"]["holdings"]}
    dash_top = dash["risk_contribution"]["top_holdings"]
    assert len(dash_top) == 5
    assert dash_top[0]["risk_rank"] == 1
    for item in dash_top:
        ref = ex_by_sym[item["symbol"]]
        assert item["risk_contribution_share"] == pytest.approx(ref["risk_contribution_share"], abs=1e-12)
        assert item["risk_rank"] == ref["risk_rank"]

    # 4. Shock preset (US -10%, FX -5%) matches direct calculate_shock & verification example (-87,000 JPY)
    demo = get_demo_portfolio()
    preset = next(p for p in SHOCK_PRESETS if p.preset_id == "us_down10_fx_down5")
    ref_shock = calculate_shock(
        demo["holdings"],
        ShockScenario(preset.us_equity_shock, preset.jp_equity_shock, preset.fx_shock, preset.label),
        usdjpy=demo["usdjpy"],
        data_mode=demo["data_mode"],
        valuation_as_of=demo["valuation_as_of"],
    )
    sp = dash["shock_preset"]["summary"]
    assert sp["total_local_equity_pnl_jpy"] == pytest.approx(-60_000.0, abs=1e-9)
    assert sp["total_fx_pnl_jpy"] == pytest.approx(-30_000.0, abs=1e-9)
    assert sp["total_cross_term_pnl_jpy"] == pytest.approx(3_000.0, abs=1e-9)
    assert sp["total_pnl_jpy"] == pytest.approx(-87_000.0, abs=1e-9)
    assert sp["total_pnl_jpy"] == pytest.approx(ref_shock.total_pnl_jpy, abs=1e-9)
    assert sp["total_return_jpy"] == pytest.approx(-87_000.0 / 1_200_000.0, abs=1e-12)

    # 5. Benchmark beta matches comparison.compare on demo_levels()
    lv = demo_levels()
    rets = lv.pct_change(fill_method=None).iloc[1:]
    assets = rets.drop(columns=INDICES)
    ref_cmp = compare(
        pd.DataFrame({"PORTFOLIO": assets.mean(axis=1), "REF": assets.iloc[:, 0]}),
        rets[INDICES],
    )
    bb = dash["benchmark_beta"]
    assert bb["is_available"] is True
    assert bb["nasdaq_beta"] == pytest.approx(ref_cmp["metrics"]["PORTFOLIO"]["beta"]["^IXIC"], abs=1e-12)
    assert bb["nikkei_beta"] == pytest.approx(ref_cmp["metrics"]["PORTFOLIO"]["beta"]["^N225"], abs=1e-12)


def test_market_mode_dashboard_computes_all_cards_from_real_price_source() -> None:
    """実価格モード切替: 全カード（総額・VaR/ES・リスク寄与度・NASDAQ/日経225 beta・ショック）が算出されること。"""
    src = _StubDashboardMarketSource(n_days=320)
    dash = build_dashboard_payload(
        mode="market",
        tickers="AAPL,MSFT,7203.T,6758.T",
        source=src,
        start="2025-01-01",
        end="2026-12-26",
    )

    assert dash["view_mode"] == "market"
    assert dash["mode_badge"] == "実価格"
    assert dash["is_demo"] is False
    assert dash["is_real_holdings"] is False
    assert dash["portfolio"]["total_base_value_jpy"] == pytest.approx(1_000_000.0, abs=1e-6)
    assert dash["var_es_95"]["n_observations"] == 250
    assert dash["var_es_95"]["es_jpy"] >= dash["var_es_95"]["var_jpy"] > 0.0
    assert dash["var_es_99"]["es_jpy"] >= dash["var_es_99"]["var_jpy"] > 0.0
    assert dash["risk_contribution"]["is_defined"] is True
    assert len(dash["risk_contribution"]["top_holdings"]) == 4

    # 2 US stocks (500,000 JPY total) under US -10%, FX -5%:
    # local -50,000, fx -25,000, cross +2,500 => total -72,500 JPY
    sp = dash["shock_preset"]["summary"]
    assert sp["total_local_equity_pnl_jpy"] == pytest.approx(-50_000.0, abs=1e-6)
    assert sp["total_fx_pnl_jpy"] == pytest.approx(-25_000.0, abs=1e-6)
    assert sp["total_cross_term_pnl_jpy"] == pytest.approx(2_500.0, abs=1e-6)
    assert sp["total_pnl_jpy"] == pytest.approx(-72_500.0, abs=1e-6)

    # Benchmark beta computed directly from market portfolio returns vs ^IXIC & ^N225
    bb = dash["benchmark_beta"]
    assert bb["is_available"] is True
    assert bb["basis"] == "market_portfolio_jpy"
    assert np.isfinite(bb["nasdaq_beta"]) and bb["nasdaq_beta"] > 0.0
    assert np.isfinite(bb["nikkei_beta"]) and bb["nikkei_beta"] > 0.0


def test_dashboard_server_loopback_guard_and_http_endpoints() -> None:
    """ループバック限定・Host検証・HTML/API 応答・実価格エラー時の400応答を検証。"""
    with pytest.raises(ValueError, match="ループバック"):
        create_dashboard_server(host="0.0.0.0", port=0)

    src = _StubDashboardMarketSource(n_days=320)
    server = create_dashboard_server(host="127.0.0.1", port=0, market_source=src)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{port}"
    try:
        # HTML home page includes all 6 cards and Fact/Assumption markers
        with urllib.request.urlopen(f"{base}/", timeout=5) as resp:
            assert resp.status == 200
            html = resp.read().decode("utf-8")
        for marker in (
            'id="cardTotal"',
            'id="cardShockPreset"',
            'id="cardVar95"',
            'id="cardVar99"',
            'id="cardRiskContrib"',
            'id="cardBeta"',
            'id="modeBadge"',
            "Synthetic demo",
            "Live prices",
            "Assumption",
            "将来の予測や投資推奨ではありません",
        ):
            assert marker in html

        # Demo JSON API
        with urllib.request.urlopen(f"{base}/api/dashboard?mode=demo", timeout=5) as resp:
            demo_data = json.loads(resp.read().decode("utf-8"))
        assert demo_data["portfolio"]["total_base_value_jpy"] == pytest.approx(1_200_000.0)
        assert demo_data["shock_preset"]["summary"]["total_pnl_jpy"] == pytest.approx(-87_000.0)
        assert demo_data["scenarios"]["baseline"]["summary"]["total_pnl_jpy"] == pytest.approx(0.0)
        assert demo_data["scenarios"]["us_down10"]["summary"]["total_pnl_jpy"] == pytest.approx(-60_000.0)
        assert demo_data["scenarios"]["fx_down5"]["summary"]["total_pnl_jpy"] == pytest.approx(-30_000.0)
        assert len(demo_data["sparkline"]) == 24
        assert demo_data["sparkline"][-1] == pytest.approx(1_200_000.0, abs=1.0)

        # Market JSON API
        with urllib.request.urlopen(
            f"{base}/api/dashboard?mode=market&tickers=AAPL,MSFT,7203.T,6758.T", timeout=5
        ) as resp:
            mkt_data = json.loads(resp.read().decode("utf-8"))
        assert mkt_data["view_mode"] == "market"
        assert mkt_data["benchmark_beta"]["is_available"] is True

        # Non-loopback Host header rejected with 403
        bad_host_req = urllib.request.Request(f"{base}/api/dashboard?mode=demo")
        bad_host_req.add_header("Host", "evil.example:8765")
        with pytest.raises(urllib.error.HTTPError) as exc_info:
            urllib.request.urlopen(bad_host_req, timeout=5)
        assert exc_info.value.code == 403
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=3)


def test_dashboard_server_market_error_returns_400_without_silent_fallback() -> None:
    """実価格取得失敗時に合成デモへ暗黙フォールバックせず HTTP 400 を返すこと。"""
    fail_src = _StubDashboardMarketSource(fail=True)
    server = create_dashboard_server(host="127.0.0.1", port=0, market_source=fail_src)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{port}"
    try:
        with pytest.raises(urllib.error.HTTPError) as exc_info:
            urllib.request.urlopen(f"{base}/api/dashboard?mode=market", timeout=5)
        assert exc_info.value.code == 400
        err: dict[str, Any] = json.loads(exc_info.value.read().decode("utf-8"))
        assert "offline stub error" in err["message"]
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=3)
