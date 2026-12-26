"""Automated tests for Stage 2 JPY returns, Historical VaR/ES, Risk Contribution, Sensitivity & Max Drawdown."""

from __future__ import annotations

import json
import threading
import urllib.error
import urllib.request
from typing import Any

import numpy as np
import pandas as pd
import pytest

from risklens.jpy_returns import (
    ReturnDefinition,
    SeriesNature,
    build_jpy_return_panel,
    compose_jpy_return_series,
    generate_demo_price_history,
)
from risklens.risk_metrics import (
    compute_historical_risk_report,
    compute_historical_var_es,
    compute_max_drawdown_summary,
    compute_risk_contribution,
    compute_rolling_max_drawdown,
    compute_var_sensitivity_table,
    make_ewma_weights,
)
from risklens.shock import (
    AssetClass,
    DataMode,
    HoldingInput,
    MissingFxRateError,
    ShockScenario,
    calculate_shock,
    get_demo_portfolio,
)
from risklens.shock_server import create_server


# ---------------------------------------------------------------------------
# 1. Candidate 1: JPY return series construction & asymmetric holiday alignment
# ---------------------------------------------------------------------------


def test_jpy_return_composition_and_asymmetric_holiday_prealignment() -> None:
    """Verify r_JPY = r_local + r_FX + r_local*r_FX, strict pre-alignment, and no zero-fill."""
    dates = pd.bdate_range("2026-01-05", periods=7)
    us_px = pd.Series([100.0, 110.0, np.nan, 99.0, 108.9, 108.9, 114.345], index=dates)
    jp_px = pd.Series([1000.0, 1020.0, 1030.0, 1030.0, np.nan, 1050.6, 1061.106], index=dates)
    fx_px = pd.Series([150.0, 153.0, 154.0, 145.35, 148.0, 152.6175, 151.091325], index=dates)

    holdings = [
        HoldingInput("US1", "米株", AssetClass.US_EQUITY, 4000.0),   # 600,000 JPY @ 150
        HoldingInput("JP1", "国内株", AssetClass.JP_EQUITY, 300000.0),
        HoldingInput("CASH", "円現金", AssetClass.JPY_CASH, 100000.0),
    ]
    panel = build_jpy_return_panel(
        holdings,
        {"US1": us_px, "JP1": jp_px},
        usdjpy_spot=150.0,
        usdjpy_history=fx_px,
        return_definition=ReturnDefinition.SIMPLE,
    )

    # 7 raw calendar days; day index 2 (US holiday) and day index 4 (JP holiday) dropped => 5 aligned prices => 4 returns
    assert panel.raw_calendar_days == 7
    assert panel.dropped_missing_days == 2
    assert panel.n_observations == 4
    assert panel.series_nature == SeriesNature.HYPOTHETICAL_CONSTANT_WEIGHT
    assert "実績" in panel.series_nature_label

    # Check exact day-1 formula on US1: local = +10%, fx = +2% => r_JPY = 0.10 + 0.02 + 0.002 = 0.122
    assert panel.local_returns_df["US1"].iloc[0] == pytest.approx(0.10, abs=1e-12)
    assert panel.fx_returns is not None
    assert panel.fx_returns.iloc[0] == pytest.approx(0.02, abs=1e-12)
    assert panel.cross_term_df["US1"].iloc[0] == pytest.approx(0.002, abs=1e-12)
    assert panel.returns_df["US1"].iloc[0] == pytest.approx(0.122, abs=1e-12)

    # JP1 has zero FX & cross term; CASH has 0 return on all aligned dates
    assert panel.returns_df["JP1"].iloc[0] == pytest.approx(0.02, abs=1e-12)
    assert (panel.cross_term_df["JP1"] == 0.0).all()
    assert (panel.returns_df["CASH"] == 0.0).all()

    # Weighted hypothetical portfolio return on day 1: 0.6 * 0.122 + 0.3 * 0.02 + 0.1 * 0 = 0.0792
    assert panel.portfolio_returns.iloc[0] == pytest.approx(0.0792, abs=1e-12)
    assert panel.portfolio_pnl_jpy.iloc[0] == pytest.approx(79_200.0, abs=1e-9)
    assert panel.portfolio_loss_jpy.iloc[0] == pytest.approx(-79_200.0, abs=1e-9)


def test_jpy_returns_missing_fx_raises_never_zero_fills() -> None:
    dates = pd.bdate_range("2026-01-05", periods=5)
    us_px = pd.Series([100.0, 101.0, 102.0, 103.0, 104.0], index=dates)
    holdings = [HoldingInput("US1", "米株", AssetClass.US_EQUITY, 1000.0)]

    with pytest.raises(MissingFxRateError):
        build_jpy_return_panel(holdings, {"US1": us_px}, usdjpy_spot=None, usdjpy_history=us_px)
    with pytest.raises(MissingFxRateError):
        build_jpy_return_panel(holdings, {"US1": us_px}, usdjpy_spot=150.0, usdjpy_history=None)
    with pytest.raises(MissingFxRateError):
        compose_jpy_return_series(pd.Series([0.01, -0.01], index=dates[:2]), None, AssetClass.US_EQUITY)


# ---------------------------------------------------------------------------
# 2. Candidate 2: 1-day 95% & 99% Historical VaR and ES (loss > 0)
# ---------------------------------------------------------------------------


def test_mandatory_var_es_verification_example_1_to_100() -> None:
    """検算例: 損失 1〜100円が各1回 => 95% VaR = 95円、ES = 98円"""
    rng = np.random.default_rng(42)
    losses = np.arange(1.0, 101.0)
    rng.shuffle(losses)  # Order must not affect result

    res = compute_historical_var_es(losses, base_value_jpy=1000.0, confidence_level=0.95)
    assert res.n_observations == 100
    assert res.tail_obs_count == pytest.approx(5.0, abs=1e-12)
    assert res.var_jpy == pytest.approx(95.0, abs=1e-12)
    assert res.es_jpy == pytest.approx(98.0, abs=1e-12)
    assert res.var_rate == pytest.approx(0.095, abs=1e-12)
    assert res.es_rate == pytest.approx(0.098, abs=1e-12)
    assert res.es_jpy >= res.var_jpy
    assert res.is_thin_sample is False

    # Uniform explicit weights must match equal-weight branch exactly
    res_w = compute_historical_var_es(
        losses,
        base_value_jpy=1000.0,
        confidence_level=0.95,
        weights=np.full(100, 0.01),
    )
    assert res_w.var_jpy == pytest.approx(95.0, abs=1e-12)
    assert res_w.es_jpy == pytest.approx(98.0, abs=1e-12)


def test_var_es_250_fractional_tail_and_99_thin_sample_warning() -> None:
    """250件: 95% ESは最悪12件＋13件目の半分（計12.5件）、99%は2.5件相当で薄サンプル警告"""
    losses = np.arange(1.0, 251.0)

    res95 = compute_historical_var_es(losses, base_value_jpy=10_000.0, confidence_level=0.95)
    # Ascending L_(ceil(0.95*250)) = L_(238) = 238.0
    # Worst 12 = 250..239 (sum = 12 * (250 + 239) / 2 = 2934), half of 13th worst (238) = 119 => 3053 / 12.5 = 244.24
    expected_es95 = (sum(range(239, 251)) + 0.5 * 238.0) / 12.5
    assert res95.tail_obs_count == pytest.approx(12.5, abs=1e-12)
    assert res95.var_jpy == pytest.approx(238.0, abs=1e-12)
    assert res95.es_jpy == pytest.approx(expected_es95, abs=1e-12)
    assert res95.es_jpy >= res95.var_jpy
    assert res95.is_thin_sample is False

    res99 = compute_historical_var_es(losses, base_value_jpy=10_000.0, confidence_level=0.99)
    # Worst 2 = 250, 249; half of 3rd worst (248) = 124 => (250 + 249 + 124) / 2.5 = 249.2
    expected_es99 = (250.0 + 249.0 + 0.5 * 248.0) / 2.5
    assert res99.tail_obs_count == pytest.approx(2.5, abs=1e-12)
    assert res99.var_jpy == pytest.approx(248.0, abs=1e-12)
    assert res99.es_jpy == pytest.approx(expected_es99, abs=1e-12)
    assert res99.es_jpy >= res99.var_jpy
    assert res99.is_thin_sample is True
    assert any("2.5" in w for w in res99.warnings)


@pytest.mark.parametrize("n", [5, 20, 60, 100, 250])
@pytest.mark.parametrize("alpha", [0.95, 0.99])
def test_es_always_greater_or_equal_var_across_sizes_and_weightings(n: int, alpha: float) -> None:
    """ES >= VaR must hold for all sample sizes, confidence levels, and equal/EWMA weightings."""
    rng = np.random.default_rng(1000 + n)
    # Fat-tailed Student-t losses + occasional duplicates
    losses = rng.standard_t(df=4, size=n) * 15_000.0
    losses[0] = losses[-1]

    res_eq = compute_historical_var_es(losses, base_value_jpy=1_000_000.0, confidence_level=alpha)
    assert res_eq.es_jpy >= res_eq.var_jpy
    assert res_eq.es_rate >= res_eq.var_rate

    ewma_w = make_ewma_weights(n, lam=0.94)
    res_ewma = compute_historical_var_es(
        losses,
        base_value_jpy=1_000_000.0,
        confidence_level=alpha,
        weights=ewma_w,
        ewma_lambda=0.94,
    )
    assert res_ewma.es_jpy >= res_ewma.var_jpy
    assert res_ewma.es_rate >= res_ewma.var_rate


def test_thin_observation_warning_on_short_sample_and_nan_rejection() -> None:
    """観測不足時の警告、および欠損（NaN）の0埋め禁止を確認"""
    short_losses = np.linspace(-5000.0, 15000.0, 20)
    res = compute_historical_var_es(short_losses, base_value_jpy=1_000_000.0, confidence_level=0.95)
    assert res.is_thin_sample is True
    assert len(res.warnings) >= 2  # Both n < 30 and tail_obs_count == 1.0 < 5.0

    with pytest.raises(ValueError, match="NaN"):
        compute_historical_var_es(np.array([100.0, np.nan, 200.0]), base_value_jpy=1000.0)


def test_portfolio_var_is_not_sum_of_individual_vars() -> None:
    """ポートフォリオVaRは個別銘柄VaRの合算ではなく、合成損益系列から直接算出する"""
    dates = pd.bdate_range("2026-01-05", periods=101)
    rng = np.random.default_rng(77)
    r1 = rng.normal(0.0, 0.02, 100)
    r2 = -0.7 * r1 + rng.normal(0.0, 0.01, 100)  # Strongly negatively correlated
    px1 = pd.Series(np.concatenate([[100.0], 100.0 * np.cumprod(1.0 + r1)]), index=dates)
    px2 = pd.Series(np.concatenate([[100.0], 100.0 * np.cumprod(1.0 + r2)]), index=dates)

    holdings = [
        HoldingInput("A", "資産A", AssetClass.JP_EQUITY, 500_000.0),
        HoldingInput("B", "資産B", AssetClass.JP_EQUITY, 500_000.0),
    ]
    panel = build_jpy_return_panel(
        holdings, {"A": px1, "B": px2}, usdjpy_spot=None, usdjpy_history=None
    )
    port_var = compute_historical_var_es(
        panel.portfolio_loss_jpy, base_value_jpy=panel.total_base_value_jpy, confidence_level=0.95
    ).var_jpy

    var_a = compute_historical_var_es(
        -panel.returns_df["A"] * 500_000.0, base_value_jpy=500_000.0, confidence_level=0.95
    ).var_jpy
    var_b = compute_historical_var_es(
        -panel.returns_df["B"] * 500_000.0, base_value_jpy=500_000.0, confidence_level=0.95
    ).var_jpy

    # Diversification makes portfolio VaR strictly less than sum of standalone VaRs
    assert port_var < (var_a + var_b)


# ---------------------------------------------------------------------------
# 3. Candidate 3: Risk contribution (sum=100%, negative allowed, zero-var undefined)
# ---------------------------------------------------------------------------


def test_risk_contribution_sums_to_100_percent_and_matches_covariance_formula() -> None:
    """寄与率合計100%（1.0）および w_i (Sigma w)_i / (w^T Sigma w) の直接一致を確認"""
    demo = get_demo_portfolio()
    price_map, fx_hist = generate_demo_price_history()
    panel = build_jpy_return_panel(
        demo["holdings"],
        price_map,
        usdjpy_spot=demo["usdjpy"],
        usdjpy_history=fx_hist,
    )
    rc = compute_risk_contribution(panel, demo["holdings"])

    assert rc.is_defined is True
    assert rc.undefined_reason is None
    assert rc.total_contribution_share == pytest.approx(1.0, abs=1e-12)
    shares = [h.risk_contribution_share for h in rc.holdings]
    assert all(s is not None for s in shares)
    assert sum(shares) == pytest.approx(1.0, abs=1e-12)  # type: ignore[arg-type]

    # Direct numpy matrix cross-check
    ret_mat = panel.returns_df.to_numpy()
    cov = np.cov(ret_mat, rowvar=False, ddof=1)
    w = np.array([panel.weights[c] for c in panel.returns_df.columns])
    expected_shares = (w * (cov @ w)) / float(w @ cov @ w)
    for h, exp in zip(rc.holdings, expected_shares):
        assert h.risk_contribution_share == pytest.approx(float(exp), abs=1e-12)

    # Cash holding has 0% risk contribution
    cash_row = next(h for h in rc.holdings if h.symbol == "DEMO-CASH")
    assert cash_row.risk_contribution_share == pytest.approx(0.0, abs=1e-12)


def test_risk_contribution_negative_diversifier_case() -> None:
    """負の寄与ケース: 逆相関ヘッジ資産の寄与率が負のまま出力され、合計は100%を維持"""
    dates = pd.bdate_range("2026-01-05", periods=121)
    rng = np.random.default_rng(2026)
    r_core = rng.normal(0.0, 0.015, 120)
    r_hedge = -0.85 * r_core + rng.normal(0.0, 0.002, 120)

    px_core = pd.Series(np.concatenate([[100.0], 100.0 * np.cumprod(1.0 + r_core)]), index=dates)
    px_hedge = pd.Series(np.concatenate([[100.0], 100.0 * np.cumprod(1.0 + r_hedge)]), index=dates)

    holdings = [
        HoldingInput("CORE", "主力株", AssetClass.JP_EQUITY, 800_000.0),
        HoldingInput("HEDGE", "逆相関ヘッジ", AssetClass.JP_EQUITY, 200_000.0),
    ]
    panel = build_jpy_return_panel(
        holdings, {"CORE": px_core, "HEDGE": px_hedge}, usdjpy_spot=None, usdjpy_history=None
    )
    rc = compute_risk_contribution(panel, holdings)

    assert rc.is_defined is True
    core_share = rc.holdings[0].risk_contribution_share
    hedge_share = rc.holdings[1].risk_contribution_share
    assert core_share is not None and hedge_share is not None
    assert hedge_share < 0.0, "Negative risk contribution must be preserved, never clamped to 0"
    assert core_share > 1.0
    assert (core_share + hedge_share) == pytest.approx(1.0, abs=1e-12)
    assert rc.total_contribution_share == pytest.approx(1.0, abs=1e-12)
    assert any("負のリスク寄与" in w for w in rc.warnings)


def test_risk_contribution_undefined_on_zero_variance_and_short_sample() -> None:
    """分散ゼロ時（円現金のみ・定数リターン・完全相殺）および観測1日で未定義を明示"""
    dates = pd.bdate_range("2026-01-05", periods=30)
    ref_fx = pd.Series(np.full(30, 150.0), index=dates)

    # Case 1: JPY cash only
    cash_holdings = [HoldingInput("CASH", "円現金", AssetClass.JPY_CASH, 500_000.0)]
    panel_cash = build_jpy_return_panel(
        cash_holdings, {}, usdjpy_spot=None, usdjpy_history=ref_fx
    )
    rc_cash = compute_risk_contribution(panel_cash, cash_holdings)
    assert rc_cash.is_defined is False
    assert rc_cash.undefined_reason is not None
    assert rc_cash.total_contribution_share is None
    assert all(h.risk_contribution_share is None for h in rc_cash.holdings)

    # Case 2: Perfectly offsetting 50/50 assets (zero portfolio variance)
    r = np.linspace(-0.02, 0.02, 29)
    px_pos = pd.Series(np.concatenate([[100.0], 100.0 * np.cumprod(1.0 + r)]), index=dates)
    px_neg = pd.Series(np.concatenate([[100.0], 100.0 * np.cumprod(1.0 - r)]), index=dates)
    offset_holdings = [
        HoldingInput("LONG", "資産L", AssetClass.JP_EQUITY, 500_000.0),
        HoldingInput("INV", "資産S", AssetClass.JP_EQUITY, 500_000.0),
    ]
    panel_offset = build_jpy_return_panel(
        offset_holdings, {"LONG": px_pos, "INV": px_neg}, usdjpy_spot=None, usdjpy_history=None
    )
    rc_offset = compute_risk_contribution(panel_offset, offset_holdings)
    assert rc_offset.is_defined is False
    assert rc_offset.undefined_reason is not None

    # Case 3: Single return observation (n = 1 < 2)
    short_dates = dates[:2]
    short_px = pd.Series([100.0, 102.0], index=short_dates)
    jp_holding = [HoldingInput("JP", "国内株", AssetClass.JP_EQUITY, 100_000.0)]
    panel_short = build_jpy_return_panel(
        jp_holding, {"JP": short_px}, usdjpy_spot=None, usdjpy_history=None
    )
    rc_short = compute_risk_contribution(panel_short, jp_holding)
    assert rc_short.is_defined is False
    assert rc_short.undefined_reason is not None


def test_risk_rank_is_distinct_from_shock_loss_rank() -> None:
    """リスク寄与順位（過去共分散）とショック損失額順位（仮定シナリオ）が区別されることを確認"""
    dates = pd.bdate_range("2026-01-05", periods=81)
    rng = np.random.default_rng(55)
    # High-vol domestic stock vs low-vol US stock
    r_jp = rng.normal(0.0, 0.030, 80)
    r_us = rng.normal(0.0, 0.005, 80)
    r_fx = rng.normal(0.0, 0.003, 80)
    px_jp = pd.Series(np.concatenate([[1000.0], 1000.0 * np.cumprod(1.0 + r_jp)]), index=dates)
    px_us = pd.Series(np.concatenate([[100.0], 100.0 * np.cumprod(1.0 + r_us)]), index=dates)
    px_fx = pd.Series(np.concatenate([[150.0], 150.0 * np.cumprod(1.0 + r_fx)]), index=dates)

    holdings = [
        HoldingInput("JP-HI", "高ボラ国内株", AssetClass.JP_EQUITY, 500_000.0),
        HoldingInput("US-LO", "低ボラ米国株", AssetClass.US_EQUITY, 500_000.0 / 150.0),
    ]
    shock = calculate_shock(
        holdings,
        ShockScenario(us_equity_shock=-0.10, jp_equity_shock=0.0, fx_shock=-0.05),
        usdjpy=150.0,
    )
    panel = build_jpy_return_panel(
        holdings, {"JP-HI": px_jp, "US-LO": px_us}, usdjpy_spot=150.0, usdjpy_history=px_fx
    )
    rc = compute_risk_contribution(panel, holdings, shock_result=shock)

    jp_rc = next(h for h in rc.holdings if h.symbol == "JP-HI")
    us_rc = next(h for h in rc.holdings if h.symbol == "US-LO")
    # Historical covariance risk #1 is JP-HI, while US/FX shock loss #1 is US-LO!
    assert jp_rc.risk_rank == 1
    assert jp_rc.shock_loss_rank == 2
    assert us_rc.risk_rank == 2
    assert us_rc.shock_loss_rank == 1


# ---------------------------------------------------------------------------
# 4. Candidate 5 (Reserve Queue): Window-contained Max Drawdown & Sensitivity
# ---------------------------------------------------------------------------


def test_window_contained_max_drawdown_avoids_out_of_window_peak_bug() -> None:
    """窓内完結型Max Drawdownが gs-quant 1.6.35 の窓外ピーク参照バグを踏まないことを確認"""
    dates = pd.bdate_range("2026-01-05", periods=5)
    # In window=3 ending at day 4: values are [80, 90, 95] (monotonically rising => in-window MDD MUST be 0.0!)
    # gs-quant 1.6.35 buggy formula compares 80 against out-of-window peak 120 and wrongly yields -1/3.
    prices = pd.Series([100.0, 120.0, 80.0, 90.0, 95.0], index=dates)
    mdd_w3 = compute_rolling_max_drawdown(prices, window=3)

    assert len(mdd_w3) == 3
    assert mdd_w3.iloc[0] == pytest.approx(80.0 / 120.0 - 1.0, abs=1e-12)
    assert mdd_w3.iloc[1] == pytest.approx(80.0 / 120.0 - 1.0, abs=1e-12)
    assert mdd_w3.iloc[2] == pytest.approx(0.0, abs=1e-12)

    # Full-period MDD on demo panel
    demo = get_demo_portfolio()
    price_map, fx_hist = generate_demo_price_history()
    panel = build_jpy_return_panel(
        demo["holdings"], price_map, usdjpy_spot=demo["usdjpy"], usdjpy_history=fx_hist
    )
    summary = compute_max_drawdown_summary(panel, rolling_window_days=60)
    assert -1.0 <= summary.full_period_mdd_rate <= 0.0
    assert summary.full_peak_date <= summary.full_trough_date
    assert summary.rolling_worst_mdd_rate is not None
    assert summary.rolling_worst_mdd_rate >= summary.full_period_mdd_rate - 1e-12


def test_var_sensitivity_table_axes_and_behaviors() -> None:
    """仮定感度比較表（単純/対数、窓20/60/252、等重み/EWMA、為替ヘッジ有無）を検証"""
    demo = get_demo_portfolio()
    price_map, fx_hist = generate_demo_price_history()
    rows = compute_var_sensitivity_table(
        demo["holdings"],
        price_map,
        usdjpy_spot=demo["usdjpy"],
        usdjpy_history=fx_hist,
    )
    by_id = {r.case_id: r for r in rows}
    assert set(by_id.keys()) == {
        "baseline",
        "log_return",
        "window_20d",
        "window_60d",
        "window_252d",
        "ewma_094",
        "fx_hedged",
    }
    assert by_id["baseline"].diff_var_jpy_vs_baseline == 0.0
    assert by_id["window_20d"].n_observations == 20
    assert by_id["window_20d"].is_thin_sample is True
    assert by_id["window_60d"].n_observations == 60
    assert by_id["window_60d"].is_thin_sample is True
    for r in rows:
        assert r.es_95_jpy >= r.var_95_jpy

    # Behavioral check 1: Pure-FX risk US stock => hedged VaR becomes 0 while unhedged > 0
    dates = pd.bdate_range("2026-01-05", periods=101)
    rng = np.random.default_rng(99)
    flat_us = pd.Series(np.full(101, 100.0), index=dates)
    volatile_fx = pd.Series(
        np.concatenate([[150.0], 150.0 * np.cumprod(1.0 + rng.normal(0.0, 0.015, 100))]),
        index=dates,
    )
    us_only = [HoldingInput("US1", "米株", AssetClass.US_EQUITY, 1000.0)]
    fx_sens = {
        r.case_id: r
        for r in compute_var_sensitivity_table(
            us_only, {"US1": flat_us}, usdjpy_spot=150.0, usdjpy_history=volatile_fx
        )
    }
    assert fx_sens["baseline"].var_95_jpy > 0.0
    assert fx_sens["fx_hedged"].var_95_jpy == pytest.approx(0.0, abs=1e-12)

    # Behavioral check 2: Late volatility spike => EWMA VaR exceeds equal-weight VaR
    r_calm = np.full(190, 0.0005)
    r_crash = np.array([-0.04, -0.05, -0.03, -0.06, -0.02, -0.045, -0.035, -0.055, -0.025, -0.05])
    r_all = np.concatenate([r_calm, r_crash])
    dates_201 = pd.bdate_range("2026-01-05", periods=201)
    px_spike = pd.Series(np.concatenate([[1000.0], 1000.0 * np.cumprod(1.0 + r_all)]), index=dates_201)
    jp_only = [HoldingInput("JP1", "国内株", AssetClass.JP_EQUITY, 1_000_000.0)]
    ewma_sens = {
        r.case_id: r
        for r in compute_var_sensitivity_table(
            jp_only, {"JP1": px_spike}, usdjpy_spot=None, usdjpy_history=None
        )
    }
    assert ewma_sens["ewma_094"].var_95_jpy > ewma_sens["baseline"].var_95_jpy


# ---------------------------------------------------------------------------
# 5. Candidate 4: HTTP API integration for Stage 2 historical_risk payload
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def stage2_server_url():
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


def test_http_stage2_initial_and_calculate_endpoints(stage2_server_url: str) -> None:
    """Verify /api/initial, /api/calculate, and / HTML deliver complete Stage 2 data."""
    with urllib.request.urlopen(f"{stage2_server_url}/") as resp:
        assert resp.status == 200
        html = resp.read().decode("utf-8")
        assert "過去データに基づく推定" in html
        assert "1日 95% ヒストリカル VaR" in html
        assert "銘柄別リスク寄与度" in html
        assert "仮定感度比較" in html
        assert "窓内完結型 最大ドローダウン" in html

    with urllib.request.urlopen(f"{stage2_server_url}/api/initial") as resp:
        assert resp.status == 200
        data = json.loads(resp.read().decode("utf-8"))
        hr = data["historical_risk"]
        assert hr["series_meta"]["n_observations"] == 250
        assert hr["series_meta"]["dropped_missing_days"] == 10
        assert hr["var_es_95"]["tail_obs_count"] == pytest.approx(12.5)
        assert hr["var_es_95"]["es_jpy"] >= hr["var_es_95"]["var_jpy"]
        assert hr["var_es_99"]["tail_obs_count"] == pytest.approx(2.5)
        assert hr["var_es_99"]["is_thin_sample"] is True
        assert hr["risk_contribution"]["is_defined"] is True
        assert hr["risk_contribution"]["total_contribution_share"] == pytest.approx(1.0, abs=1e-12)
        assert len(hr["sensitivity"]["rows"]) == 7
        # Every metric carries meaning, conditions, and limitations
        assert hr["var_es_95"]["meaning_var"]
        assert hr["var_es_95"]["conditions"]
        assert hr["var_es_95"]["limitations_var"]
        assert hr["risk_contribution"]["limitations"]
        assert hr["max_drawdown"]["limitations"]

    # Cash-only POST => HTTP 200 with risk_contribution undefined (zero variance)
    def _post(payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        req = urllib.request.Request(
            f"{stage2_server_url}/api/calculate",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req) as resp:
                return resp.status, json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as err:
            return err.code, json.loads(err.read().decode("utf-8"))

    status, body = _post(
        {
            "data_mode": "local",
            "usdjpy": None,
            "shocks": {"us_equity_shock": -0.10, "jp_equity_shock": 0.0, "fx_shock": -0.05},
            "holdings": [
                {"symbol": "CASH", "name": "円現金", "asset_class": "jpy_cash", "market_value_native": 500000}
            ],
        }
    )
    assert status == 200
    assert body["summary"]["total_pnl_jpy"] == 0.0
    assert body["historical_risk"]["risk_contribution"]["is_defined"] is False
    assert body["historical_risk"]["var_es_95"]["var_jpy"] == 0.0

    # Missing USD/JPY with US stock => HTTP 400 (no historical_risk or zero fill)
    err_status, err_body = _post(
        {
            "data_mode": "local",
            "usdjpy": None,
            "shocks": {"us_equity_shock": -0.10, "jp_equity_shock": 0.0, "fx_shock": -0.05},
            "holdings": [
                {"symbol": "US1", "name": "米株", "asset_class": "us_equity", "market_value_native": 4000}
            ],
        }
    )
    assert err_status == 400
    assert err_body["error_code"] == "missing_fx_rate"
    assert "historical_risk" not in err_body
