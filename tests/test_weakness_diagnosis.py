"""Tests for Task 2: rule-based portfolio weakness diagnosis & what-if VaR simulations."""
from __future__ import annotations

import json
import re

import numpy as np
import pandas as pd
import pytest

from risklens.client_profiles import PAST_DATA_DISCLAIMER
from risklens.jpy_returns import (
    AlignedJpyReturnPanel,
    ReturnDefinition,
    SeriesNature,
    build_jpy_return_panel,
    generate_demo_price_history,
)
from risklens.shock import AssetClass, HoldingInput, get_demo_portfolio
from risklens.weakness_diagnosis import (
    FORBIDDEN_ADVICE_WORDS,
    DiagnosisThresholds,
    diagnose_portfolio_weaknesses,
    diagnosis_report_to_dict,
    render_weakness_diagnosis_markdown,
    simulate_add_jpy_asset,
    simulate_for_finding,
    simulate_halve_top_holding,
)


def _make_panel_from_returns(
    holdings: list[HoldingInput],
    returns_map: dict[str, np.ndarray],
    *,
    usdjpy: float = 150.0,
) -> AlignedJpyReturnPanel:
    """Build an exact AlignedJpyReturnPanel directly from deterministic synthetic daily returns."""
    n = len(next(iter(returns_map.values())))
    dates = pd.bdate_range("2025-01-06", periods=n, freq="B")
    df = pd.DataFrame({sym: np.asarray(arr, dtype="float64") for sym, arr in returns_map.items()}, index=dates)

    base_jpy: dict[str, float] = {}
    for h in holdings:
        if h.asset_class == AssetClass.US_EQUITY:
            base_jpy[h.symbol] = float(h.market_value_native) * float(usdjpy)
        else:
            base_jpy[h.symbol] = float(h.market_value_native)
    total_jpy = float(sum(base_jpy.values()))
    weights = {sym: val / total_jpy for sym, val in base_jpy.items()}

    w_vec = np.array([weights[c] for c in df.columns], dtype="float64")
    port_ret = pd.Series(
        np.einsum("ij,j->i", df.to_numpy(dtype="float64"), w_vec),
        index=dates,
        name="portfolio_jpy_return",
        dtype="float64",
    )
    port_pnl = port_ret * total_jpy
    port_loss = -port_pnl
    zeros_df = pd.DataFrame(0.0, index=dates, columns=df.columns, dtype="float64")
    return AlignedJpyReturnPanel(
        returns_df=df,
        local_returns_df=df.copy(),
        fx_returns=None,
        cross_term_df=zeros_df,
        portfolio_returns=port_ret,
        portfolio_pnl_jpy=port_pnl,
        portfolio_loss_jpy=port_loss,
        weights=weights,
        base_values_jpy=base_jpy,
        total_base_value_jpy=total_jpy,
        n_observations=n,
        start_date=str(dates[0].date()),
        end_date=str(dates[-1].date()),
        raw_calendar_days=n,
        dropped_missing_days=0,
        return_definition=ReturnDefinition.SIMPLE,
        fx_hedged=False,
        series_nature=SeriesNature.HYPOTHETICAL_CONSTANT_WEIGHT,
        series_nature_label="定数ウェイト仮想試算",
        history_source_label="合成テスト系列",
        is_synthetic_history=True,
        warnings=(),
    )


def _orthogonal_equal_vol_returns(n: int = 240, k: int = 4, daily_vol: float = 0.01) -> list[np.ndarray]:
    """Generate k zero-mean series with exact sample correlation == 0 and equal sample std."""
    t = np.arange(n, dtype="float64")
    basis = [
        np.sin(2.0 * np.pi * (m + 1) * t / float(n))
        for m in range(k)
    ]
    out: list[np.ndarray] = []
    for vec in basis:
        v = vec - float(np.mean(vec))
        v = v / float(np.std(v, ddof=1)) * daily_vol
        out.append(v)
    return out


def test_single_stock_100pct_ranks_concentration_first_and_halving_reduces_var() -> None:
    """検算例1・3: 1銘柄100%では集中度診断が最上位に出ること、かつ半分シミュレーションでVaRが半減すること。"""
    rng = np.random.default_rng(101)
    bench = rng.normal(0.0, 0.012, size=250)
    stock = 1.5 * bench + rng.normal(0.0, 0.005, size=250)

    holdings = [
        HoldingInput(
            symbol="AAPL",
            name="合成単独米国テック株",
            asset_class=AssetClass.US_EQUITY,
            market_value_native=10_000.0,
        )
    ]
    panel = _make_panel_from_returns(holdings, {"AAPL": stock}, usdjpy=150.0)
    bench_series = pd.Series(bench, index=panel.returns_df.index, name="nasdaq")

    report = diagnose_portfolio_weaknesses(
        holdings,
        panel=panel,
        nasdaq_jpy_returns=bench_series,
    )

    assert len(report.findings) >= 1
    # Even though currency_bias (100% USD), sector_bias (100% IT), and high_beta (~1.5) all fire,
    # concentration MUST be ranked #1.
    assert report.findings[0].rule_id == "concentration"
    assert report.summary_metrics["top1_weight"] == pytest.approx(1.0, abs=1e-12)
    assert report.summary_metrics["hhi"] == pytest.approx(1.0, abs=1e-12)

    # Mandatory check: halving the top holding reduces 95% VaR (exact 50% reduction for 1-stock)
    sim = simulate_halve_top_holding(panel, holdings)
    assert sim.baseline_var_jpy > 0.0
    assert sim.simulated_var_jpy < sim.baseline_var_jpy
    assert sim.delta_var_jpy < 0.0
    assert sim.simulated_var_jpy == pytest.approx(0.5 * sim.baseline_var_jpy, rel=1e-12)


def test_equal_weight_four_stocks_zero_correlation_triggers_no_concentration_diagnosis() -> None:
    """検算例2: 等金額4銘柄・相関ゼロの合成ポートフォリオでは集中度診断・高相関診断が出ないこと。"""
    series_list = _orthogonal_equal_vol_returns(n=240, k=4, daily_vol=0.012)
    holdings = [
        HoldingInput(symbol=f"JP-{i}", name=f"合成国内銘柄{i}", asset_class=AssetClass.JP_EQUITY, market_value_native=250_000.0)
        for i in range(1, 5)
    ]
    panel = _make_panel_from_returns(
        holdings,
        {f"JP-{i}": series_list[i - 1] for i in range(1, 5)},
    )
    sector_map = {"JP-1": "食品", "JP-2": "輸送用機器", "JP-3": "電気機器", "JP-4": "医薬品"}

    report = diagnose_portfolio_weaknesses(
        holdings,
        panel=panel,
        sector_map=sector_map,
    )

    rule_ids = {f.rule_id for f in report.findings}
    assert "concentration" not in rule_ids
    assert "high_correlation_pair" not in rule_ids
    assert "currency_bias" not in rule_ids
    assert "sector_bias" not in rule_ids
    assert "risk_contribution_gap" not in rule_ids
    assert report.summary_metrics["top1_weight"] == pytest.approx(0.25, abs=1e-12)
    assert report.summary_metrics["top3_weight"] == pytest.approx(0.75, abs=1e-12)
    assert report.summary_metrics["hhi"] == pytest.approx(0.25, abs=1e-12)


def test_halve_top_holding_and_add_jpy_asset_reduce_var_on_demo_portfolio() -> None:
    """検算例3（複数銘柄）: 合成デモポートフォリオで上位銘柄半減・円建て資産+10%の双方でVaRが低下すること。"""
    demo = get_demo_portfolio()
    px, fx = generate_demo_price_history()
    panel = build_jpy_return_panel(
        demo["holdings"], px, usdjpy_spot=demo["usdjpy"], usdjpy_history=fx
    )

    sim_halve = simulate_halve_top_holding(panel, demo["holdings"])
    assert sim_halve.simulated_var_jpy < sim_halve.baseline_var_jpy
    assert sim_halve.delta_var_jpy < 0.0
    assert sim_halve.disclaimer == PAST_DATA_DISCLAIMER

    sim_jpy = simulate_add_jpy_asset(panel, demo["holdings"], delta_jpy_weight=0.10, reduce_usd_only=True)
    assert sim_jpy.simulated_var_jpy < sim_jpy.baseline_var_jpy
    assert sim_jpy.delta_var_jpy < 0.0


def test_all_six_rules_trigger_and_pass_strict_format_and_non_advisory_wording_checks() -> None:
    """6ルール全てが発火する合成ポートフォリオで、事実(数字)＋解釈形式・推奨表現ゼロ・免責文言を検証する。"""
    rng = np.random.default_rng(2026)
    n = 250
    nasdaq = rng.normal(0.0, 0.014, size=n)
    nikkei = rng.normal(0.0, 0.011, size=n)

    # Asset A (high beta to NASDAQ & Nikkei, 30% weight)
    r_a = 2.2 * nasdaq + 1.6 * nikkei + rng.normal(0.0, 0.012, size=n)
    # Asset B (highly correlated with A & higher vol, 40% weight -> concentration + currency + sector + corr + RC gap)
    r_b = 1.25 * r_a + rng.normal(0.0, 0.004, size=n)
    # Asset C (low vol JP equity, 20% weight)
    r_c = 0.25 * nikkei + rng.normal(0.0, 0.002, size=n)
    # Asset D (JPY cash, 10% weight)
    r_d = np.zeros(n, dtype="float64")

    holdings = [
        HoldingInput(symbol="US-A", name="合成米株A", asset_class=AssetClass.US_EQUITY, market_value_native=2_000.0),
        HoldingInput(symbol="US-B", name="合成米株B", asset_class=AssetClass.US_EQUITY, market_value_native=2_666.6667),
        HoldingInput(symbol="JP-C", name="合成日本株C", asset_class=AssetClass.JP_EQUITY, market_value_native=200_000.0),
        HoldingInput(symbol="CASH", name="円現金", asset_class=AssetClass.JPY_CASH, market_value_native=100_000.0),
    ]
    panel = _make_panel_from_returns(
        holdings,
        {"US-A": r_a, "US-B": r_b, "JP-C": r_c, "CASH": r_d},
        usdjpy=150.0,
    )
    nasdaq_s = pd.Series(nasdaq, index=panel.returns_df.index)
    nikkei_s = pd.Series(nikkei, index=panel.returns_df.index)

    report = diagnose_portfolio_weaknesses(
        holdings,
        panel=panel,
        sector_map={"US-A": "情報技術", "US-B": "情報技術", "JP-C": "食品"},
        nasdaq_jpy_returns=nasdaq_s,
        nikkei_jpy_returns=nikkei_s,
    )

    fired = {f.rule_id for f in report.findings}
    assert fired == {
        "concentration",
        "currency_bias",
        "sector_bias",
        "high_beta",
        "risk_contribution_gap",
        "high_correlation_pair",
    }
    assert len(report.simulations) == 6
    assert report.disclaimer == PAST_DATA_DISCLAIMER

    # Every finding must contain concrete numbers in `fact` and past-data framing in `interpretation`
    for f in report.findings:
        assert re.search(r"\d", f.fact), f"fact に数値が含まれていません: {f.rule_id}"
        assert "過去データ" in f.interpretation, f"interpretation に過去データの限定がありません: {f.rule_id}"

        # Each finding can be dispatched individually to simulate_for_finding
        sim = simulate_for_finding(f, panel, holdings)
        assert sim.rule_id == f.rule_id
        assert sim.n_observations == n
        assert sim.disclaimer == PAST_DATA_DISCLAIMER

    # Strict non-advisory language audit over the ENTIRE serialized report
    serialized = json.dumps(diagnosis_report_to_dict(report), ensure_ascii=False)
    for forbidden in FORBIDDEN_ADVICE_WORDS:
        assert forbidden not in serialized, f"推奨表現 {forbidden!r} が診断テキストに含まれています"


def test_unknown_sectors_and_zero_variance_cash_only_are_handled_gracefully() -> None:
    """セクター未判定銘柄で誤検知しないこと、および円現金100%（分散ゼロ）で未定義を安全に扱うこと。"""
    n = 60
    holdings_cash = [
        HoldingInput(symbol="CASH", name="円現金", asset_class=AssetClass.JPY_CASH, market_value_native=1_000_000.0)
    ]
    panel_cash = _make_panel_from_returns(holdings_cash, {"CASH": np.zeros(n, dtype="float64")})

    report_cash = diagnose_portfolio_weaknesses(holdings_cash, panel=panel_cash)
    assert report_cash.summary_metrics["risk_contribution_defined"] is False
    assert all(f.rule_id != "risk_contribution_gap" for f in report_cash.findings)
    assert all(f.rule_id != "sector_bias" for f in report_cash.findings)
    assert all(f.rule_id != "currency_bias" for f in report_cash.findings)

    # Unknown equity tickers (not in sector_map or KNOWN_TICKER_SECTORS) do not fabricate a sector bias
    series_list = _orthogonal_equal_vol_returns(n=120, k=4, daily_vol=0.01)
    holdings_unknown = [
        HoldingInput(symbol=f"UNK-{i}", name=f"未知銘柄{i}", asset_class=AssetClass.JP_EQUITY, market_value_native=250_000.0)
        for i in range(1, 5)
    ]
    panel_unk = _make_panel_from_returns(
        holdings_unknown,
        {f"UNK-{i}": series_list[i - 1] for i in range(1, 5)},
    )
    report_unk = diagnose_portfolio_weaknesses(holdings_unknown, panel=panel_unk)
    assert report_unk.summary_metrics["classified_sector_weight"] == pytest.approx(0.0, abs=1e-12)
    assert report_unk.summary_metrics["unclassified_equity_weight"] == pytest.approx(1.0, abs=1e-12)
    assert all(f.rule_id != "sector_bias" for f in report_unk.findings)


def test_benchmark_beta_accuracy_for_nasdaq_and_nikkei() -> None:
    """対NASDAQ・対日経225のbetaが標本共分散/分散と一致し、低betaでは発火しないこと。"""
    rng = np.random.default_rng(77)
    n = 200
    nasdaq = rng.normal(0.0, 0.015, size=n)
    nikkei = rng.normal(0.0, 0.012, size=n)
    # Construct exact low-beta (0.5 vs nasdaq) and high-beta (1.45 vs nikkei)
    low_port = 0.5 * nasdaq
    high_port = 1.45 * nikkei

    h_low = [HoldingInput(symbol="LOW", name="低ベータ合成", asset_class=AssetClass.JP_EQUITY, market_value_native=1_000_000.0)]
    p_low = _make_panel_from_returns(h_low, {"LOW": low_port})
    rep_low = diagnose_portfolio_weaknesses(
        h_low,
        panel=p_low,
        nasdaq_jpy_returns=pd.Series(nasdaq, index=p_low.returns_df.index),
    )
    assert rep_low.summary_metrics["beta_nasdaq"] == pytest.approx(0.5, abs=1e-12)
    assert all(f.rule_id != "high_beta" for f in rep_low.findings)

    h_high = [HoldingInput(symbol="HIGH", name="高ベータ合成", asset_class=AssetClass.JP_EQUITY, market_value_native=1_000_000.0)]
    p_high = _make_panel_from_returns(h_high, {"HIGH": high_port})
    rep_high = diagnose_portfolio_weaknesses(
        h_high,
        panel=p_high,
        nikkei_jpy_returns=pd.Series(nikkei, index=p_high.returns_df.index),
    )
    assert rep_high.summary_metrics["beta_nikkei"] == pytest.approx(1.45, abs=1e-12)
    assert any(f.rule_id == "high_beta" for f in rep_high.findings)


def test_diagnosis_without_return_panel_evaluates_structural_rules_with_custom_thresholds() -> None:
    """価格履歴パネル未指定でも構造ルール（集中度・通貨・セクター）が動作し、しきい値変更が反映されること。"""
    holdings = [
        HoldingInput(symbol="AAPL", name="合成米国テック", asset_class=AssetClass.US_EQUITY, market_value_native=4_000.0),
        HoldingInput(symbol="7203.T", name="合成国内自動車", asset_class=AssetClass.JP_EQUITY, market_value_native=400_000.0),
    ]
    report = diagnose_portfolio_weaknesses(
        holdings,
        usdjpy=150.0,
        thresholds=DiagnosisThresholds(top1_warn=0.50, usd_share_warn=0.55, sector_share_warn=0.50),
    )
    fired = {f.rule_id for f in report.findings}
    assert fired == {"concentration", "currency_bias", "sector_bias"}
    assert report.simulations == ()
    assert report.summary_metrics["usd_share"] == pytest.approx(0.60, abs=1e-12)
    assert report.summary_metrics["top_sector"] == "情報技術"
    assert report.disclaimer == PAST_DATA_DISCLAIMER


def test_diagnosis_handles_fund_proxy_excluded_and_reordered_holdings_and_markdown_export() -> None:
    """fund_proxy で未設定投信が除外・並び順が異なっても銘柄対応がずれず、Markdown出力に推奨表現が含まれないこと。"""
    from risklens.fund_proxy import Benchmark, fund_risk
    from risklens.prices import FX
    from risklens.report_export import render_risk_report_markdown
    from risklens.risk_metrics import compute_historical_risk_report, historical_risk_to_dict
    from risklens.shock import DataMode, ShockScenario, calculate_shock, result_to_dict

    rng = np.random.default_rng(303)
    n = 60
    idx = pd.bdate_range("2025-01-06", periods=n, freq="B")
    gspc_px = 5000.0 * np.cumprod(1.0 + rng.normal(0.0, 0.018, size=n))
    jp_px = 2000.0 * np.cumprod(1.0 + rng.normal(0.0, 0.004, size=n))
    fx_px = 150.0 * np.cumprod(1.0 + rng.normal(0.0, 0.006, size=n))

    class _Src:
        def close(self, ticker: str, start: str, end: str) -> pd.Series:
            mapping = {"^GSPC": gspc_px, "7203.T": jp_px, FX: fx_px}
            return pd.Series(mapping[ticker], index=idx, dtype="float64")

    # Include an unmapped fund (excluded by fund_risk) AND pass holdings in different order later
    fund_usd = HoldingInput("FUND-CASH-1", "合成米国S&P500投信", AssetClass.JPY_CASH, 700_000.0)
    fund_unmapped = HoldingInput("FUND-CASH-2", "未設定合成バランス投信", AssetClass.JPY_CASH, 200_000.0)
    jp_stock = HoldingInput("7203.T", "合成国内株", AssetClass.JP_EQUITY, 300_000.0)

    fr = fund_risk(
        [fund_usd, fund_unmapped, jp_stock],
        {"合成米国S&P500投信": Benchmark("^GSPC", currency="USD", fx_hedged=False)},
        str(idx[0].date()),
        str((idx[-1] + pd.Timedelta(days=1)).date()),
        source=_Src(),
        usdjpy_spot=150.0,
        is_synthetic_history=True,
    )
    assert fr.panel is not None
    assert len(fr.excluded_funds) == 1

    # Pass holdings in reversed order including the excluded fund
    report = diagnose_portfolio_weaknesses(
        [jp_stock, fund_unmapped, fund_usd],
        panel=fr.panel,
    )
    # Mapped unhedged USD fund (70% of active panel) is recognized as USD exposure & top holding
    assert report.summary_metrics["top1_symbol"] == "FUND-CASH-1"
    assert report.summary_metrics["usd_share"] == pytest.approx(0.70, abs=1e-12)
    assert report.summary_metrics["max_rc_gap_symbol"] == "FUND-CASH-1"
    assert any(f.rule_id == "currency_bias" for f in report.findings)
    assert any(f.rule_id == "concentration" for f in report.findings)

    # Standalone & integrated Markdown rendering
    diag_md = render_weakness_diagnosis_markdown(report)
    assert "事実" in diag_md
    assert "解釈" in diag_md
    assert PAST_DATA_DISCLAIMER in diag_md

    demo = get_demo_portfolio()
    px, fx = generate_demo_price_history()
    shock_res = calculate_shock(
        demo["holdings"],
        ShockScenario(us_equity_shock=-0.10, jp_equity_shock=0.0, fx_shock=-0.05),
        usdjpy=demo["usdjpy"],
        data_mode=DataMode.DEMO,
    )
    hist_rep = compute_historical_risk_report(
        demo["holdings"], px, usdjpy_spot=demo["usdjpy"], usdjpy_history=fx, shock_result=shock_res
    )
    full_md = render_risk_report_markdown(
        result_to_dict(shock_res),
        historical_risk_to_dict(hist_rep),
        customer_name="合成顧客A（架空）",
        include_customer_name=True,
        weakness_diagnosis_dict=diagnosis_report_to_dict(report),
    )
    assert "## 8. ポートフォリオ弱点診断と改善シミュレーション" in full_md
    assert PAST_DATA_DISCLAIMER in full_md
    section8_md = full_md.split("## 8. ポートフォリオ弱点診断と改善シミュレーション", 1)[1]
    for forbidden in FORBIDDEN_ADVICE_WORDS:
        assert forbidden not in diag_md
        assert forbidden not in section8_md


