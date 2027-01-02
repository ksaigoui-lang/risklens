"""Offline unit and verification tests for concentration warnings and rebalance planner."""

from __future__ import annotations

import pytest

from risklens.network_guard import block_network
from risklens.rebalance_planner import (
    TAX_MISSING_COST_BASIS_REASON,
    HoldingTaxInfo,
    RebalancePlanError,
    WarningLevel,
    analyze_concentration_and_rebalance,
    build_rebalance_plan,
    evaluate_concentration_warnings,
)
from risklens.shock import AssetClass, HoldingInput
from risklens.trading_costs import (
    AccountType,
    BrokerageFeeSchedule,
    FeeScheduleType,
    FxFeeMode,
    FxFeeSchedule,
    RebalanceTradeInput,
    TradeSide,
    TradingCostProfile,
    estimate_rebalance_costs,
)
from risklens.weakness_diagnosis import FORBIDDEN_ADVICE_WORDS


def test_concentrated_synthetic_portfolio_triggers_all_five_warnings() -> None:
    """集中度が高い合成ポートフォリオで上位1・上位3・HHI・セクター・通貨の5項目すべてが警告されること。"""
    # Synthetic 4-stock US tech-heavy portfolio (total = 10,000 USD * 150 = 1,500,000 JPY)
    # AAPL: 60%, MSFT: 20%, NVDA: 15%, 7203.T: 5%
    # -> top1=60% (high), top3=95% (high), HHI=0.6^2+0.2^2+0.15^2+0.05^2=0.425 (caution),
    #    sector(情報技術)=95% (high), currency(USD)=95% (high)
    holdings = [
        HoldingInput("AAPL", "Apple", AssetClass.US_EQUITY, 6_000.0),
        HoldingInput("MSFT", "Microsoft", AssetClass.US_EQUITY, 2_000.0),
        HoldingInput("NVDA", "NVIDIA", AssetClass.US_EQUITY, 1_500.0),
        HoldingInput("7203.T", "トヨタ自動車", AssetClass.JP_EQUITY, 75_000.0),
    ]

    with block_network():
        report = evaluate_concentration_warnings(holdings, usdjpy=150.0)

    by_id = {w.metric_id: w for w in report.warnings}
    assert report.overall_level == WarningLevel.HIGH.value
    assert len(report.active_warnings) == 5

    assert by_id["top1"].level == WarningLevel.HIGH.value
    assert by_id["top1"].value == pytest.approx(0.60)
    assert by_id["top3"].level == WarningLevel.HIGH.value
    assert by_id["top3"].value == pytest.approx(0.95)
    assert by_id["hhi"].level == WarningLevel.CAUTION.value
    assert by_id["hhi"].value == pytest.approx(0.425)
    assert by_id["sector_bias"].level == WarningLevel.HIGH.value
    assert by_id["sector_bias"].value == pytest.approx(0.95)
    assert by_id["currency_bias"].level == WarningLevel.HIGH.value
    assert by_id["currency_bias"].value == pytest.approx(0.95)

    for item in report.warnings:
        assert "\n" not in item.interpretation
        assert len(item.interpretation) > 0


def test_diversified_synthetic_portfolio_passes_all_concentration_checks() -> None:
    """分散された合成ポートフォリオでは全5項目が水準内（ok）となること。"""
    holdings = [
        HoldingInput("AAPL", "Apple", AssetClass.US_EQUITY, 1_000.0),     # 150k (15%)
        HoldingInput("JPM", "JPMorgan", AssetClass.US_EQUITY, 1_000.0),   # 150k (15%)
        HoldingInput("JNJ", "J&J", AssetClass.US_EQUITY, 1_000.0),        # 150k (15%)
        HoldingInput("7203.T", "トヨタ", AssetClass.JP_EQUITY, 200_000.0),  # 200k (20%)
        HoldingInput("8306.T", "三菱UFJ", AssetClass.JP_EQUITY, 200_000.0), # 200k (20%)
        HoldingInput("JPY_CASH", "円現金", AssetClass.JPY_CASH, 150_000.0), # 150k (15%)
    ]
    with block_network():
        report = evaluate_concentration_warnings(holdings, usdjpy=150.0)

    assert report.overall_level == WarningLevel.OK.value
    assert report.active_warnings == ()
    assert all(w.level == WarningLevel.OK.value for w in report.warnings)


def test_rebalance_plan_trade_totals_balance_and_match_trading_costs_verification() -> None:
    """リバランス案の売却額・買付額合計が一致し、コスト試算が trading_costs.py の検算と完全一致すること。"""
    # Synthetic portfolio: 2,000,000 JPY total
    # 7203.T: 2,000,000 JPY (cost basis 1,600,000 JPY -> 20% unrealized gain)
    # Target: 7203.T 50% (1,000,000 JPY) + 8306.T 50% (1,000,000 JPY)
    # -> Sell 7203.T 1,000,000 JPY (allocated basis 800,000 JPY -> gain 200,000 JPY)
    # -> Buy  8306.T 1,000,000 JPY
    holdings = [
        HoldingInput("7203.T", "トヨタ自動車", AssetClass.JP_EQUITY, 2_000_000.0),
    ]
    target_weights = {"7203.T": 0.50, "8306.T": 0.50}
    tax_infos = {
        "7203.T": HoldingTaxInfo(
            symbol="7203.T",
            account_type=AccountType.TOKUTEI_WITHHOLDING,
            total_cost_basis_jpy=1_600_000.0,
        ),
        "8306.T": HoldingTaxInfo(
            symbol="8306.T",
            account_type=AccountType.TOKUTEI_WITHHOLDING,
        ),
    }
    profile = TradingCostProfile(
        jp_equity_fee=BrokerageFeeSchedule(schedule_type=FeeScheduleType.PERCENTAGE, rate=0.001),
        deduct_sell_fee_from_gain=False,
    )

    with block_network():
        plan = build_rebalance_plan(
            holdings,
            target_weights,
            cost_profile=profile,
            tax_infos=tax_infos,
            target_asset_classes={"8306.T": AssetClass.JP_EQUITY},
            target_names={"8306.T": "三菱UFJ"},
        )
        # Direct cross-check against trading_costs.estimate_rebalance_costs
        direct = estimate_rebalance_costs(
            [
                RebalanceTradeInput(
                    symbol="7203.T",
                    side=TradeSide.SELL,
                    trade_amount_jpy=1_000_000.0,
                    asset_class=AssetClass.JP_EQUITY,
                    account_type=AccountType.TOKUTEI_WITHHOLDING,
                    cost_basis_jpy=800_000.0,
                ),
                RebalanceTradeInput(
                    symbol="8306.T",
                    side=TradeSide.BUY,
                    trade_amount_jpy=1_000_000.0,
                    asset_class=AssetClass.JP_EQUITY,
                    account_type=AccountType.TOKUTEI_WITHHOLDING,
                ),
            ],
            profile,
        )

    assert plan.total_sell_amount_jpy == pytest.approx(1_000_000.0)
    assert plan.total_buy_amount_jpy == pytest.approx(1_000_000.0)
    assert plan.net_trade_difference_jpy == pytest.approx(0.0)
    assert plan.total_turnover_jpy == pytest.approx(2_000_000.0)
    assert plan.tax_calculation_complete is True

    # Exact identity with trading_costs.py
    assert plan.total_brokerage_fee_jpy == direct.total_brokerage_fee_jpy == 2_000.0
    assert plan.total_fx_fee_jpy == direct.total_fx_fee_jpy == 0.0
    assert plan.total_fee_jpy == direct.total_fee_jpy == 2_000.0
    assert plan.total_gross_realized_gain_jpy == direct.total_gross_realized_gain_jpy == 200_000.0
    assert plan.total_tax_jpy == direct.total_tax_jpy == 40_630.0
    assert plan.total_cost_and_tax_jpy == direct.total_cost_and_tax_jpy == 42_630.0
    assert plan.net_realized_pnl_jpy == direct.net_realized_pnl_jpy == 157_370.0


def test_rebalance_plan_us_to_jp_shift_matches_trading_costs_with_fx_fee() -> None:
    """米国株売却＋国内株買付のリバランスで売買手数料・為替手数料・税金が trading_costs.py と一致すること。"""
    # Total = 3,000,000 JPY (AAPL 20,000 USD * 150 = 3,000,000 JPY, cost basis 2,400,000 JPY)
    # Target: AAPL 50% (1,500,000 JPY) + 7203.T 50% (1,500,000 JPY)
    # Sell AAPL 1,500,000 JPY (allocated basis 1,200,000 JPY -> gain 300,000 JPY)
    #   US fee: min(1.5M * 0.495% = 7,425, 3,300) = 3,300 JPY
    #   FX fee: (1,500,000 / 150) * 0.25 = 2,500 JPY
    #   Tax: 300,000 * 20.315% = 60,945 JPY
    # Buy 7203.T 1,500,000 JPY -> JP fee: 1,500,000 * 0.1% = 1,500 JPY
    holdings = [
        HoldingInput("AAPL", "Apple", AssetClass.US_EQUITY, 20_000.0),
    ]
    profile = TradingCostProfile(
        jp_equity_fee=BrokerageFeeSchedule(rate=0.001),
        us_equity_fee=BrokerageFeeSchedule(rate=0.00495, max_fee_jpy=3_300.0),
        fx_fee=FxFeeSchedule(mode=FxFeeMode.SPREAD_PER_USD, spread_jpy_per_unit=0.25),
        usdjpy=150.0,
    )
    tax_infos = {
        "AAPL": HoldingTaxInfo(
            symbol="AAPL",
            account_type=AccountType.TOKUTEI_WITHHOLDING,
            total_cost_basis_jpy=2_400_000.0,
        ),
    }

    with block_network():
        plan = build_rebalance_plan(
            holdings,
            {"AAPL": 0.50, "7203.T": 0.50},
            cost_profile=profile,
            usdjpy=150.0,
            tax_infos=tax_infos,
            target_asset_classes={"7203.T": AssetClass.JP_EQUITY},
        )

    assert plan.total_sell_amount_jpy == pytest.approx(1_500_000.0)
    assert plan.total_buy_amount_jpy == pytest.approx(1_500_000.0)
    assert plan.total_brokerage_fee_jpy == 4_800.0  # 3,300 + 1,500
    assert plan.total_fx_fee_jpy == 2_500.0
    assert plan.total_fee_jpy == 7_300.0
    assert plan.total_tax_jpy == 60_945.0
    assert plan.total_cost_and_tax_jpy == 68_245.0
    assert plan.net_realized_pnl_jpy == 231_755.0  # 300,000 - 68,245


def test_missing_cost_basis_on_taxable_sell_stops_tax_without_zero_fill() -> None:
    """課税口座の売却で取得原価が無い場合、税金計算を止めて理由を返し、0埋めしないこと。"""
    holdings = [
        HoldingInput("7203.T", "トヨタ自動車", AssetClass.JP_EQUITY, 2_000_000.0),
    ]
    profile = TradingCostProfile(
        jp_equity_fee=BrokerageFeeSchedule(rate=0.001),
    )

    with block_network():
        plan = build_rebalance_plan(
            holdings,
            {"7203.T": 0.50, "8306.T": 0.50},
            cost_profile=profile,
            # tax_infos omitted -> no cost basis for 7203.T
        )

    assert plan.tax_calculation_complete is False
    assert plan.tax_unavailable_symbols == ("7203.T",)
    assert plan.tax_unavailable_reasons["7203.T"] == TAX_MISSING_COST_BASIS_REASON
    assert plan.total_tax_jpy is None
    assert plan.total_cost_and_tax_jpy is None
    assert plan.total_gross_realized_gain_jpy is None
    assert plan.net_realized_pnl_jpy is None
    # Fees are still computed accurately
    assert plan.total_brokerage_fee_jpy == 2_000.0
    assert plan.total_fee_jpy == 2_000.0

    sell_leg = next(leg for leg in plan.legs if leg.symbol == "7203.T")
    assert sell_leg.tax_available is False
    assert sell_leg.tax_jpy is None
    assert sell_leg.tax_unavailable_reason == TAX_MISSING_COST_BASIS_REASON


def test_nisa_sell_without_cost_basis_is_tax_exempt_without_fabricating_gain() -> None:
    """NISA口座の売却は取得原価未指定でも非課税0円としつつ、譲渡益は0埋めせずNoneとすること。"""
    holdings = [
        HoldingInput("6758.T", "ソニーG", AssetClass.JP_EQUITY, 1_000_000.0),
    ]
    profile = TradingCostProfile(
        jp_equity_fee=BrokerageFeeSchedule(rate=0.001),
    )
    tax_infos = {
        "6758.T": HoldingTaxInfo(
            symbol="6758.T",
            account_type=AccountType.NISA,
            total_cost_basis_jpy=None,
        ),
    }

    with block_network():
        plan = build_rebalance_plan(
            holdings,
            {"6758.T": 0.50, "JPY_CASH": 0.50},
            cost_profile=profile,
            tax_infos=tax_infos,
        )

    assert plan.tax_calculation_complete is True
    assert plan.total_tax_jpy == 0.0
    assert plan.total_fee_jpy == 500.0
    assert plan.total_cost_and_tax_jpy == 500.0
    assert plan.total_gross_realized_gain_jpy is None
    sell_leg = next(leg for leg in plan.legs if leg.symbol == "6758.T")
    assert sell_leg.tax_jpy == 0.0
    assert sell_leg.gross_realized_gain_jpy is None


def test_combined_entry_point_validates_weights_and_forbids_advisory_language() -> None:
    """統合エントリポイントの出力に予測・推奨表現が含まれず、不正な目標比率を拒否すること。"""
    holdings = [
        HoldingInput("AAPL", "Apple", AssetClass.US_EQUITY, 8_000.0),
        HoldingInput("7203.T", "トヨタ自動車", AssetClass.JP_EQUITY, 300_000.0),
    ]
    profile = TradingCostProfile(usdjpy=150.0)
    tax_infos = {
        "AAPL": HoldingTaxInfo("AAPL", AccountType.TOKUTEI_WITHHOLDING, total_cost_basis_jpy=960_000.0),
        "7203.T": HoldingTaxInfo("7203.T", AccountType.TOKUTEI_WITHHOLDING, total_cost_basis_jpy=250_000.0),
    }

    with pytest.raises(RebalancePlanError):
        build_rebalance_plan(holdings, {"AAPL": 0.60, "7203.T": 0.60}, cost_profile=profile, usdjpy=150.0)

    with block_network():
        pkg = analyze_concentration_and_rebalance(
            holdings,
            {"AAPL": 0.50, "7203.T": 0.50},
            cost_profile=profile,
            usdjpy=150.0,
            tax_infos=tax_infos,
        )

    assert pkg.concentration.overall_level == WarningLevel.HIGH.value
    assert pkg.rebalance.total_sell_amount_jpy == pytest.approx(pkg.rebalance.total_buy_amount_jpy)
    payload = pkg.to_dict()
    assert "concentration" in payload and "rebalance" in payload

    all_texts = [
        pkg.concentration.summary_line,
        pkg.concentration.disclaimer,
        *(w.interpretation for w in pkg.concentration.warnings),
        pkg.rebalance.summary_text,
        pkg.rebalance.disclaimer,
        *pkg.rebalance.assumptions,
    ]
    joined = " ".join(all_texts)
    for forbidden in (*FORBIDDEN_ADVICE_WORDS, "予測", "見込み", "期待できる"):
        assert forbidden not in joined
