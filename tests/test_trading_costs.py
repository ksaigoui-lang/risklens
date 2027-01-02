"""Offline unit and hand-verification tests for trading costs, FX fees, tax, and rebalance simulation."""

from __future__ import annotations

import pytest

from risklens.jpy_returns import build_jpy_return_panel, resolve_synthetic_history_for_holdings
from risklens.network_guard import block_network
from risklens.shock import AssetClass, DataMode, get_demo_portfolio
from risklens.trading_costs import (
    JAPAN_EQUITY_TAX_RATE,
    AccountType,
    BrokerageFeeSchedule,
    FeeScheduleType,
    FxFeeMode,
    FxFeeSchedule,
    PositionTaxContext,
    RebalanceTradeInput,
    TradeSide,
    TradingCostError,
    TradingCostProfile,
    calculate_brokerage_fee,
    calculate_capital_gains_tax,
    calculate_fx_fee,
    estimate_rebalance_costs,
    evaluate_improvement_simulation_with_costs,
)
from risklens.weakness_diagnosis import FORBIDDEN_ADVICE_WORDS, diagnose_portfolio_weaknesses


# ---------------------------------------------------------------------------
# 1. Brokerage Fee Tests
# ---------------------------------------------------------------------------


def test_brokerage_fee_percentage_flat_hybrid_and_bounds() -> None:
    """定率・定額・ハイブリッド・最低手数料・上限手数料が正確に計算されること。"""
    pct_sched = BrokerageFeeSchedule(
        schedule_type=FeeScheduleType.PERCENTAGE,
        rate=0.001,
        min_fee_jpy=550.0,
        max_fee_jpy=3300.0,
    )
    # 100,000 * 0.1% = 100 -> min fee 550 applied
    low = calculate_brokerage_fee(100_000.0, pct_sched)
    assert low.fee_jpy == 550.0
    assert low.min_fee_applied is True
    assert low.max_fee_applied is False

    # 1,000,000 * 0.1% = 1,000 -> within bounds
    mid = calculate_brokerage_fee(1_000_000.0, pct_sched)
    assert mid.fee_jpy == 1_000.0
    assert mid.min_fee_applied is False
    assert mid.max_fee_applied is False

    # 5,000,000 * 0.1% = 5,000 -> max fee 3,300 applied
    high = calculate_brokerage_fee(5_000_000.0, pct_sched)
    assert high.fee_jpy == 3_300.0
    assert high.min_fee_applied is False
    assert high.max_fee_applied is True

    # Flat schedule
    flat_sched = BrokerageFeeSchedule(schedule_type=FeeScheduleType.FLAT, flat_fee_jpy=550.0)
    flat = calculate_brokerage_fee(2_000_000.0, flat_sched)
    assert flat.fee_jpy == 550.0
    assert calculate_brokerage_fee(0.0, flat_sched).fee_jpy == 0.0

    # Hybrid schedule (flat 200 + 0.05% of 1,000,000 = 700)
    hybrid_sched = BrokerageFeeSchedule(
        schedule_type=FeeScheduleType.HYBRID,
        flat_fee_jpy=200.0,
        rate=0.0005,
    )
    hybrid = calculate_brokerage_fee(1_000_000.0, hybrid_sched)
    assert hybrid.fee_jpy == 700.0


def test_brokerage_fee_rejects_invalid_inputs() -> None:
    """負の金額や不正な上限/下限設定は TradingCostError となること。"""
    with pytest.raises(TradingCostError):
        BrokerageFeeSchedule(min_fee_jpy=1000.0, max_fee_jpy=500.0)
    sched = BrokerageFeeSchedule(rate=0.001)
    with pytest.raises(TradingCostError):
        calculate_brokerage_fee(-1000.0, sched)


# ---------------------------------------------------------------------------
# 2. FX Fee Tests
# ---------------------------------------------------------------------------


def test_fx_fee_spread_per_usd_and_percentage_modes() -> None:
    """為替手数料の1ドルあたりスプレッド方式・定率方式が正確に計算されること。"""
    spread_sched = FxFeeSchedule(mode=FxFeeMode.SPREAD_PER_USD, spread_jpy_per_unit=0.25)
    # 1,500,000 JPY / 150 = 10,000 USD -> 10,000 * 0.25 = 2,500 JPY
    res = calculate_fx_fee(1_500_000.0, spread_sched, fx_rate=150.0)
    assert res.foreign_amount == pytest.approx(10_000.0)
    assert res.fee_jpy == 2_500.0
    assert res.effective_rate == pytest.approx(2_500.0 / 1_500_000.0)

    pct_sched = FxFeeSchedule(mode=FxFeeMode.PERCENTAGE, rate=0.0025, min_fee_jpy=100.0)
    res_pct = calculate_fx_fee(1_000_000.0, pct_sched)
    assert res_pct.fee_jpy == 2_500.0

    with pytest.raises(TradingCostError):
        calculate_fx_fee(1_000_000.0, spread_sched, fx_rate=None)


# ---------------------------------------------------------------------------
# 3. Capital Gains Tax Tests (特定口座・一般口座・NISA)
# ---------------------------------------------------------------------------


def test_capital_gains_tax_account_types_and_loss_handling() -> None:
    """特定口座（源泉あり/なし）・一般口座・NISAの課税/非課税・申告要否・損益通算可否を区別すること。"""
    tokutei_w = calculate_capital_gains_tax(200_000.0, AccountType.TOKUTEI_WITHHOLDING)
    assert tokutei_w.tax_jpy == 40_630.0
    assert tokutei_w.income_tax_jpy == 30_630.0
    assert tokutei_w.resident_tax_jpy == 10_000.0
    assert tokutei_w.statutory_tax_rate == pytest.approx(JAPAN_EQUITY_TAX_RATE)
    assert tokutei_w.is_tax_exempt is False
    assert tokutei_w.withholding_applied is True
    assert tokutei_w.requires_tax_filing is False
    assert tokutei_w.loss_offset_eligible is True

    tokutei_nw = calculate_capital_gains_tax(200_000.0, AccountType.TOKUTEI_NO_WITHHOLDING)
    assert tokutei_nw.tax_jpy == 40_630.0
    assert tokutei_nw.withholding_applied is False
    assert tokutei_nw.requires_tax_filing is True

    ippan = calculate_capital_gains_tax(200_000.0, AccountType.IPPAN)
    assert ippan.tax_jpy == 40_630.0
    assert ippan.withholding_applied is False
    assert ippan.requires_tax_filing is True

    nisa = calculate_capital_gains_tax(200_000.0, AccountType.NISA)
    assert nisa.tax_jpy == 0.0
    assert nisa.taxable_gain_jpy == 0.0
    assert nisa.is_tax_exempt is True
    assert nisa.requires_tax_filing is False
    assert nisa.loss_offset_eligible is False

    # Loss -> 0 tax
    loss = calculate_capital_gains_tax(-50_000.0, AccountType.TOKUTEI_WITHHOLDING)
    assert loss.tax_jpy == 0.0
    assert loss.taxable_gain_jpy == 0.0


# ---------------------------------------------------------------------------
# 4. Hand-Verified Rebalance Examples (検算例 4件)
# ---------------------------------------------------------------------------


def test_verification_example_1_prompt_case_1m_sell_200k_gain() -> None:
    """検算例1: 100万円売却・手数料0.1%・利益20万円・特定口座20.315% → 手数料1,000円・税金40,630円・実質損益158,370円。"""
    profile = TradingCostProfile(
        jp_equity_fee=BrokerageFeeSchedule(schedule_type=FeeScheduleType.PERCENTAGE, rate=0.001),
        deduct_sell_fee_from_gain=False,
    )
    summary = estimate_rebalance_costs(
        [
            RebalanceTradeInput(
                symbol="7203.T",
                side=TradeSide.SELL,
                trade_amount_jpy=1_000_000.0,
                asset_class=AssetClass.JP_EQUITY,
                account_type=AccountType.TOKUTEI_WITHHOLDING,
                realized_gain_jpy=200_000.0,
            )
        ],
        profile,
    )
    assert summary.total_brokerage_fee_jpy == 1_000.0
    assert summary.total_fx_fee_jpy == 0.0
    assert summary.total_tax_jpy == 40_630.0
    assert summary.total_cost_and_tax_jpy == 41_630.0
    assert summary.net_realized_pnl_jpy == 158_370.0
    assert summary.net_cash_flow_jpy == 958_370.0


def test_verification_example_2_us_equity_with_cap_and_fx_spread() -> None:
    """検算例2: 米国株150万円売却(原価120万円)・上限手数料3,300円・為替25銭/USD(150円)→手数料5,800円・税金60,945円・実質損益233,255円。"""
    profile = TradingCostProfile(
        us_equity_fee=BrokerageFeeSchedule(
            schedule_type=FeeScheduleType.PERCENTAGE,
            rate=0.00495,
            max_fee_jpy=3_300.0,
        ),
        fx_fee=FxFeeSchedule(mode=FxFeeMode.SPREAD_PER_USD, spread_jpy_per_unit=0.25),
        usdjpy=150.0,
        deduct_sell_fee_from_gain=False,
    )
    summary = estimate_rebalance_costs(
        [
            RebalanceTradeInput(
                symbol="AAPL",
                side=TradeSide.SELL,
                trade_amount_jpy=1_500_000.0,
                asset_class=AssetClass.US_EQUITY,
                account_type=AccountType.TOKUTEI_WITHHOLDING,
                cost_basis_jpy=1_200_000.0,
            )
        ],
        profile,
    )
    assert summary.total_brokerage_fee_jpy == 3_300.0
    assert summary.total_fx_fee_jpy == 2_500.0
    assert summary.total_fee_jpy == 5_800.0
    assert summary.total_gross_realized_gain_jpy == 300_000.0
    assert summary.total_tax_jpy == 60_945.0
    assert summary.total_cost_and_tax_jpy == 66_745.0
    assert summary.net_realized_pnl_jpy == 233_255.0
    assert summary.net_cash_flow_jpy == 1_433_255.0


def test_verification_example_3_nisa_with_minimum_fee() -> None:
    """検算例3: NISA口座で国内株10万円売却(利益3万円)・最低手数料550円 → 税金0円・実質損益29,450円。"""
    profile = TradingCostProfile(
        jp_equity_fee=BrokerageFeeSchedule(
            schedule_type=FeeScheduleType.PERCENTAGE,
            rate=0.001,
            min_fee_jpy=550.0,
        ),
    )
    summary = estimate_rebalance_costs(
        [
            RebalanceTradeInput(
                symbol="6758.T",
                side=TradeSide.SELL,
                trade_amount_jpy=100_000.0,
                asset_class=AssetClass.JP_EQUITY,
                account_type=AccountType.NISA,
                cost_basis_jpy=70_000.0,
            )
        ],
        profile,
    )
    assert summary.total_brokerage_fee_jpy == 550.0
    assert summary.total_tax_jpy == 0.0
    assert summary.net_realized_pnl_jpy == 29_450.0
    assert summary.net_cash_flow_jpy == 99_450.0


def test_verification_example_4_roundtrip_rebalance_with_fee_deduction() -> None:
    """検算例4: 売却100万円(利益20万円・譲渡費用控除あり)＋買付90万円(定率0.1%→900円)の往復試算。"""
    profile = TradingCostProfile(
        jp_equity_fee=BrokerageFeeSchedule(schedule_type=FeeScheduleType.PERCENTAGE, rate=0.001),
        deduct_sell_fee_from_gain=True,
    )
    summary = estimate_rebalance_costs(
        [
            RebalanceTradeInput(
                symbol="7203.T",
                side=TradeSide.SELL,
                trade_amount_jpy=1_000_000.0,
                asset_class=AssetClass.JP_EQUITY,
                account_type=AccountType.IPPAN,
                realized_gain_jpy=200_000.0,
            ),
            RebalanceTradeInput(
                symbol="8306.T",
                side=TradeSide.BUY,
                trade_amount_jpy=900_000.0,
                asset_class=AssetClass.JP_EQUITY,
                account_type=AccountType.IPPAN,
            ),
        ],
        profile,
    )
    # Taxable gain = 200,000 - 1,000 = 199,000 -> floor(199,000 * 0.20315) = floor(40,426.85) = 40,426
    assert summary.total_brokerage_fee_jpy == 1_900.0
    assert summary.total_tax_jpy == 40_426.0
    assert summary.total_cost_and_tax_jpy == 42_326.0
    assert summary.net_realized_pnl_jpy == 157_674.0
    assert summary.total_turnover_jpy == 1_900_000.0


def test_rebalance_sell_without_gain_or_cost_basis_raises() -> None:
    """売却時に利益または取得原価が未指定なら 0 埋めせず TradingCostError を送出すること。"""
    with pytest.raises(TradingCostError):
        estimate_rebalance_costs(
            [
                RebalanceTradeInput(
                    symbol="7203.T",
                    side=TradeSide.SELL,
                    trade_amount_jpy=500_000.0,
                )
            ],
            TradingCostProfile(),
        )


# ---------------------------------------------------------------------------
# 5. Cost-Adjusted Weakness Improvement Simulation Interface
# ---------------------------------------------------------------------------


def test_evaluate_improvement_simulation_with_costs_on_synthetic_demo_portfolio() -> None:
    """合成デモの弱点改善シミュレーションに売買・為替・税金コストを統合でき、禁止表現を含まないこと。"""
    with block_network():
        demo = get_demo_portfolio()
        holdings = demo["holdings"]
        usdjpy = demo["usdjpy"]
        price_map, fx_history, _, _ = resolve_synthetic_history_for_holdings(holdings, DataMode.DEMO)
        panel = build_jpy_return_panel(
            holdings,
            price_map,
            usdjpy_spot=usdjpy,
            usdjpy_history=fx_history,
        )
        diag = diagnose_portfolio_weaknesses(holdings, panel=panel, usdjpy=usdjpy)
        assert len(diag.simulations) >= 1

        sim = diag.simulations[0]
        contexts = {
            h.symbol: PositionTaxContext(
                symbol=h.symbol,
                account_type=AccountType.TOKUTEI_WITHHOLDING,
                unrealized_gain_ratio=0.20,
                asset_class=h.asset_class,
            )
            for h in holdings
        }
        profile = TradingCostProfile(
            jp_equity_fee=BrokerageFeeSchedule(rate=0.001),
            us_equity_fee=BrokerageFeeSchedule(rate=0.00495, max_fee_jpy=3_300.0),
            fx_fee=FxFeeSchedule(mode=FxFeeMode.SPREAD_PER_USD, spread_jpy_per_unit=0.25),
            usdjpy=usdjpy,
        )
        result = evaluate_improvement_simulation_with_costs(
            sim,
            portfolio_base_value_jpy=panel.total_base_value_jpy,
            cost_profile=profile,
            position_contexts=contexts,
        )

    assert result.simulation_id == sim.simulation_id
    assert result.portfolio_base_value_jpy == pytest.approx(panel.total_base_value_jpy)
    assert result.rebalance_costs.total_turnover_jpy > 0.0
    assert result.rebalance_costs.total_cost_and_tax_jpy > 0.0
    assert result.post_cost_portfolio_value_jpy == pytest.approx(
        panel.total_base_value_jpy - result.rebalance_costs.total_cost_and_tax_jpy
    )
    assert result.to_dict()["rebalance_costs"]["total_tax_jpy"] == result.rebalance_costs.total_tax_jpy

    # Ensure zero investment advice / recommendation / predictive phrasing
    all_text = " ".join([result.summary_text, result.disclaimer, *result.assumptions])
    for forbidden in (*FORBIDDEN_ADVICE_WORDS, "予測", "見込み", "期待できる"):
        assert forbidden not in all_text
