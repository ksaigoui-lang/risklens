"""Trading cost, FX fee, capital gains tax, and cost-adjusted rebalance simulation layer.

Design constraints:
- Purely additive, standalone module; modifies no existing files or calculation logic.
- Zero network calls and zero `gs_quant` imports.
- Uses `Decimal` internally to avoid binary floating-point rounding drift in yen amounts.
- Strictly avoids investment advice, recommendation, or predictive phrasing; all outputs
  are bounded to past data and explicit hypothetical cost/tax assumptions.

Tax basis (Japan listed equities / investment trusts, 上場株式等の譲渡所得):
- Income tax (所得税): 15.0% (租税特別措置法 第37条の11)
- Special reconstruction income tax (復興特別所得税): 0.315% (= 15.0% × 2.1%)
- Resident tax (住民税): 5.0% (地方税法)
- Combined statutory rate: 20.315% (`0.20315`)
- NISA (非課税口座): 0.0% (租税特別措置法 第37条の14; losses are not eligible for offset)
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal, ROUND_FLOOR, ROUND_HALF_UP
from enum import Enum
import math
from typing import Any, Mapping, Optional, Sequence

from risklens.client_profiles import PAST_DATA_DISCLAIMER
from risklens.shock import AssetClass
from risklens.weakness_diagnosis import ImprovementSimulationResult

JAPAN_INCOME_TAX_RATE = 0.15
JAPAN_RECONSTRUCTION_TAX_RATE = 0.00315
JAPAN_NATIONAL_TAX_RATE = 0.15315
JAPAN_RESIDENT_TAX_RATE = 0.05
JAPAN_EQUITY_TAX_RATE = 0.20315

VALID_ROUNDING_MODES = frozenset({"floor", "round", "none"})


class TradingCostError(ValueError):
    """Raised when trading cost or tax calculation inputs are invalid."""


class FeeScheduleType(str, Enum):
    """Brokerage commission schedule type."""

    PERCENTAGE = "percentage"
    FLAT = "flat"
    HYBRID = "hybrid"


class FxFeeMode(str, Enum):
    """FX conversion fee calculation mode."""

    SPREAD_PER_USD = "spread_per_usd"
    PERCENTAGE = "percentage"


class AccountType(str, Enum):
    """Japanese brokerage account tax classification."""

    TOKUTEI_WITHHOLDING = "tokutei_withholding"
    TOKUTEI_NO_WITHHOLDING = "tokutei_no_withholding"
    IPPAN = "ippan"
    NISA = "nisa"


ACCOUNT_TYPE_LABELS: dict[AccountType, str] = {
    AccountType.TOKUTEI_WITHHOLDING: "特定口座（源泉徴収あり）",
    AccountType.TOKUTEI_NO_WITHHOLDING: "特定口座（源泉徴収なし）",
    AccountType.IPPAN: "一般口座",
    AccountType.NISA: "NISA口座（非課税）",
}


class TradeSide(str, Enum):
    """Direction of a rebalance trade."""

    BUY = "buy"
    SELL = "sell"


def _to_decimal(value: float, name: str, *, allow_negative: bool = False) -> Decimal:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TradingCostError(f"{name} には数値を指定してください: {value!r}")
    num = float(value)
    if not math.isfinite(num):
        raise TradingCostError(f"{name} は有限の数値である必要があります: {value!r}")
    if not allow_negative and num < 0.0:
        raise TradingCostError(f"{name} は 0 以上を指定してください: {value!r}")
    return Decimal(str(num))


def _apply_yen_rounding(value: Decimal, rounding: str) -> Decimal:
    if rounding not in VALID_ROUNDING_MODES:
        raise TradingCostError(
            f"rounding は {sorted(VALID_ROUNDING_MODES)} のいずれかを指定してください: {rounding!r}"
        )
    if rounding == "none":
        return value
    if rounding == "floor":
        return value.to_integral_value(rounding=ROUND_FLOOR)
    return value.to_integral_value(rounding=ROUND_HALF_UP)


def _coerce_account_type(account_type: AccountType | str) -> AccountType:
    if isinstance(account_type, AccountType):
        return account_type
    try:
        return AccountType(str(account_type).strip().lower())
    except ValueError as exc:
        valid = [a.value for a in AccountType]
        raise TradingCostError(
            f"account_type は {valid} のいずれかを指定してください: {account_type!r}"
        ) from exc


# ---------------------------------------------------------------------------
# 1. Brokerage Fee Calculation (定率・定額・最低手数料)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class BrokerageFeeSchedule:
    """Brokerage fee parameters supporting percentage, flat, minimum, and optional cap."""

    schedule_type: FeeScheduleType = FeeScheduleType.PERCENTAGE
    rate: float = 0.0
    flat_fee_jpy: float = 0.0
    min_fee_jpy: float = 0.0
    max_fee_jpy: Optional[float] = None
    label: str = ""

    def __post_init__(self) -> None:
        _to_decimal(self.rate, "rate")
        _to_decimal(self.flat_fee_jpy, "flat_fee_jpy")
        min_d = _to_decimal(self.min_fee_jpy, "min_fee_jpy")
        if self.max_fee_jpy is not None:
            max_d = _to_decimal(self.max_fee_jpy, "max_fee_jpy")
            if max_d < min_d:
                raise TradingCostError(
                    f"max_fee_jpy ({self.max_fee_jpy}) は min_fee_jpy ({self.min_fee_jpy}) 以上である必要があります。"
                )


@dataclass(frozen=True)
class BrokerageFeeResult:
    """Calculated brokerage commission for one trade."""

    trade_amount_jpy: float
    schedule_type: str
    raw_fee_jpy: float
    fee_jpy: float
    effective_rate: float
    min_fee_applied: bool
    max_fee_applied: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "trade_amount_jpy": self.trade_amount_jpy,
            "schedule_type": self.schedule_type,
            "raw_fee_jpy": self.raw_fee_jpy,
            "fee_jpy": self.fee_jpy,
            "effective_rate": self.effective_rate,
            "min_fee_applied": self.min_fee_applied,
            "max_fee_applied": self.max_fee_applied,
        }


def calculate_brokerage_fee(
    trade_amount_jpy: float,
    schedule: BrokerageFeeSchedule,
    *,
    rounding: str = "floor",
) -> BrokerageFeeResult:
    """Compute brokerage commission under percentage, flat, or hybrid schedule with min/max bounds."""
    amount = _to_decimal(trade_amount_jpy, "trade_amount_jpy")
    if amount == 0:
        return BrokerageFeeResult(
            trade_amount_jpy=0.0,
            schedule_type=schedule.schedule_type.value,
            raw_fee_jpy=0.0,
            fee_jpy=0.0,
            effective_rate=0.0,
            min_fee_applied=False,
            max_fee_applied=False,
        )

    rate = _to_decimal(schedule.rate, "rate")
    flat = _to_decimal(schedule.flat_fee_jpy, "flat_fee_jpy")
    min_fee = _to_decimal(schedule.min_fee_jpy, "min_fee_jpy")
    max_fee = (
        _to_decimal(schedule.max_fee_jpy, "max_fee_jpy")
        if schedule.max_fee_jpy is not None
        else None
    )

    if schedule.schedule_type == FeeScheduleType.PERCENTAGE:
        raw_fee = amount * rate
    elif schedule.schedule_type == FeeScheduleType.FLAT:
        raw_fee = flat
    elif schedule.schedule_type == FeeScheduleType.HYBRID:
        raw_fee = flat + amount * rate
    else:
        raise TradingCostError(f"未対応の手数料体系です: {schedule.schedule_type!r}")

    bounded = raw_fee
    min_applied = False
    max_applied = False
    if bounded < min_fee:
        bounded = min_fee
        min_applied = True
    if max_fee is not None and bounded > max_fee:
        bounded = max_fee
        max_applied = True

    final_fee = _apply_yen_rounding(bounded, rounding)
    eff_rate = float(final_fee / amount) if amount > 0 else 0.0
    return BrokerageFeeResult(
        trade_amount_jpy=float(amount),
        schedule_type=schedule.schedule_type.value,
        raw_fee_jpy=float(raw_fee),
        fee_jpy=float(final_fee),
        effective_rate=eff_rate,
        min_fee_applied=min_applied,
        max_fee_applied=max_applied,
    )


# ---------------------------------------------------------------------------
# 2. FX Conversion Fee Calculation (為替手数料)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class FxFeeSchedule:
    """FX conversion fee parameters (per-USD spread in JPY or percentage of JPY amount)."""

    mode: FxFeeMode = FxFeeMode.SPREAD_PER_USD
    spread_jpy_per_unit: float = 0.25
    rate: float = 0.0
    min_fee_jpy: float = 0.0
    label: str = ""

    def __post_init__(self) -> None:
        _to_decimal(self.spread_jpy_per_unit, "spread_jpy_per_unit")
        _to_decimal(self.rate, "rate")
        _to_decimal(self.min_fee_jpy, "min_fee_jpy")


@dataclass(frozen=True)
class FxFeeResult:
    """Calculated FX conversion cost for a foreign-currency trade."""

    trade_amount_jpy: float
    fx_rate: Optional[float]
    foreign_amount: Optional[float]
    mode: str
    fee_jpy: float
    effective_rate: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "trade_amount_jpy": self.trade_amount_jpy,
            "fx_rate": self.fx_rate,
            "foreign_amount": self.foreign_amount,
            "mode": self.mode,
            "fee_jpy": self.fee_jpy,
            "effective_rate": self.effective_rate,
        }


def calculate_fx_fee(
    trade_amount_jpy: float,
    schedule: FxFeeSchedule,
    *,
    fx_rate: Optional[float] = None,
    rounding: str = "floor",
) -> FxFeeResult:
    """Compute FX conversion fee in JPY for a trade amount."""
    amount = _to_decimal(trade_amount_jpy, "trade_amount_jpy")
    if amount == 0:
        return FxFeeResult(
            trade_amount_jpy=0.0,
            fx_rate=fx_rate,
            foreign_amount=0.0 if fx_rate is not None else None,
            mode=schedule.mode.value,
            fee_jpy=0.0,
            effective_rate=0.0,
        )

    min_fee = _to_decimal(schedule.min_fee_jpy, "min_fee_jpy")
    foreign_amount: Optional[float] = None

    if schedule.mode == FxFeeMode.SPREAD_PER_USD:
        if fx_rate is None:
            raise TradingCostError(
                "spread_per_usd 方式の為替手数料計算には正の fx_rate（例: USD/JPY）が必要です。"
            )
        fx_d = _to_decimal(fx_rate, "fx_rate")
        if fx_d <= 0:
            raise TradingCostError(f"fx_rate は正の値を指定してください: {fx_rate!r}")
        spread = _to_decimal(schedule.spread_jpy_per_unit, "spread_jpy_per_unit")
        foreign_d = amount / fx_d
        foreign_amount = float(foreign_d)
        raw_fee = foreign_d * spread
    elif schedule.mode == FxFeeMode.PERCENTAGE:
        rate_d = _to_decimal(schedule.rate, "rate")
        if fx_rate is not None:
            fx_d = _to_decimal(fx_rate, "fx_rate")
            if fx_d <= 0:
                raise TradingCostError(f"fx_rate は正の値を指定してください: {fx_rate!r}")
            foreign_amount = float(amount / fx_d)
        raw_fee = amount * rate_d
    else:
        raise TradingCostError(f"未対応の為替手数料方式です: {schedule.mode!r}")

    bounded = max(raw_fee, min_fee)
    final_fee = _apply_yen_rounding(bounded, rounding)
    eff_rate = float(final_fee / amount) if amount > 0 else 0.0
    return FxFeeResult(
        trade_amount_jpy=float(amount),
        fx_rate=fx_rate,
        foreign_amount=foreign_amount,
        mode=schedule.mode.value,
        fee_jpy=float(final_fee),
        effective_rate=eff_rate,
    )


# ---------------------------------------------------------------------------
# 3. Capital Gains Tax Calculation (特定口座・一般口座・NISA)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CapitalGainsTaxResult:
    """Calculated capital gains tax for a realized sale under Japanese tax rules."""

    account_type: str
    account_label: str
    gross_gain_jpy: float
    deductible_fee_jpy: float
    taxable_gain_jpy: float
    statutory_tax_rate: float
    income_tax_jpy: float
    resident_tax_jpy: float
    tax_jpy: float
    effective_tax_rate: float
    is_tax_exempt: bool
    withholding_applied: bool
    requires_tax_filing: bool
    loss_offset_eligible: bool
    note: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "account_type": self.account_type,
            "account_label": self.account_label,
            "gross_gain_jpy": self.gross_gain_jpy,
            "deductible_fee_jpy": self.deductible_fee_jpy,
            "taxable_gain_jpy": self.taxable_gain_jpy,
            "statutory_tax_rate": self.statutory_tax_rate,
            "income_tax_jpy": self.income_tax_jpy,
            "resident_tax_jpy": self.resident_tax_jpy,
            "tax_jpy": self.tax_jpy,
            "effective_tax_rate": self.effective_tax_rate,
            "is_tax_exempt": self.is_tax_exempt,
            "withholding_applied": self.withholding_applied,
            "requires_tax_filing": self.requires_tax_filing,
            "loss_offset_eligible": self.loss_offset_eligible,
            "note": self.note,
        }


def calculate_capital_gains_tax(
    realized_gain_jpy: float,
    account_type: AccountType | str,
    *,
    deductible_fee_jpy: float = 0.0,
    tax_rate: float = JAPAN_EQUITY_TAX_RATE,
    rounding: str = "floor",
) -> CapitalGainsTaxResult:
    """Compute capital gains tax distinguishing Tokutei (withholding/non-withholding), Ippan, and NISA.

    - NISA accounts are tax-exempt (`tax_jpy = 0.0`) and realized losses cannot be offset.
    - Taxable accounts apply `tax_rate` (default 20.315%: 15.315% national + 5.0% resident)
      to `max(0, realized_gain_jpy - deductible_fee_jpy)`.
    """
    acct = _coerce_account_type(account_type)
    gain_d = _to_decimal(realized_gain_jpy, "realized_gain_jpy", allow_negative=True)
    deduct_d = _to_decimal(deductible_fee_jpy, "deductible_fee_jpy")
    rate_d = _to_decimal(tax_rate, "tax_rate")
    if rate_d > Decimal("1"):
        raise TradingCostError(f"tax_rate は小数比率（例: 0.20315）で指定してください: {tax_rate!r}")

    label = ACCOUNT_TYPE_LABELS[acct]

    if acct == AccountType.NISA:
        return CapitalGainsTaxResult(
            account_type=acct.value,
            account_label=label,
            gross_gain_jpy=float(gain_d),
            deductible_fee_jpy=float(deduct_d),
            taxable_gain_jpy=0.0,
            statutory_tax_rate=0.0,
            income_tax_jpy=0.0,
            resident_tax_jpy=0.0,
            tax_jpy=0.0,
            effective_tax_rate=0.0,
            is_tax_exempt=True,
            withholding_applied=False,
            requires_tax_filing=False,
            loss_offset_eligible=False,
            note="NISA口座のため譲渡益は非課税です（譲渡損失の損益通算・繰越控除は対象外）。",
        )

    net_before_tax = gain_d - deduct_d
    taxable_d = net_before_tax if net_before_tax > 0 else Decimal("0")

    if taxable_d == 0:
        tax_total = Decimal("0")
        national_tax = Decimal("0")
        resident_tax = Decimal("0")
    else:
        tax_total = _apply_yen_rounding(taxable_d * rate_d, rounding)
        if rate_d == Decimal(str(JAPAN_EQUITY_TAX_RATE)):
            national_tax = _apply_yen_rounding(
                taxable_d * Decimal(str(JAPAN_NATIONAL_TAX_RATE)),
                rounding,
            )
            resident_tax = _apply_yen_rounding(
                taxable_d * Decimal(str(JAPAN_RESIDENT_TAX_RATE)),
                rounding,
            )
            # Keep exact sum consistency when combined rounding differs by 1 JPY from split floor.
            if rounding != "none" and (national_tax + resident_tax) != tax_total:
                national_tax = tax_total - resident_tax
        else:
            national_tax = tax_total
            resident_tax = Decimal("0")

    withholding = acct == AccountType.TOKUTEI_WITHHOLDING
    requires_filing = acct in (AccountType.TOKUTEI_NO_WITHHOLDING, AccountType.IPPAN)
    if acct == AccountType.TOKUTEI_WITHHOLDING:
        note = "特定口座（源泉徴収あり）：証券会社が税額を源泉徴収します（他口座との損益通算・繰越控除を行う場合は確定申告が必要）。"
    elif acct == AccountType.TOKUTEI_NO_WITHHOLDING:
        note = "特定口座（源泉徴収なし）：年間取引報告書に基づき確定申告による納税が必要です。"
    else:
        note = "一般口座：取得費・譲渡損益を自身で集計し、確定申告による納税が必要です。"

    eff_rate = float(tax_total / gain_d) if gain_d > 0 else 0.0
    return CapitalGainsTaxResult(
        account_type=acct.value,
        account_label=label,
        gross_gain_jpy=float(gain_d),
        deductible_fee_jpy=float(deduct_d),
        taxable_gain_jpy=float(taxable_d),
        statutory_tax_rate=float(rate_d),
        income_tax_jpy=float(national_tax),
        resident_tax_jpy=float(resident_tax),
        tax_jpy=float(tax_total),
        effective_tax_rate=eff_rate,
        is_tax_exempt=False,
        withholding_applied=withholding,
        requires_tax_filing=requires_filing,
        loss_offset_eligible=True,
        note=note,
    )


# ---------------------------------------------------------------------------
# 4. Rebalance Cost & Net P&L Estimation (リバランス時のコスト試算)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RebalanceTradeInput:
    """Single buy or sell leg in a hypothetical rebalance."""

    symbol: str
    side: TradeSide
    trade_amount_jpy: float
    asset_class: AssetClass = AssetClass.JP_EQUITY
    account_type: AccountType = AccountType.TOKUTEI_WITHHOLDING
    cost_basis_jpy: Optional[float] = None
    realized_gain_jpy: Optional[float] = None
    uses_fx_conversion: Optional[bool] = None


@dataclass(frozen=True)
class TradingCostProfile:
    """Fee and tax assumptions applied to a rebalance estimation."""

    jp_equity_fee: BrokerageFeeSchedule = BrokerageFeeSchedule(
        schedule_type=FeeScheduleType.PERCENTAGE,
        rate=0.001,
        min_fee_jpy=0.0,
        label="国内株 定率0.1%",
    )
    us_equity_fee: BrokerageFeeSchedule = BrokerageFeeSchedule(
        schedule_type=FeeScheduleType.PERCENTAGE,
        rate=0.00495,
        min_fee_jpy=0.0,
        label="米国株 定率0.495%",
    )
    fx_fee: FxFeeSchedule = FxFeeSchedule(
        mode=FxFeeMode.SPREAD_PER_USD,
        spread_jpy_per_unit=0.25,
        label="為替スプレッド 25銭/USD",
    )
    usdjpy: Optional[float] = None
    deduct_sell_fee_from_gain: bool = False
    tax_rate: float = JAPAN_EQUITY_TAX_RATE
    rounding: str = "floor"


@dataclass(frozen=True)
class RebalanceTradeCostBreakdown:
    """Per-trade cost, tax, cash-flow, and net P&L breakdown."""

    symbol: str
    side: str
    asset_class: str
    account_type: str
    trade_amount_jpy: float
    brokerage_fee_jpy: float
    fx_fee_jpy: float
    total_fee_jpy: float
    gross_realized_gain_jpy: float
    taxable_gain_jpy: float
    tax_jpy: float
    total_cost_and_tax_jpy: float
    net_cash_flow_jpy: float
    net_realized_pnl_jpy: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "symbol": self.symbol,
            "side": self.side,
            "asset_class": self.asset_class,
            "account_type": self.account_type,
            "trade_amount_jpy": self.trade_amount_jpy,
            "brokerage_fee_jpy": self.brokerage_fee_jpy,
            "fx_fee_jpy": self.fx_fee_jpy,
            "total_fee_jpy": self.total_fee_jpy,
            "gross_realized_gain_jpy": self.gross_realized_gain_jpy,
            "taxable_gain_jpy": self.taxable_gain_jpy,
            "tax_jpy": self.tax_jpy,
            "total_cost_and_tax_jpy": self.total_cost_and_tax_jpy,
            "net_cash_flow_jpy": self.net_cash_flow_jpy,
            "net_realized_pnl_jpy": self.net_realized_pnl_jpy,
        }


@dataclass(frozen=True)
class RebalanceCostSummary:
    """Aggregated rebalance cost and net realized P&L summary."""

    trades: tuple[RebalanceTradeCostBreakdown, ...]
    total_sell_amount_jpy: float
    total_buy_amount_jpy: float
    total_turnover_jpy: float
    total_brokerage_fee_jpy: float
    total_fx_fee_jpy: float
    total_fee_jpy: float
    total_gross_realized_gain_jpy: float
    total_tax_jpy: float
    total_cost_and_tax_jpy: float
    net_realized_pnl_jpy: float
    net_cash_flow_jpy: float
    cost_drag_ratio: float
    assumptions: tuple[str, ...]
    disclaimer: str = PAST_DATA_DISCLAIMER

    def to_dict(self) -> dict[str, Any]:
        return {
            "trades": [t.to_dict() for t in self.trades],
            "total_sell_amount_jpy": self.total_sell_amount_jpy,
            "total_buy_amount_jpy": self.total_buy_amount_jpy,
            "total_turnover_jpy": self.total_turnover_jpy,
            "total_brokerage_fee_jpy": self.total_brokerage_fee_jpy,
            "total_fx_fee_jpy": self.total_fx_fee_jpy,
            "total_fee_jpy": self.total_fee_jpy,
            "total_gross_realized_gain_jpy": self.total_gross_realized_gain_jpy,
            "total_tax_jpy": self.total_tax_jpy,
            "total_cost_and_tax_jpy": self.total_cost_and_tax_jpy,
            "net_realized_pnl_jpy": self.net_realized_pnl_jpy,
            "net_cash_flow_jpy": self.net_cash_flow_jpy,
            "cost_drag_ratio": self.cost_drag_ratio,
            "assumptions": list(self.assumptions),
            "disclaimer": self.disclaimer,
        }


def _resolve_sell_gain_jpy(trade: RebalanceTradeInput) -> Decimal:
    if trade.realized_gain_jpy is not None and trade.cost_basis_jpy is not None:
        raise TradingCostError(
            f"{trade.symbol}: realized_gain_jpy と cost_basis_jpy は同時に指定できません。"
        )
    if trade.realized_gain_jpy is not None:
        return _to_decimal(trade.realized_gain_jpy, f"{trade.symbol}.realized_gain_jpy", allow_negative=True)
    if trade.cost_basis_jpy is not None:
        amount = _to_decimal(trade.trade_amount_jpy, f"{trade.symbol}.trade_amount_jpy")
        basis = _to_decimal(trade.cost_basis_jpy, f"{trade.symbol}.cost_basis_jpy")
        return amount - basis
    raise TradingCostError(
        f"{trade.symbol}: 売却レッグには realized_gain_jpy または cost_basis_jpy の明示が必要です（0埋め禁止）。"
    )


def estimate_rebalance_costs(
    trades: Sequence[RebalanceTradeInput],
    profile: TradingCostProfile,
) -> RebalanceCostSummary:
    """Estimate brokerage fees, FX fees, capital gains tax, and net realized P&L for a rebalance."""
    breakdowns: list[RebalanceTradeCostBreakdown] = []

    total_sell = Decimal("0")
    total_buy = Decimal("0")
    total_brokerage = Decimal("0")
    total_fx = Decimal("0")
    total_gross_gain = Decimal("0")
    total_tax = Decimal("0")
    total_net_cash = Decimal("0")
    total_net_pnl = Decimal("0")

    for trade in trades:
        amount = _to_decimal(trade.trade_amount_jpy, f"{trade.symbol}.trade_amount_jpy")
        if amount == 0:
            continue

        if trade.asset_class == AssetClass.JPY_CASH:
            brokerage_fee = Decimal("0")
            fx_fee = Decimal("0")
        else:
            schedule = (
                profile.us_equity_fee
                if trade.asset_class == AssetClass.US_EQUITY
                else profile.jp_equity_fee
            )
            b_res = calculate_brokerage_fee(float(amount), schedule, rounding=profile.rounding)
            brokerage_fee = _to_decimal(b_res.fee_jpy, "brokerage_fee_jpy")

            needs_fx = (
                trade.uses_fx_conversion
                if trade.uses_fx_conversion is not None
                else (trade.asset_class == AssetClass.US_EQUITY)
            )
            if needs_fx:
                fx_res = calculate_fx_fee(
                    float(amount),
                    profile.fx_fee,
                    fx_rate=profile.usdjpy,
                    rounding=profile.rounding,
                )
                fx_fee = _to_decimal(fx_res.fee_jpy, "fx_fee_jpy")
            else:
                fx_fee = Decimal("0")

        trade_total_fee = brokerage_fee + fx_fee

        if trade.side == TradeSide.SELL:
            total_sell += amount
            gross_gain = _resolve_sell_gain_jpy(trade)
            deduct = float(brokerage_fee) if profile.deduct_sell_fee_from_gain else 0.0
            tax_res = calculate_capital_gains_tax(
                float(gross_gain),
                trade.account_type,
                deductible_fee_jpy=deduct,
                tax_rate=profile.tax_rate,
                rounding=profile.rounding,
            )
            tax_d = _to_decimal(tax_res.tax_jpy, "tax_jpy")
            taxable_d = _to_decimal(tax_res.taxable_gain_jpy, "taxable_gain_jpy")
            total_cost_and_tax = trade_total_fee + tax_d
            net_cash_flow = amount - total_cost_and_tax
            net_pnl = gross_gain - total_cost_and_tax
            total_gross_gain += gross_gain
            total_tax += tax_d
        elif trade.side == TradeSide.BUY:
            total_buy += amount
            gross_gain = Decimal("0")
            taxable_d = Decimal("0")
            tax_d = Decimal("0")
            total_cost_and_tax = trade_total_fee
            net_cash_flow = -(amount + trade_total_fee)
            net_pnl = -trade_total_fee
        else:
            raise TradingCostError(f"未対応の売買区分です: {trade.side!r}")

        total_brokerage += brokerage_fee
        total_fx += fx_fee
        total_net_cash += net_cash_flow
        total_net_pnl += net_pnl

        breakdowns.append(
            RebalanceTradeCostBreakdown(
                symbol=trade.symbol,
                side=trade.side.value,
                asset_class=trade.asset_class.value,
                account_type=_coerce_account_type(trade.account_type).value,
                trade_amount_jpy=float(amount),
                brokerage_fee_jpy=float(brokerage_fee),
                fx_fee_jpy=float(fx_fee),
                total_fee_jpy=float(trade_total_fee),
                gross_realized_gain_jpy=float(gross_gain),
                taxable_gain_jpy=float(taxable_d),
                tax_jpy=float(tax_d),
                total_cost_and_tax_jpy=float(total_cost_and_tax),
                net_cash_flow_jpy=float(net_cash_flow),
                net_realized_pnl_jpy=float(net_pnl),
            )
        )

    total_turnover = total_sell + total_buy
    total_fee = total_brokerage + total_fx
    total_cost_tax = total_fee + total_tax
    cost_drag = float(total_cost_tax / total_turnover) if total_turnover > 0 else 0.0

    deduct_note = (
        "売却時の売買手数料を譲渡費用として課税譲渡益から控除して試算。"
        if profile.deduct_sell_fee_from_gain
        else "指定された譲渡益に対し税率を直接適用して試算（売却手数料の譲渡費用控除は未反映）。"
    )
    assumptions = (
        f"課税口座の税率は {profile.tax_rate * 100:.3f}%（所得税15%・復興特別所得税0.315%・住民税5%）を前提とした試算です。",
        "NISA口座の譲渡益は非課税（0%）、他口座との損益通算・繰越控除は本試算の対象外です。",
        deduct_note,
        "端数処理は1円未満切り捨て（rounding='floor'）を既定としています。実際の証券会社明細とは1円前後の差異が生じる場合があります。",
    )

    return RebalanceCostSummary(
        trades=tuple(breakdowns),
        total_sell_amount_jpy=float(total_sell),
        total_buy_amount_jpy=float(total_buy),
        total_turnover_jpy=float(total_turnover),
        total_brokerage_fee_jpy=float(total_brokerage),
        total_fx_fee_jpy=float(total_fx),
        total_fee_jpy=float(total_fee),
        total_gross_realized_gain_jpy=float(total_gross_gain),
        total_tax_jpy=float(total_tax),
        total_cost_and_tax_jpy=float(total_cost_tax),
        net_realized_pnl_jpy=float(total_net_pnl),
        net_cash_flow_jpy=float(total_net_cash),
        cost_drag_ratio=cost_drag,
        assumptions=assumptions,
    )


# ---------------------------------------------------------------------------
# 5. Cost-Adjusted Weakness Improvement Simulation Interface
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PositionTaxContext:
    """Per-symbol account and unrealized gain assumptions for cost-adjusted what-if simulations."""

    symbol: str
    account_type: AccountType = AccountType.TOKUTEI_WITHHOLDING
    unrealized_gain_ratio: float = 0.0
    asset_class: Optional[AssetClass] = None

    def __post_init__(self) -> None:
        ratio = float(_to_decimal(self.unrealized_gain_ratio, "unrealized_gain_ratio", allow_negative=True))
        if ratio >= 1.0:
            raise TradingCostError(
                f"{self.symbol}: unrealized_gain_ratio は 1.0 未満である必要があります: {ratio!r}"
            )


@dataclass(frozen=True)
class CostAdjustedImprovementSimulation:
    """Wraps a `weakness_diagnosis.ImprovementSimulationResult` with rebalance fees and tax."""

    simulation_id: str
    rule_id: str
    label: str
    portfolio_base_value_jpy: float
    baseline_var_jpy: float
    simulated_var_jpy: float
    var_reduction_jpy: float
    baseline_es_jpy: float
    simulated_es_jpy: float
    es_reduction_jpy: float
    rebalance_costs: RebalanceCostSummary
    post_cost_portfolio_value_jpy: float
    cost_to_portfolio_ratio: float
    cost_to_var_reduction_ratio: Optional[float]
    summary_text: str
    assumptions: tuple[str, ...]
    disclaimer: str = PAST_DATA_DISCLAIMER

    def to_dict(self) -> dict[str, Any]:
        return {
            "simulation_id": self.simulation_id,
            "rule_id": self.rule_id,
            "label": self.label,
            "portfolio_base_value_jpy": self.portfolio_base_value_jpy,
            "baseline_var_jpy": self.baseline_var_jpy,
            "simulated_var_jpy": self.simulated_var_jpy,
            "var_reduction_jpy": self.var_reduction_jpy,
            "baseline_es_jpy": self.baseline_es_jpy,
            "simulated_es_jpy": self.simulated_es_jpy,
            "es_reduction_jpy": self.es_reduction_jpy,
            "rebalance_costs": self.rebalance_costs.to_dict(),
            "post_cost_portfolio_value_jpy": self.post_cost_portfolio_value_jpy,
            "cost_to_portfolio_ratio": self.cost_to_portfolio_ratio,
            "cost_to_var_reduction_ratio": self.cost_to_var_reduction_ratio,
            "summary_text": self.summary_text,
            "assumptions": list(self.assumptions),
            "disclaimer": self.disclaimer,
        }


def _infer_asset_class_for_symbol(
    symbol: str,
    context: Optional[PositionTaxContext],
    asset_classes: Optional[Mapping[str, AssetClass]],
) -> AssetClass:
    if context is not None and context.asset_class is not None:
        return context.asset_class
    if asset_classes is not None and symbol in asset_classes:
        return asset_classes[symbol]
    upper = symbol.upper()
    if upper in ("JPY_CASH", "CASH", "JPY"):
        return AssetClass.JPY_CASH
    if upper.endswith(".T") or upper.endswith(".JP"):
        return AssetClass.JP_EQUITY
    return AssetClass.US_EQUITY


def evaluate_improvement_simulation_with_costs(
    simulation: ImprovementSimulationResult,
    *,
    portfolio_base_value_jpy: float,
    cost_profile: TradingCostProfile,
    position_contexts: Optional[Mapping[str, PositionTaxContext]] = None,
    asset_classes: Optional[Mapping[str, AssetClass]] = None,
    default_account_type: AccountType = AccountType.TOKUTEI_WITHHOLDING,
) -> CostAdjustedImprovementSimulation:
    """Attach transaction fee, FX fee, and capital gains tax estimates to a what-if VaR simulation.

    Translates `simulation.weight_changes` into buy/sell legs scaled by `portfolio_base_value_jpy`
    without modifying the underlying `ImprovementSimulationResult` calculation.
    """
    base_d = _to_decimal(portfolio_base_value_jpy, "portfolio_base_value_jpy")
    if base_d <= 0:
        raise TradingCostError(
            f"portfolio_base_value_jpy は正の値を指定してください: {portfolio_base_value_jpy!r}"
        )

    ctx_map = dict(position_contexts or {})
    trades: list[RebalanceTradeInput] = []

    for sym, (old_w, new_w) in simulation.weight_changes.items():
        delta_w = _to_decimal(new_w, f"{sym}.new_weight") - _to_decimal(old_w, f"{sym}.old_weight")
        if abs(delta_w) <= Decimal("1e-12"):
            continue
        ctx = ctx_map.get(sym)
        ac = _infer_asset_class_for_symbol(sym, ctx, asset_classes)
        if ac == AssetClass.JPY_CASH:
            continue

        trade_amt = abs(delta_w) * base_d
        acct = ctx.account_type if ctx is not None else default_account_type

        if delta_w < 0:
            gain_ratio = (
                _to_decimal(ctx.unrealized_gain_ratio, f"{sym}.unrealized_gain_ratio", allow_negative=True)
                if ctx is not None
                else Decimal("0")
            )
            realized_gain = trade_amt * gain_ratio
            trades.append(
                RebalanceTradeInput(
                    symbol=sym,
                    side=TradeSide.SELL,
                    trade_amount_jpy=float(trade_amt),
                    asset_class=ac,
                    account_type=acct,
                    realized_gain_jpy=float(realized_gain),
                )
            )
        else:
            trades.append(
                RebalanceTradeInput(
                    symbol=sym,
                    side=TradeSide.BUY,
                    trade_amount_jpy=float(trade_amt),
                    asset_class=ac,
                    account_type=acct,
                )
            )

    rebalance = estimate_rebalance_costs(trades, cost_profile)

    var_reduction = float(simulation.baseline_var_jpy - simulation.simulated_var_jpy)
    es_reduction = float(simulation.baseline_es_jpy - simulation.simulated_es_jpy)
    total_cost_tax = rebalance.total_cost_and_tax_jpy
    post_cost_val = float(base_d) - total_cost_tax
    cost_to_portfolio = total_cost_tax / float(base_d)
    cost_to_var_red = (total_cost_tax / var_reduction) if var_reduction > 1e-9 else None

    summary_text = (
        f"仮定シミュレーション「{simulation.label}」では、過去データ上の1日VaR変化は "
        f"{round(simulation.delta_var_jpy):+,}円（{round(simulation.baseline_var_jpy):,}円 → "
        f"{round(simulation.simulated_var_jpy):,}円）となる一方、"
        f"リバランスに伴う試算コスト・税額合計は {round(total_cost_tax):,}円"
        f"（手数料 {round(rebalance.total_fee_jpy):,}円・税金 {round(rebalance.total_tax_jpy):,}円、"
        f"評価額比 {cost_to_portfolio * 100:.2f}%）です。"
    )

    combined_assumptions = tuple(simulation.assumptions) + rebalance.assumptions + (
        "ウェイト変化に伴う売買額は基準評価額にウェイト差分を乗じた試算値であり、約定スリッページ・単元株制約は含みません。",
    )

    return CostAdjustedImprovementSimulation(
        simulation_id=simulation.simulation_id,
        rule_id=simulation.rule_id,
        label=simulation.label,
        portfolio_base_value_jpy=float(base_d),
        baseline_var_jpy=float(simulation.baseline_var_jpy),
        simulated_var_jpy=float(simulation.simulated_var_jpy),
        var_reduction_jpy=var_reduction,
        baseline_es_jpy=float(simulation.baseline_es_jpy),
        simulated_es_jpy=float(simulation.simulated_es_jpy),
        es_reduction_jpy=es_reduction,
        rebalance_costs=rebalance,
        post_cost_portfolio_value_jpy=post_cost_val,
        cost_to_portfolio_ratio=cost_to_portfolio,
        cost_to_var_reduction_ratio=cost_to_var_red,
        summary_text=summary_text,
        assumptions=combined_assumptions,
    )
