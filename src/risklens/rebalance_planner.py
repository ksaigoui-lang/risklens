"""Concentration warnings and target-allocation rebalance diff + cost estimation layer.

Design constraints:
- Purely additive standalone module; touches no existing files or UI assets.
- Reuses `risklens.trading_costs` for all brokerage fee, FX fee, and capital gains tax math.
- Zero network calls and zero `gs_quant` imports.
- Strictly presents allocation differences and hypothetical costs ("差分とコストの提示");
  never uses investment advice, recommendation, or predictive wording.
- When a taxable sell leg lacks cost basis (`total_cost_basis_jpy is None`), stops tax
  calculation for that leg and returns an explicit reason rather than zero-filling.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal
from enum import Enum
import math
from typing import Any, Mapping, Optional, Sequence

from risklens.client_profiles import PAST_DATA_DISCLAIMER
from risklens.shock import AssetClass, HoldingInput
from risklens.trading_costs import (
    AccountType,
    RebalanceTradeInput,
    TradeSide,
    TradingCostProfile,
    calculate_brokerage_fee,
    calculate_capital_gains_tax,
    calculate_fx_fee,
    estimate_rebalance_costs,
)
from risklens.weakness_diagnosis import KNOWN_TICKER_SECTORS

TAX_MISSING_COST_BASIS_REASON = (
    "取得原価が未指定のため譲渡益課税を算出不可（0埋めしません）。"
)


class RebalancePlanError(ValueError):
    """Raised when concentration or rebalance inputs are invalid."""


class WarningLevel(str, Enum):
    """Three-tier concentration warning severity."""

    OK = "ok"
    CAUTION = "caution"
    HIGH = "high"


WARNING_LEVEL_LABELS: dict[WarningLevel, str] = {
    WarningLevel.OK: "水準内",
    WarningLevel.CAUTION: "注意",
    WarningLevel.HIGH: "高警告",
}

_WARNING_RANK: dict[WarningLevel, int] = {
    WarningLevel.OK: 0,
    WarningLevel.CAUTION: 1,
    WarningLevel.HIGH: 2,
}


@dataclass(frozen=True)
class ConcentrationThresholds:
    """Explicit numeric thresholds for the 5 concentration warning checks."""

    top1_caution: float = 0.35
    top1_high: float = 0.50
    top3_caution: float = 0.80
    top3_high: float = 0.90
    hhi_caution: float = 0.30
    hhi_high: float = 0.45
    sector_caution: float = 0.40
    sector_high: float = 0.60
    currency_caution: float = 0.60
    currency_high: float = 0.80


@dataclass(frozen=True)
class ConcentrationWarningItem:
    """One concentration metric check with warning level and a single-line factual interpretation."""

    metric_id: str
    label: str
    level: str
    level_label: str
    value: float
    threshold_caution: float
    threshold_high: float
    detail: dict[str, Any]
    interpretation: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "metric_id": self.metric_id,
            "label": self.label,
            "level": self.level,
            "level_label": self.level_label,
            "value": self.value,
            "threshold_caution": self.threshold_caution,
            "threshold_high": self.threshold_high,
            "detail": dict(self.detail),
            "interpretation": self.interpretation,
        }


@dataclass(frozen=True)
class ConcentrationWarningReport:
    """Aggregated concentration warning result across top1, top3, HHI, sector, and currency."""

    overall_level: str
    overall_level_label: str
    total_value_jpy: float
    holding_count: int
    warnings: tuple[ConcentrationWarningItem, ...]
    active_warnings: tuple[ConcentrationWarningItem, ...]
    summary_line: str
    disclaimer: str = PAST_DATA_DISCLAIMER

    def to_dict(self) -> dict[str, Any]:
        return {
            "overall_level": self.overall_level,
            "overall_level_label": self.overall_level_label,
            "total_value_jpy": self.total_value_jpy,
            "holding_count": self.holding_count,
            "warnings": [w.to_dict() for w in self.warnings],
            "active_warnings": [w.to_dict() for w in self.active_warnings],
            "summary_line": self.summary_line,
            "disclaimer": self.disclaimer,
        }


def _classify_level(value: float, caution: float, high: float) -> WarningLevel:
    if value >= high - 1e-12:
        return WarningLevel.HIGH
    if value >= caution - 1e-12:
        return WarningLevel.CAUTION
    return WarningLevel.OK


def _resolve_sector(
    symbol: str,
    asset_class: AssetClass,
    sector_map: Optional[Mapping[str, str]],
) -> Optional[str]:
    if asset_class == AssetClass.JPY_CASH:
        return None
    if sector_map is not None:
        raw = sector_map.get(symbol)
        if raw is not None and str(raw).strip():
            return str(raw).strip()
    return KNOWN_TICKER_SECTORS.get(symbol)


def _compute_holding_values_jpy(
    holdings: Sequence[HoldingInput],
    usdjpy: Optional[float],
) -> tuple[dict[str, float], dict[str, str], dict[str, AssetClass], float]:
    if not holdings:
        raise RebalancePlanError("holdings は1銘柄以上指定してください。")

    values: dict[str, float] = {}
    names: dict[str, str] = {}
    classes: dict[str, AssetClass] = {}

    for h in holdings:
        sym = h.symbol.strip()
        if not sym:
            raise RebalancePlanError("symbol が空の保有データが含まれています。")
        if sym in values:
            raise RebalancePlanError(f"symbol が重複しています: {sym!r}")
        if not math.isfinite(float(h.market_value_native)) or float(h.market_value_native) < 0.0:
            raise RebalancePlanError(
                f"{sym}: market_value_native は 0 以上の有限値を指定してください。"
            )

        if h.asset_class == AssetClass.US_EQUITY:
            if usdjpy is None or not math.isfinite(float(usdjpy)) or float(usdjpy) <= 0.0:
                raise RebalancePlanError(
                    f"{sym}: 米国株の円換算には正の usdjpy レートが必要です。"
                )
            val_jpy = float(h.market_value_native) * float(usdjpy)
        else:
            val_jpy = float(h.market_value_native)

        values[sym] = val_jpy
        names[sym] = h.name or sym
        classes[sym] = h.asset_class

    total_jpy = float(sum(values.values()))
    if total_jpy <= 0.0:
        raise RebalancePlanError("ポートフォリオ合計評価額は正の値である必要があります。")
    return values, names, classes, total_jpy


def evaluate_concentration_warnings(
    holdings: Sequence[HoldingInput],
    *,
    usdjpy: Optional[float] = None,
    sector_map: Optional[Mapping[str, str]] = None,
    thresholds: ConcentrationThresholds = ConcentrationThresholds(),
) -> ConcentrationWarningReport:
    """Evaluate 5 concentration metrics (top1, top3, HHI, sector bias, currency bias)."""
    values, names, classes, total_jpy = _compute_holding_values_jpy(holdings, usdjpy)
    weights = {sym: val / total_jpy for sym, val in values.items()}
    sorted_w = sorted(weights.items(), key=lambda kv: (-kv[1], kv[0]))
    n_holdings = len(sorted_w)

    items: list[ConcentrationWarningItem] = []

    # 1. Top-1 weight
    top1_sym, top1_w = sorted_w[0]
    top1_lv = _classify_level(top1_w, thresholds.top1_caution, thresholds.top1_high)
    if top1_lv == WarningLevel.OK:
        top1_interp = f"上位1銘柄（{top1_sym}）の比率は {top1_w * 100:.1f}% で、基準水準内です。"
    else:
        top1_interp = (
            f"上位1銘柄（{top1_sym}）が {top1_w * 100:.1f}% を占めており、"
            "個別銘柄の変動が全体評価額へ強く波及しやすい構成です。"
        )
    items.append(
        ConcentrationWarningItem(
            metric_id="top1",
            label="上位1銘柄集中度",
            level=top1_lv.value,
            level_label=WARNING_LEVEL_LABELS[top1_lv],
            value=top1_w,
            threshold_caution=thresholds.top1_caution,
            threshold_high=thresholds.top1_high,
            detail={"symbol": top1_sym, "name": names[top1_sym]},
            interpretation=top1_interp,
        )
    )

    # 2. Top-3 combined weight (evaluated when n_holdings >= 4)
    top3_pairs = sorted_w[:3]
    top3_w = float(sum(w for _, w in top3_pairs))
    if n_holdings >= 4:
        top3_lv = _classify_level(top3_w, thresholds.top3_caution, thresholds.top3_high)
        if top3_lv == WarningLevel.OK:
            top3_interp = f"上位3銘柄の合計比率は {top3_w * 100:.1f}%（全{n_holdings}銘柄）で、基準水準内です。"
        else:
            top3_interp = (
                f"上位3銘柄の合計比率が {top3_w * 100:.1f}% に達しており、"
                "少数銘柄の値動きが全体の大半を規定しやすい状態です。"
            )
    else:
        top3_lv = WarningLevel.OK
        top3_interp = (
            f"保有銘柄数が {n_holdings} 銘柄のため上位3銘柄合計は {top3_w * 100:.1f}% となり、"
            "4銘柄以上向けの閾値判定対象外です。"
        )
    items.append(
        ConcentrationWarningItem(
            metric_id="top3",
            label="上位3銘柄合計",
            level=top3_lv.value,
            level_label=WARNING_LEVEL_LABELS[top3_lv],
            value=top3_w,
            threshold_caution=thresholds.top3_caution,
            threshold_high=thresholds.top3_high,
            detail={
                "symbols": [s for s, _ in top3_pairs],
                "n_holdings": n_holdings,
                "evaluated": n_holdings >= 4,
            },
            interpretation=top3_interp,
        )
    )

    # 3. HHI (Herfindahl-Hirschman Index)
    hhi = float(sum(w * w for w in weights.values()))
    hhi_lv = _classify_level(hhi, thresholds.hhi_caution, thresholds.hhi_high)
    eff_n = (1.0 / hhi) if hhi > 0.0 else 0.0
    if hhi_lv == WarningLevel.OK:
        hhi_interp = f"HHI は {hhi:.3f}（実効銘柄数 {eff_n:.1f}）で、銘柄分散は基準水準内です。"
    else:
        hhi_interp = (
            f"HHI が {hhi:.3f}（実効銘柄数 {eff_n:.1f}）と高く、"
            "ウェイトが一部銘柄に偏在した構成になっています。"
        )
    items.append(
        ConcentrationWarningItem(
            metric_id="hhi",
            label="HHI（ハーフィンダール指数）",
            level=hhi_lv.value,
            level_label=WARNING_LEVEL_LABELS[hhi_lv],
            value=hhi,
            threshold_caution=thresholds.hhi_caution,
            threshold_high=thresholds.hhi_high,
            detail={"effective_n": round(eff_n, 2), "n_holdings": n_holdings},
            interpretation=hhi_interp,
        )
    )

    # 4. Sector bias
    sector_weights: dict[str, float] = {}
    sector_symbols: dict[str, list[str]] = {}
    unclassified_weight = 0.0
    for sym, w in weights.items():
        if classes[sym] == AssetClass.JPY_CASH:
            continue
        sec = _resolve_sector(sym, classes[sym], sector_map)
        if sec is None:
            unclassified_weight += w
        else:
            sector_weights[sec] = sector_weights.get(sec, 0.0) + w
            sector_symbols.setdefault(sec, []).append(sym)

    if sector_weights:
        top_sector, top_sector_w = max(sector_weights.items(), key=lambda kv: (kv[1], kv[0]))
        sec_lv = _classify_level(top_sector_w, thresholds.sector_caution, thresholds.sector_high)
        if sec_lv == WarningLevel.OK:
            sec_interp = f"最大セクター「{top_sector}」の比率は {top_sector_w * 100:.1f}% で、基準水準内です。"
        else:
            sec_interp = (
                f"「{top_sector}」セクターが {top_sector_w * 100:.1f}% を占めており、"
                "同一業種に共通する要因の影響が重なりやすい構成です。"
            )
    else:
        top_sector = None
        top_sector_w = 0.0
        sec_lv = WarningLevel.OK
        sec_interp = "セクター判定対象の株式銘柄がないか未分類のため、セクター偏りは基準水準内です。"
    items.append(
        ConcentrationWarningItem(
            metric_id="sector_bias",
            label="セクター偏り",
            level=sec_lv.value,
            level_label=WARNING_LEVEL_LABELS[sec_lv],
            value=top_sector_w,
            threshold_caution=thresholds.sector_caution,
            threshold_high=thresholds.sector_high,
            detail={
                "top_sector": top_sector,
                "symbols": sorted(sector_symbols.get(top_sector, [])) if top_sector else [],
                "unclassified_weight": unclassified_weight,
            },
            interpretation=sec_interp,
        )
    )

    # 5. Currency bias (USD-denominated share)
    usd_share = float(
        sum(w for sym, w in weights.items() if classes[sym] == AssetClass.US_EQUITY)
    )
    jpy_share = max(0.0, 1.0 - usd_share)
    cur_lv = _classify_level(usd_share, thresholds.currency_caution, thresholds.currency_high)
    if cur_lv == WarningLevel.OK:
        cur_interp = f"米ドル建て資産比率は {usd_share * 100:.1f}%（円建て {jpy_share * 100:.1f}%）で、基準水準内です。"
    else:
        cur_interp = (
            f"米ドル建て資産が {usd_share * 100:.1f}% を占めており、"
            "ドル円レートの変動が円建て評価額に直接影響しやすい構成です。"
        )
    items.append(
        ConcentrationWarningItem(
            metric_id="currency_bias",
            label="通貨偏り（米ドル建て比率）",
            level=cur_lv.value,
            level_label=WARNING_LEVEL_LABELS[cur_lv],
            value=usd_share,
            threshold_caution=thresholds.currency_caution,
            threshold_high=thresholds.currency_high,
            detail={"usd_share": usd_share, "jpy_share": jpy_share},
            interpretation=cur_interp,
        )
    )

    overall_enum = max((WarningLevel(it.level) for it in items), key=lambda lv: _WARNING_RANK[lv])
    active = tuple(it for it in items if it.level != WarningLevel.OK.value)
    if not active:
        summary_line = "5項目の集中度チェックはすべて基準水準内です。"
    else:
        active_names = "・".join(it.label for it in active)
        summary_line = (
            f"{len(active)}項目（{active_names}）が基準閾値を超過しています"
            f"（最高警告レベル：{WARNING_LEVEL_LABELS[overall_enum]}）。"
        )

    return ConcentrationWarningReport(
        overall_level=overall_enum.value,
        overall_level_label=WARNING_LEVEL_LABELS[overall_enum],
        total_value_jpy=total_jpy,
        holding_count=n_holdings,
        warnings=tuple(items),
        active_warnings=active,
        summary_line=summary_line,
    )


# ---------------------------------------------------------------------------
# Target-Allocation Rebalance Diff + Cost Estimation (差分とコストの提示)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class HoldingTaxInfo:
    """Account type and total acquisition cost basis for one holding."""

    symbol: str
    account_type: AccountType = AccountType.TOKUTEI_WITHHOLDING
    total_cost_basis_jpy: Optional[float] = None
    uses_fx_conversion: Optional[bool] = None

    def __post_init__(self) -> None:
        if self.total_cost_basis_jpy is not None:
            val = float(self.total_cost_basis_jpy)
            if not math.isfinite(val) or val < 0.0:
                raise RebalancePlanError(
                    f"{self.symbol}: total_cost_basis_jpy は 0 以上の有限値を指定してください。"
                )


@dataclass(frozen=True)
class RebalanceLegPlan:
    """Single holding's target allocation diff, trade amount, fee, and tax breakdown."""

    symbol: str
    name: str
    asset_class: str
    account_type: str
    current_value_jpy: float
    current_weight: float
    target_value_jpy: float
    target_weight: float
    delta_jpy: float
    side: str
    trade_amount_jpy: float
    brokerage_fee_jpy: float
    fx_fee_jpy: float
    total_fee_jpy: float
    tax_available: bool
    tax_unavailable_reason: Optional[str]
    allocated_cost_basis_jpy: Optional[float]
    gross_realized_gain_jpy: Optional[float]
    taxable_gain_jpy: Optional[float]
    tax_jpy: Optional[float]
    total_cost_and_tax_jpy: Optional[float]
    net_realized_pnl_jpy: Optional[float]
    net_cash_flow_jpy: Optional[float]

    def to_dict(self) -> dict[str, Any]:
        return {
            "symbol": self.symbol,
            "name": self.name,
            "asset_class": self.asset_class,
            "account_type": self.account_type,
            "current_value_jpy": self.current_value_jpy,
            "current_weight": self.current_weight,
            "target_value_jpy": self.target_value_jpy,
            "target_weight": self.target_weight,
            "delta_jpy": self.delta_jpy,
            "side": self.side,
            "trade_amount_jpy": self.trade_amount_jpy,
            "brokerage_fee_jpy": self.brokerage_fee_jpy,
            "fx_fee_jpy": self.fx_fee_jpy,
            "total_fee_jpy": self.total_fee_jpy,
            "tax_available": self.tax_available,
            "tax_unavailable_reason": self.tax_unavailable_reason,
            "allocated_cost_basis_jpy": self.allocated_cost_basis_jpy,
            "gross_realized_gain_jpy": self.gross_realized_gain_jpy,
            "taxable_gain_jpy": self.taxable_gain_jpy,
            "tax_jpy": self.tax_jpy,
            "total_cost_and_tax_jpy": self.total_cost_and_tax_jpy,
            "net_realized_pnl_jpy": self.net_realized_pnl_jpy,
            "net_cash_flow_jpy": self.net_cash_flow_jpy,
        }


@dataclass(frozen=True)
class RebalancePlanResult:
    """Target-allocation diff and cost/tax estimation summary (never fills missing tax with 0)."""

    total_value_jpy: float
    legs: tuple[RebalanceLegPlan, ...]
    total_sell_amount_jpy: float
    total_buy_amount_jpy: float
    net_trade_difference_jpy: float
    total_turnover_jpy: float
    total_brokerage_fee_jpy: float
    total_fx_fee_jpy: float
    total_fee_jpy: float
    tax_calculation_complete: bool
    tax_unavailable_symbols: tuple[str, ...]
    tax_unavailable_reasons: dict[str, str]
    total_gross_realized_gain_jpy: Optional[float]
    total_tax_jpy: Optional[float]
    total_cost_and_tax_jpy: Optional[float]
    net_realized_pnl_jpy: Optional[float]
    net_cash_flow_jpy: Optional[float]
    summary_text: str
    assumptions: tuple[str, ...]
    disclaimer: str = PAST_DATA_DISCLAIMER

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_value_jpy": self.total_value_jpy,
            "legs": [leg.to_dict() for leg in self.legs],
            "total_sell_amount_jpy": self.total_sell_amount_jpy,
            "total_buy_amount_jpy": self.total_buy_amount_jpy,
            "net_trade_difference_jpy": self.net_trade_difference_jpy,
            "total_turnover_jpy": self.total_turnover_jpy,
            "total_brokerage_fee_jpy": self.total_brokerage_fee_jpy,
            "total_fx_fee_jpy": self.total_fx_fee_jpy,
            "total_fee_jpy": self.total_fee_jpy,
            "tax_calculation_complete": self.tax_calculation_complete,
            "tax_unavailable_symbols": list(self.tax_unavailable_symbols),
            "tax_unavailable_reasons": dict(self.tax_unavailable_reasons),
            "total_gross_realized_gain_jpy": self.total_gross_realized_gain_jpy,
            "total_tax_jpy": self.total_tax_jpy,
            "total_cost_and_tax_jpy": self.total_cost_and_tax_jpy,
            "net_realized_pnl_jpy": self.net_realized_pnl_jpy,
            "net_cash_flow_jpy": self.net_cash_flow_jpy,
            "summary_text": self.summary_text,
            "assumptions": list(self.assumptions),
            "disclaimer": self.disclaimer,
        }


def _infer_target_asset_class(
    symbol: str,
    existing_classes: Mapping[str, AssetClass],
    target_asset_classes: Optional[Mapping[str, AssetClass]],
) -> AssetClass:
    if target_asset_classes is not None and symbol in target_asset_classes:
        return target_asset_classes[symbol]
    if symbol in existing_classes:
        return existing_classes[symbol]
    upper = symbol.upper()
    if upper in ("JPY_CASH", "CASH", "JPY"):
        return AssetClass.JPY_CASH
    if upper.endswith(".T") or upper.endswith(".JP"):
        return AssetClass.JP_EQUITY
    return AssetClass.US_EQUITY


def build_rebalance_plan(
    holdings: Sequence[HoldingInput],
    target_weights: Mapping[str, float],
    *,
    cost_profile: TradingCostProfile,
    usdjpy: Optional[float] = None,
    tax_infos: Optional[Mapping[str, HoldingTaxInfo]] = None,
    target_asset_classes: Optional[Mapping[str, AssetClass]] = None,
    target_names: Optional[Mapping[str, str]] = None,
    default_account_type: AccountType = AccountType.TOKUTEI_WITHHOLDING,
    min_trade_jpy: float = 1.0,
) -> RebalancePlanResult:
    """Build target-allocation trade diffs and estimate fees/FX/tax via `trading_costs.py`.

    - Target weights must be non-negative and sum to 1.0 (within 1e-6).
    - Sell legs in taxable accounts without `total_cost_basis_jpy` stop tax calculation
      with an explicit reason and never fill tax with 0.
    """
    if not target_weights:
        raise RebalancePlanError("target_weights を指定してください。")

    normalized_targets: dict[str, Decimal] = {}
    weight_sum = Decimal("0")
    for raw_sym, raw_w in target_weights.items():
        sym = raw_sym.strip()
        if not sym:
            raise RebalancePlanError("target_weights に空の symbol が含まれています。")
        w_val = float(raw_w)
        if not math.isfinite(w_val) or w_val < 0.0:
            raise RebalancePlanError(f"{sym}: 目標比率は 0 以上の有限値を指定してください: {raw_w!r}")
        w_dec = Decimal(str(w_val))
        normalized_targets[sym] = w_dec
        weight_sum += w_dec

    if abs(weight_sum - Decimal("1")) > Decimal("1e-6"):
        raise RebalancePlanError(
            f"target_weights の合計は 1.0 である必要があります（現在: {float(weight_sum):.6f}）。"
        )

    effective_usdjpy = usdjpy if usdjpy is not None else cost_profile.usdjpy
    values, names, classes, total_jpy = _compute_holding_values_jpy(holdings, effective_usdjpy)
    total_d = Decimal(str(total_jpy))
    min_trade_d = Decimal(str(max(0.0, float(min_trade_jpy))))

    effective_profile = (
        cost_profile
        if cost_profile.usdjpy is not None or effective_usdjpy is None
        else TradingCostProfile(
            jp_equity_fee=cost_profile.jp_equity_fee,
            us_equity_fee=cost_profile.us_equity_fee,
            fx_fee=cost_profile.fx_fee,
            usdjpy=effective_usdjpy,
            deduct_sell_fee_from_gain=cost_profile.deduct_sell_fee_from_gain,
            tax_rate=cost_profile.tax_rate,
            rounding=cost_profile.rounding,
        )
    )

    tax_info_map = dict(tax_infos or {})
    ordered_symbols: list[str] = list(values.keys())
    for sym in normalized_targets:
        if sym not in values:
            ordered_symbols.append(sym)

    # First pass: compute exact diffs and separate trades whose tax can/cannot be computed.
    leg_meta: list[dict[str, Any]] = []
    calculable_trades: list[RebalanceTradeInput] = []
    tax_unavailable_reasons: dict[str, str] = {}

    for sym in ordered_symbols:
        cur_val = Decimal(str(values.get(sym, 0.0)))
        cur_w = float(cur_val / total_d) if total_d > 0 else 0.0
        tgt_w_dec = normalized_targets.get(sym, Decimal("0"))
        tgt_val = total_d * tgt_w_dec
        delta = tgt_val - cur_val

        ac = _infer_target_asset_class(sym, classes, target_asset_classes)
        name = (
            (target_names.get(sym) if target_names else None)
            or names.get(sym)
            or sym
        )
        tinfo = tax_info_map.get(sym)
        acct = tinfo.account_type if tinfo is not None else default_account_type
        uses_fx = tinfo.uses_fx_conversion if tinfo is not None else None

        if abs(delta) < min_trade_d:
            side = "hold"
            trade_amt = Decimal("0")
        elif delta < 0:
            side = "sell"
            trade_amt = -delta
        else:
            side = "buy"
            trade_amt = delta

        allocated_basis: Optional[Decimal] = None
        realized_gain: Optional[Decimal] = None
        tax_available = True
        tax_reason: Optional[str] = None

        if side == "sell" and ac != AssetClass.JPY_CASH:
            if tinfo is not None and tinfo.total_cost_basis_jpy is not None and cur_val > 0:
                sell_ratio = trade_amt / cur_val
                allocated_basis = Decimal(str(tinfo.total_cost_basis_jpy)) * sell_ratio
                realized_gain = trade_amt - allocated_basis
            elif acct == AccountType.NISA:
                # NISA is legally tax-exempt (0%), even when acquisition cost basis is not provided.
                tax_available = True
                allocated_basis = None
                realized_gain = None
            else:
                tax_available = False
                tax_reason = TAX_MISSING_COST_BASIS_REASON
                tax_unavailable_reasons[sym] = tax_reason

        meta = {
            "symbol": sym,
            "name": name,
            "asset_class": ac,
            "account_type": acct,
            "current_value_jpy": float(cur_val),
            "current_weight": cur_w,
            "target_value_jpy": float(tgt_val),
            "target_weight": float(tgt_w_dec),
            "delta_jpy": float(delta),
            "side": side,
            "trade_amount_jpy": float(trade_amt),
            "uses_fx": uses_fx,
            "tax_available": tax_available,
            "tax_unavailable_reason": tax_reason,
            "allocated_cost_basis_jpy": float(allocated_basis) if allocated_basis is not None else None,
            "realized_gain_jpy": float(realized_gain) if realized_gain is not None else None,
        }
        leg_meta.append(meta)

        if side in ("sell", "buy") and ac != AssetClass.JPY_CASH and tax_available:
            if side == "sell":
                if realized_gain is not None:
                    calculable_trades.append(
                        RebalanceTradeInput(
                            symbol=sym,
                            side=TradeSide.SELL,
                            trade_amount_jpy=float(trade_amt),
                            asset_class=ac,
                            account_type=acct,
                            realized_gain_jpy=float(realized_gain),
                            uses_fx_conversion=uses_fx,
                        )
                    )
                else:
                    # NISA without cost basis: fee is exact, tax is 0 (non-taxable), gain remains None.
                    pass
            else:
                calculable_trades.append(
                    RebalanceTradeInput(
                        symbol=sym,
                        side=TradeSide.BUY,
                        trade_amount_jpy=float(trade_amt),
                        asset_class=ac,
                        account_type=acct,
                        uses_fx_conversion=uses_fx,
                    )
                )

    # Delegate all fully-specified non-cash trades directly to trading_costs.estimate_rebalance_costs
    estimated = estimate_rebalance_costs(calculable_trades, effective_profile)
    by_symbol_breakdown = {b.symbol: b for b in estimated.trades}

    legs: list[RebalanceLegPlan] = []
    total_sell = Decimal("0")
    total_buy = Decimal("0")
    total_brokerage = Decimal("0")
    total_fx = Decimal("0")
    total_tax_acc = Decimal("0")
    total_gain_acc = Decimal("0")
    has_missing_gain_on_sell = False

    for meta in leg_meta:
        sym = meta["symbol"]
        ac: AssetClass = meta["asset_class"]
        acct: AccountType = meta["account_type"]
        side = meta["side"]
        trade_amt_d = Decimal(str(meta["trade_amount_jpy"]))

        if side == "sell":
            total_sell += trade_amt_d
        elif side == "buy":
            total_buy += trade_amt_d

        if side == "hold" or ac == AssetClass.JPY_CASH:
            legs.append(
                RebalanceLegPlan(
                    symbol=sym,
                    name=meta["name"],
                    asset_class=ac.value,
                    account_type=acct.value,
                    current_value_jpy=meta["current_value_jpy"],
                    current_weight=meta["current_weight"],
                    target_value_jpy=meta["target_value_jpy"],
                    target_weight=meta["target_weight"],
                    delta_jpy=meta["delta_jpy"],
                    side=side,
                    trade_amount_jpy=meta["trade_amount_jpy"],
                    brokerage_fee_jpy=0.0,
                    fx_fee_jpy=0.0,
                    total_fee_jpy=0.0,
                    tax_available=True,
                    tax_unavailable_reason=None,
                    allocated_cost_basis_jpy=None,
                    gross_realized_gain_jpy=0.0 if side == "hold" else None,
                    taxable_gain_jpy=0.0,
                    tax_jpy=0.0,
                    total_cost_and_tax_jpy=0.0,
                    net_realized_pnl_jpy=0.0,
                    net_cash_flow_jpy=0.0,
                )
            )
            continue

        if sym in by_symbol_breakdown:
            b = by_symbol_breakdown[sym]
            total_brokerage += Decimal(str(b.brokerage_fee_jpy))
            total_fx += Decimal(str(b.fx_fee_jpy))
            total_tax_acc += Decimal(str(b.tax_jpy))
            total_gain_acc += Decimal(str(b.gross_realized_gain_jpy))
            legs.append(
                RebalanceLegPlan(
                    symbol=sym,
                    name=meta["name"],
                    asset_class=ac.value,
                    account_type=acct.value,
                    current_value_jpy=meta["current_value_jpy"],
                    current_weight=meta["current_weight"],
                    target_value_jpy=meta["target_value_jpy"],
                    target_weight=meta["target_weight"],
                    delta_jpy=meta["delta_jpy"],
                    side=side,
                    trade_amount_jpy=meta["trade_amount_jpy"],
                    brokerage_fee_jpy=b.brokerage_fee_jpy,
                    fx_fee_jpy=b.fx_fee_jpy,
                    total_fee_jpy=b.total_fee_jpy,
                    tax_available=True,
                    tax_unavailable_reason=None,
                    allocated_cost_basis_jpy=meta["allocated_cost_basis_jpy"],
                    gross_realized_gain_jpy=b.gross_realized_gain_jpy,
                    taxable_gain_jpy=b.taxable_gain_jpy,
                    tax_jpy=b.tax_jpy,
                    total_cost_and_tax_jpy=b.total_cost_and_tax_jpy,
                    net_realized_pnl_jpy=b.net_realized_pnl_jpy,
                    net_cash_flow_jpy=b.net_cash_flow_jpy,
                )
            )
            continue

        # Either taxable sell missing cost basis OR NISA sell missing cost basis:
        # compute brokerage + FX fees accurately via trading_costs primitives.
        sched = (
            effective_profile.us_equity_fee
            if ac == AssetClass.US_EQUITY
            else effective_profile.jp_equity_fee
        )
        b_fee = calculate_brokerage_fee(
            meta["trade_amount_jpy"],
            sched,
            rounding=effective_profile.rounding,
        ).fee_jpy
        needs_fx = meta["uses_fx"] if meta["uses_fx"] is not None else (ac == AssetClass.US_EQUITY)
        f_fee = (
            calculate_fx_fee(
                meta["trade_amount_jpy"],
                effective_profile.fx_fee,
                fx_rate=effective_profile.usdjpy,
                rounding=effective_profile.rounding,
            ).fee_jpy
            if needs_fx
            else 0.0
        )
        leg_fee_d = Decimal(str(b_fee)) + Decimal(str(f_fee))
        total_brokerage += Decimal(str(b_fee))
        total_fx += Decimal(str(f_fee))
        has_missing_gain_on_sell = True

        if acct == AccountType.NISA:
            nisa_tax = calculate_capital_gains_tax(0.0, AccountType.NISA)
            legs.append(
                RebalanceLegPlan(
                    symbol=sym,
                    name=meta["name"],
                    asset_class=ac.value,
                    account_type=acct.value,
                    current_value_jpy=meta["current_value_jpy"],
                    current_weight=meta["current_weight"],
                    target_value_jpy=meta["target_value_jpy"],
                    target_weight=meta["target_weight"],
                    delta_jpy=meta["delta_jpy"],
                    side=side,
                    trade_amount_jpy=meta["trade_amount_jpy"],
                    brokerage_fee_jpy=b_fee,
                    fx_fee_jpy=f_fee,
                    total_fee_jpy=float(leg_fee_d),
                    tax_available=True,
                    tax_unavailable_reason=None,
                    allocated_cost_basis_jpy=None,
                    gross_realized_gain_jpy=None,
                    taxable_gain_jpy=0.0,
                    tax_jpy=nisa_tax.tax_jpy,
                    total_cost_and_tax_jpy=float(leg_fee_d),
                    net_realized_pnl_jpy=None,
                    net_cash_flow_jpy=float(trade_amt_d - leg_fee_d),
                )
            )
        else:
            # Taxable sell without cost basis: STOP tax calculation, NEVER zero-fill!
            legs.append(
                RebalanceLegPlan(
                    symbol=sym,
                    name=meta["name"],
                    asset_class=ac.value,
                    account_type=acct.value,
                    current_value_jpy=meta["current_value_jpy"],
                    current_weight=meta["current_weight"],
                    target_value_jpy=meta["target_value_jpy"],
                    target_weight=meta["target_weight"],
                    delta_jpy=meta["delta_jpy"],
                    side=side,
                    trade_amount_jpy=meta["trade_amount_jpy"],
                    brokerage_fee_jpy=b_fee,
                    fx_fee_jpy=f_fee,
                    total_fee_jpy=float(leg_fee_d),
                    tax_available=False,
                    tax_unavailable_reason=meta["tax_unavailable_reason"],
                    allocated_cost_basis_jpy=None,
                    gross_realized_gain_jpy=None,
                    taxable_gain_jpy=None,
                    tax_jpy=None,
                    total_cost_and_tax_jpy=None,
                    net_realized_pnl_jpy=None,
                    net_cash_flow_jpy=None,
                )
            )

    total_fee_d = total_brokerage + total_fx
    total_turnover_d = total_sell + total_buy
    net_trade_diff_d = total_buy - total_sell
    tax_complete = len(tax_unavailable_reasons) == 0

    if tax_complete:
        total_tax_out: Optional[float] = float(total_tax_acc)
        total_cost_tax_out: Optional[float] = float(total_fee_d + total_tax_acc)
        total_gain_out: Optional[float] = None if has_missing_gain_on_sell else float(total_gain_acc)
        net_pnl_out: Optional[float] = (
            None if has_missing_gain_on_sell else float(total_gain_acc - total_fee_d - total_tax_acc)
        )
        net_cf_out: Optional[float] = float(
            sum(Decimal(str(leg.net_cash_flow_jpy)) for leg in legs if leg.net_cash_flow_jpy is not None)
        )
        summary_text = (
            f"目標配分との差分試算では、売却合計 {round(float(total_sell)):,}円・"
            f"買付合計 {round(float(total_buy)):,}円となり、試算コスト・税額合計は "
            f"{round(total_cost_tax_out):,}円（手数料 {round(float(total_fee_d)):,}円・"
            f"税金 {round(total_tax_out):,}円）です。"
        )
    else:
        total_tax_out = None
        total_cost_tax_out = None
        total_gain_out = None
        net_pnl_out = None
        net_cf_out = None
        missing_list = "・".join(tax_unavailable_reasons.keys())
        summary_text = (
            f"目標配分との差分試算では、売却合計 {round(float(total_sell)):,}円・"
            f"買付合計 {round(float(total_buy)):,}円、試算手数料合計は {round(float(total_fee_d)):,}円です。"
            f"{missing_list} は取得原価が未指定のため税金計算を停止しています（0埋めなし）。"
        )

    assumptions = estimated.assumptions + (
        "本出力は指定された目標配分との差分および試算コストの提示であり、売買の指示や助言ではありません。",
        "売却に伴う取得原価は、指定された保有全体の取得原価を売却比率で按分して算出しています。",
    )

    return RebalancePlanResult(
        total_value_jpy=total_jpy,
        legs=tuple(legs),
        total_sell_amount_jpy=float(total_sell),
        total_buy_amount_jpy=float(total_buy),
        net_trade_difference_jpy=float(net_trade_diff_d),
        total_turnover_jpy=float(total_turnover_d),
        total_brokerage_fee_jpy=float(total_brokerage),
        total_fx_fee_jpy=float(total_fx),
        total_fee_jpy=float(total_fee_d),
        tax_calculation_complete=tax_complete,
        tax_unavailable_symbols=tuple(tax_unavailable_reasons.keys()),
        tax_unavailable_reasons=tax_unavailable_reasons,
        total_gross_realized_gain_jpy=total_gain_out,
        total_tax_jpy=total_tax_out,
        total_cost_and_tax_jpy=total_cost_tax_out,
        net_realized_pnl_jpy=net_pnl_out,
        net_cash_flow_jpy=net_cf_out,
        summary_text=summary_text,
        assumptions=assumptions,
    )


@dataclass(frozen=True)
class ConcentrationRebalancePackage:
    """Combined payload pairing concentration warnings with target-allocation diff and cost estimates."""

    concentration: ConcentrationWarningReport
    rebalance: RebalancePlanResult
    disclaimer: str = PAST_DATA_DISCLAIMER

    def to_dict(self) -> dict[str, Any]:
        return {
            "concentration": self.concentration.to_dict(),
            "rebalance": self.rebalance.to_dict(),
            "disclaimer": self.disclaimer,
        }


def analyze_concentration_and_rebalance(
    holdings: Sequence[HoldingInput],
    target_weights: Mapping[str, float],
    *,
    cost_profile: TradingCostProfile,
    usdjpy: Optional[float] = None,
    sector_map: Optional[Mapping[str, str]] = None,
    thresholds: ConcentrationThresholds = ConcentrationThresholds(),
    tax_infos: Optional[Mapping[str, HoldingTaxInfo]] = None,
    target_asset_classes: Optional[Mapping[str, AssetClass]] = None,
    target_names: Optional[Mapping[str, str]] = None,
    default_account_type: AccountType = AccountType.TOKUTEI_WITHHOLDING,
    min_trade_jpy: float = 1.0,
) -> ConcentrationRebalancePackage:
    """Evaluate concentration warnings and target-allocation rebalance diff/costs in one call."""
    effective_usdjpy = usdjpy if usdjpy is not None else cost_profile.usdjpy
    conc = evaluate_concentration_warnings(
        holdings,
        usdjpy=effective_usdjpy,
        sector_map=sector_map,
        thresholds=thresholds,
    )
    reb = build_rebalance_plan(
        holdings,
        target_weights,
        cost_profile=cost_profile,
        usdjpy=effective_usdjpy,
        tax_infos=tax_infos,
        target_asset_classes=target_asset_classes,
        target_names=target_names,
        default_account_type=default_account_type,
        min_trade_jpy=min_trade_jpy,
    )
    return ConcentrationRebalancePackage(concentration=conc, rebalance=reb)
