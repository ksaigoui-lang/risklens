"""Compound multi-factor stress testing engine with per-holding factor & contribution breakdown.

Extends Stage 1 shock analysis to simultaneous multi-factor stress scenarios combining:
- US equity market shock (`us_equity_shock`, decimal)
- JP equity market shock (`jp_equity_shock`, decimal)
- USD/JPY exchange rate shock (`fx_shock`, decimal, negative = JPY appreciation / 円高)
- Parallel interest-rate shift (`interest_rate_shock`, decimal, e.g. `+0.01` = 金利+1% / +100 bps)

Each holding i is evaluated with explicit sensitivity parameters (`equity_beta`, `rate_sensitivity`)
using exact `Decimal` arithmetic so that:
1. Per-holding local return:
       r_{local,i} = beta_i * r_{eq,market(i)} + s_{rate,i} * delta_y
2. Exact 4-way additive JPY PnL decomposition:
   - Equity market factor:   V_{i,JPY} * (beta_i * r_{eq,market(i)})
   - Interest-rate factor:   V_{i,JPY} * (s_{rate,i} * delta_y)
   - FX translation factor:  V_{i,JPY} * r_{FX}               (USD assets only; 0 for JPY assets)
   - Compound cross-term:    V_{i,JPY} * r_{local,i} * r_{FX} (USD assets only; 0 for JPY assets)
   Sum of the 4 factors equals `total_pnl_jpy` identically, and when `delta_y = 0` and `beta_i = 1`,
   the formula reduces identically to Stage 1 (`calculate_shock`).
3. Per-holding portfolio PnL contribution share (`pnl_contribution_share = pnl_i / total_pnl_jpy`),
   summing to 1.0 (100%) whenever `total_pnl_jpy != 0`, and `None` (undefined) when `total_pnl_jpy == 0`.

Design rules:
- Pure Python standard library only (zero `gs_quant` imports, zero network calls).
- Missing shock rates, sensitivities, or required FX rates raise explicit `ShockCalculationError`
  subclasses and are NEVER silently filled with zero.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal
from typing import Any, Mapping, Optional, Sequence

from risklens.shock import (
    JST,
    AssetClass,
    DataMode,
    HoldingInput,
    InvalidHoldingError,
    InvalidShockInputError,
    ShockCalculationError,
    _to_decimal,
    _validate_shock_rate,
    _validate_usdjpy,
)


@dataclass(frozen=True)
class CompoundStressScenario:
    """Simultaneous multi-factor stress scenario (all rates stored strictly as decimals)."""

    us_equity_shock: Optional[float] = 0.0
    jp_equity_shock: Optional[float] = 0.0
    fx_shock: Optional[float] = 0.0
    interest_rate_shock: Optional[float] = 0.0  # e.g. +0.01 for +1% (+100 bps) yield shift
    label: str = "カスタム複合シナリオ"


@dataclass(frozen=True)
class HoldingSensitivityProfile:
    """Per-holding factor sensitivities for compound stress testing.

    Attributes:
        symbol: Matches `HoldingInput.symbol`.
        equity_beta: Sensitivity to home equity market shock (1.0 = market average; 0.0 for cash).
        rate_sensitivity: Local price return per +1.00 (+100%pt) interest-rate change.
            For example, `-5.0` means a `+1%` (`+0.01`) rate rise causes `-5.0%` (`-0.05`) local
            price change (analogous to modified duration of 5 years), whereas `+2.0` means a
            rate-beneficiary stock (e.g. bank/financial) gains `+2.0%` on a `+1%` rate hike.
    """

    symbol: str
    equity_beta: float = 1.0
    rate_sensitivity: float = 0.0


@dataclass(frozen=True)
class CompoundHoldingBreakdown:
    """Per-holding JPY valuation, 4-factor PnL breakdown, and portfolio contribution share."""

    symbol: str
    name: str
    asset_class: AssetClass
    native_currency: str
    market_value_native: float
    base_value_jpy: float
    portfolio_weight: float
    equity_beta: float
    rate_sensitivity: float
    local_equity_return: float
    local_rate_return: float
    local_total_return: float
    equity_pnl_jpy: float
    rate_pnl_jpy: float
    fx_pnl_jpy: float
    cross_term_pnl_jpy: float
    total_pnl_jpy: float
    total_return_jpy: float
    post_shock_value_jpy: float
    pnl_contribution_share: Optional[float]  # pnl_i / portfolio_total_pnl when total_pnl != 0
    loss_rank: int                           # 1 = largest JPY loss (most negative total_pnl_jpy)


@dataclass(frozen=True)
class CompoundStressResult:
    """Portfolio-wide and per-holding compound stress valuation result (JPY & decimals)."""

    data_mode: DataMode
    is_demo: bool
    valuation_as_of: str
    usdjpy: Optional[float]
    scenario: CompoundStressScenario
    total_base_value_jpy: float
    total_post_shock_value_jpy: float
    total_equity_pnl_jpy: float
    total_rate_pnl_jpy: float
    total_fx_pnl_jpy: float
    total_cross_term_pnl_jpy: float
    total_pnl_jpy: float
    total_return_jpy: float
    total_contribution_share: Optional[float]
    equity_factor_share: Optional[float]
    rate_factor_share: Optional[float]
    fx_factor_share: Optional[float]
    cross_factor_share: Optional[float]
    holdings: tuple[CompoundHoldingBreakdown, ...]
    assumptions: tuple[str, ...]
    limitations: tuple[str, ...]


@dataclass(frozen=True)
class CompoundStressPreset:
    """Named multi-factor stress scenario preset (all rates stored strictly as decimals)."""

    preset_id: str
    label: str
    description: str
    us_equity_shock: float
    jp_equity_shock: float
    fx_shock: float
    interest_rate_shock: float


COMPOUND_STRESS_PRESETS: tuple[CompoundStressPreset, ...] = (
    CompoundStressPreset(
        preset_id="rate_up1_jpy_up10",
        label="金利+1%＋円高10%（金利上昇・円高複合）",
        description="市場金利が +1%（+100bps）上昇し、同時に USD/JPY が 10% 円高（-10%）へ振れる複合逆風シナリオ（株価指数自体は横ばい）",
        us_equity_shock=0.0,
        jp_equity_shock=0.0,
        fx_shock=-0.10,
        interest_rate_shock=0.01,
    ),
    CompoundStressPreset(
        preset_id="rate_up1_jpy_up10_eq_down",
        label="金利+1%＋円高10%＋日米株安（米-10%・日-5%）",
        description="金利+1%上昇・10%円高に加え、米国株-10%・国内株-5%が同時発生する複合引き締めストレス",
        us_equity_shock=-0.10,
        jp_equity_shock=-0.05,
        fx_shock=-0.10,
        interest_rate_shock=0.01,
    ),
    CompoundStressPreset(
        preset_id="global_risk_off_recession",
        label="世界景気後退（米株-15%・日株-10%・円高10%・金利-0.5%）",
        description="世界同時株安とリスク回避の円高（-10%）が進行する一方、安全資産選好・利下げ観測で金利が -0.5% 低下する想定",
        us_equity_shock=-0.15,
        jp_equity_shock=-0.10,
        fx_shock=-0.10,
        interest_rate_shock=-0.005,
    ),
    CompoundStressPreset(
        preset_id="stagflation_usd_up",
        label="スタグフレーション（金利+1.5%・米株-12%・日株-6%・円安5%）",
        description="インフレ高止まりで金利+1.5%急騰と日米株安が進み、日米金利差拡大で5%円安となる想定",
        us_equity_shock=-0.12,
        jp_equity_shock=-0.06,
        fx_shock=0.05,
        interest_rate_shock=0.015,
    ),
    CompoundStressPreset(
        preset_id="compound_zero",
        label="複合ショックなし（全0%）",
        description="株・為替・金利すべてのショックを 0% に戻す基準状態",
        us_equity_shock=0.0,
        jp_equity_shock=0.0,
        fx_shock=0.0,
        interest_rate_shock=0.0,
    ),
)

# Synthetic demo sensitivity profiles (strictly fictional assumptions for DEMO-* holdings)
DEMO_COMPOUND_SENSITIVITIES: dict[str, HoldingSensitivityProfile] = {
    "DEMO-US-A": HoldingSensitivityProfile(
        symbol="DEMO-US-A",
        equity_beta=1.20,
        rate_sensitivity=-6.0,  # グロース株想定: 金利+1%で現地価格 -6.0%
    ),
    "DEMO-US-B": HoldingSensitivityProfile(
        symbol="DEMO-US-B",
        equity_beta=0.80,
        rate_sensitivity=-2.0,  # ディフェンシブ株想定: 金利+1%で現地価格 -2.0%
    ),
    "DEMO-JP-A": HoldingSensitivityProfile(
        symbol="DEMO-JP-A",
        equity_beta=1.10,
        rate_sensitivity=-3.0,  # 国内一般・グロース株想定: 金利+1%で -3.0%
    ),
    "DEMO-JP-B": HoldingSensitivityProfile(
        symbol="DEMO-JP-B",
        equity_beta=0.90,
        rate_sensitivity=2.0,   # 国内金融・バリュー株想定: 金利+1%で +2.0%
    ),
    "DEMO-CASH": HoldingSensitivityProfile(
        symbol="DEMO-CASH",
        equity_beta=0.0,
        rate_sensitivity=0.0,
    ),
}

COMPOUND_ASSUMPTIONS: tuple[str, ...] = (
    "各銘柄 i の現地通貨建て変化率を r_{local,i} = β_i × 市場株ショック + 金利感応度_i × 金利変動幅（Δy）と線形合成する。",
    "米国株（USD建て）の円建て変化率は (1 + r_{local,i}) × (1 + r_{FX}) - 1 とし、①株式市場要因・②金利要因・③為替要因・④複合交差項（r_{local,i} × r_{FX}）の4要素に誤差なく加法分解する。",
    "国内株（JPY建て）は①株式市場要因と②金利要因の和とし、③為替要因・④複合交差項は 0 円とする。円現金は瞬時元本変動 0 円とする。",
    "銘柄別寄与率は「各銘柄の円損益 ÷ ポートフォリオ全体円損益」で定義し、全体損失を緩和（逆行高）した銘柄はマイナス寄与（ヘッジ寄与）として表示する。",
)

COMPOUND_LIMITATIONS: tuple[str, ...] = (
    "金利感応度（デュレーション相当）および対市場ベータ（β）はユーザーまたはデモが置いた線形近似パラメータであり、大幅な金利急変時のコンベクシティ（非線形性）やレジーム変化によるベータ急変は含めない。",
    "日米の金利変動を同一の平行シフト幅（Δy）として扱う簡略モデルであり、イールドカーブのツイスト（長短金利差変化）や日米金利差変化から為替への内生的な波及は自動連動させず独立入力としている。",
    "金利上昇に伴う預金・MMF等の将来受取利息増加（インカム効果）や、配当・税金・売買コストは瞬時評価損益に含めない。",
)


def default_sensitivity_for_holding(
    holding: HoldingInput,
    *,
    data_mode: DataMode = DataMode.LOCAL,
) -> HoldingSensitivityProfile:
    """Return default sensitivity profile for a holding (strictly isolating DEMO presets)."""
    if holding.asset_class == AssetClass.JPY_CASH:
        return HoldingSensitivityProfile(
            symbol=holding.symbol,
            equity_beta=0.0,
            rate_sensitivity=0.0,
        )
    if data_mode == DataMode.DEMO and holding.symbol in DEMO_COMPOUND_SENSITIVITIES:
        return DEMO_COMPOUND_SENSITIVITIES[holding.symbol]
    # Neutral default for arbitrary local equity holdings when not overridden: beta=1.0, rate_sens=0.0
    return HoldingSensitivityProfile(
        symbol=holding.symbol,
        equity_beta=1.0,
        rate_sensitivity=0.0,
    )


def _validate_rate_shift(value: Any, field_label: str) -> Decimal:
    dec = _to_decimal(value, field_label, error_cls=InvalidShockInputError)
    if dec < Decimal("-0.20") or dec > Decimal("0.50"):
        raise InvalidShockInputError(
            f"{field_label}は -20%pt（小数 -0.20）〜 +50%pt（小数 0.50）の範囲で指定してください。"
        )
    return dec


def _validate_sensitivity_number(value: Any, field_label: str, *, max_abs: Decimal) -> Decimal:
    dec = _to_decimal(value, field_label, error_cls=InvalidHoldingError)
    if abs(dec) > max_abs:
        raise InvalidHoldingError(
            f"{field_label}の絶対値が大きすぎます（上限 ±{max_abs}）: {value!r}"
        )
    return dec


def calculate_compound_stress(
    holdings: Sequence[HoldingInput],
    scenario: CompoundStressScenario,
    *,
    usdjpy: Optional[float],
    sensitivities: Optional[Mapping[str, HoldingSensitivityProfile]] = None,
    data_mode: DataMode = DataMode.LOCAL,
    valuation_as_of: Optional[str] = None,
) -> CompoundStressResult:
    """Evaluate a multi-factor compound stress scenario with exact per-holding attribution."""
    if not holdings:
        raise InvalidHoldingError("保有銘柄が1件も入力されていません。1件以上入力してください。")

    r_us = _validate_shock_rate(scenario.us_equity_shock, "米国株ショック")
    r_jp = _validate_shock_rate(scenario.jp_equity_shock, "国内株ショック")
    r_fx = _validate_shock_rate(scenario.fx_shock, "USD/JPY 為替ショック")
    delta_y = _validate_rate_shift(scenario.interest_rate_shock, "金利変動幅")

    has_us_equity = any(h.asset_class == AssetClass.US_EQUITY for h in holdings)
    fx_rate_dec = _validate_usdjpy(usdjpy, has_us_equity=has_us_equity)

    raw_rows: list[dict[str, Any]] = []
    sum_base = Decimal("0")
    sum_post = Decimal("0")
    sum_eq_pnl = Decimal("0")
    sum_rate_pnl = Decimal("0")
    sum_fx_pnl = Decimal("0")
    sum_cross_pnl = Decimal("0")
    sum_total_pnl = Decimal("0")

    for idx, holding in enumerate(holdings, start=1):
        if not isinstance(holding.asset_class, AssetClass):
            raise InvalidHoldingError(f"{idx}行目の資産区分が不正です: {holding.asset_class!r}")
        name = holding.name.strip() if isinstance(holding.name, str) else ""
        symbol = holding.symbol.strip() if isinstance(holding.symbol, str) else ""
        if not name and not symbol:
            raise InvalidHoldingError(f"{idx}行目の銘柄名が未入力です。")
        display_name = name or symbol
        display_symbol = symbol or f"ITEM-{idx}"

        native_dec = _to_decimal(
            holding.market_value_native,
            f"{display_name} の評価額",
            error_cls=InvalidHoldingError,
        )
        if native_dec < Decimal("0"):
            raise InvalidHoldingError(
                f"{display_name} の評価額は 0 以上で入力してください（負の値は不可）。"
            )

        prof = (
            sensitivities.get(display_symbol)
            if sensitivities is not None and display_symbol in sensitivities
            else (
                sensitivities.get(holding.symbol)
                if sensitivities is not None and holding.symbol in sensitivities
                else default_sensitivity_for_holding(holding, data_mode=data_mode)
            )
        )

        if holding.asset_class == AssetClass.JPY_CASH:
            beta_dec = Decimal("0")
            rate_sens_dec = Decimal("0")
        else:
            beta_dec = _validate_sensitivity_number(
                prof.equity_beta,
                f"{display_name} の対市場ベータ",
                max_abs=Decimal("10"),
            )
            rate_sens_dec = _validate_sensitivity_number(
                prof.rate_sensitivity,
                f"{display_name} の金利感応度",
                max_abs=Decimal("100"),
            )

        if holding.asset_class == AssetClass.US_EQUITY:
            assert fx_rate_dec is not None
            base_jpy = native_dec * fx_rate_dec
            local_eq_ret = beta_dec * r_us
            local_rate_ret = rate_sens_dec * delta_y
            local_total_ret = local_eq_ret + local_rate_ret
            if local_total_ret < Decimal("-1"):
                raise InvalidShockInputError(
                    f"{display_name} の現地通貨建て複合下落率（{float(local_total_ret) * 100:.2f}%）が "
                    "-100% を下回っています（有限責任資産の下限超過）。ショック幅または感応度を見直してください。"
                )
            eq_pnl = base_jpy * local_eq_ret
            rate_pnl = base_jpy * local_rate_ret
            fx_pnl = base_jpy * r_fx
            cross_pnl = base_jpy * local_total_ret * r_fx
            total_pnl = eq_pnl + rate_pnl + fx_pnl + cross_pnl
            jpy_ret = (Decimal("1") + local_total_ret) * (Decimal("1") + r_fx) - Decimal("1")
        elif holding.asset_class == AssetClass.JP_EQUITY:
            base_jpy = native_dec
            local_eq_ret = beta_dec * r_jp
            local_rate_ret = rate_sens_dec * delta_y
            local_total_ret = local_eq_ret + local_rate_ret
            if local_total_ret < Decimal("-1"):
                raise InvalidShockInputError(
                    f"{display_name} の複合下落率（{float(local_total_ret) * 100:.2f}%）が "
                    "-100% を下回っています（有限責任資産の下限超過）。ショック幅または感応度を見直してください。"
                )
            eq_pnl = base_jpy * local_eq_ret
            rate_pnl = base_jpy * local_rate_ret
            fx_pnl = Decimal("0")
            cross_pnl = Decimal("0")
            total_pnl = eq_pnl + rate_pnl
            jpy_ret = local_total_ret
        elif holding.asset_class == AssetClass.JPY_CASH:
            base_jpy = native_dec
            local_eq_ret = Decimal("0")
            local_rate_ret = Decimal("0")
            local_total_ret = Decimal("0")
            eq_pnl = Decimal("0")
            rate_pnl = Decimal("0")
            fx_pnl = Decimal("0")
            cross_pnl = Decimal("0")
            total_pnl = Decimal("0")
            jpy_ret = Decimal("0")
        else:
            raise InvalidHoldingError(f"未対応の資産区分です: {holding.asset_class!r}")

        post_jpy = base_jpy + total_pnl

        sum_base += base_jpy
        sum_post += post_jpy
        sum_eq_pnl += eq_pnl
        sum_rate_pnl += rate_pnl
        sum_fx_pnl += fx_pnl
        sum_cross_pnl += cross_pnl
        sum_total_pnl += total_pnl

        raw_rows.append(
            {
                "idx": idx,
                "symbol": display_symbol,
                "name": display_name,
                "asset_class": holding.asset_class,
                "native_currency": holding.native_currency,
                "market_value_native": native_dec,
                "base_jpy": base_jpy,
                "post_jpy": post_jpy,
                "beta": beta_dec,
                "rate_sens": rate_sens_dec,
                "local_eq_ret": local_eq_ret,
                "local_rate_ret": local_rate_ret,
                "local_total_ret": local_total_ret,
                "eq_pnl": eq_pnl,
                "rate_pnl": rate_pnl,
                "fx_pnl": fx_pnl,
                "cross_pnl": cross_pnl,
                "total_pnl": total_pnl,
                "jpy_ret": jpy_ret if base_jpy > Decimal("0") else Decimal("0"),
            }
        )

    # Rank holdings from worst JPY loss (most negative total_pnl) to best (1..N)
    ranked_order = sorted(raw_rows, key=lambda r: (r["total_pnl"], r["idx"]))
    rank_by_idx = {r["idx"]: rank for rank, r in enumerate(ranked_order, start=1)}

    has_nonzero_total_pnl = abs(sum_total_pnl) > Decimal("1e-9")

    breakdowns: list[CompoundHoldingBreakdown] = []
    for r in raw_rows:
        weight_dec = r["base_jpy"] / sum_base if sum_base > Decimal("0") else Decimal("0")
        contrib_share = (
            float(r["total_pnl"] / sum_total_pnl) if has_nonzero_total_pnl else None
        )
        breakdowns.append(
            CompoundHoldingBreakdown(
                symbol=r["symbol"],
                name=r["name"],
                asset_class=r["asset_class"],
                native_currency=r["native_currency"],
                market_value_native=float(r["market_value_native"]),
                base_value_jpy=float(r["base_jpy"]),
                portfolio_weight=float(weight_dec),
                equity_beta=float(r["beta"]),
                rate_sensitivity=float(r["rate_sens"]),
                local_equity_return=float(r["local_eq_ret"]),
                local_rate_return=float(r["local_rate_ret"]),
                local_total_return=float(r["local_total_ret"]),
                equity_pnl_jpy=float(r["eq_pnl"]),
                rate_pnl_jpy=float(r["rate_pnl"]),
                fx_pnl_jpy=float(r["fx_pnl"]),
                cross_term_pnl_jpy=float(r["cross_pnl"]),
                total_pnl_jpy=float(r["total_pnl"]),
                total_return_jpy=float(r["jpy_ret"]),
                post_shock_value_jpy=float(r["post_jpy"]),
                pnl_contribution_share=contrib_share,
                loss_rank=rank_by_idx[r["idx"]],
            )
        )

    total_ret_dec = sum_total_pnl / sum_base if sum_base > Decimal("0") else Decimal("0")
    as_of_str = (
        valuation_as_of.strip()
        if isinstance(valuation_as_of, str) and valuation_as_of.strip()
        else datetime.now(JST).strftime("%Y-%m-%d %H:%M JST")
    )

    validated_scenario = CompoundStressScenario(
        us_equity_shock=float(r_us),
        jp_equity_shock=float(r_jp),
        fx_shock=float(r_fx),
        interest_rate_shock=float(delta_y),
        label=scenario.label,
    )

    return CompoundStressResult(
        data_mode=data_mode,
        is_demo=(data_mode == DataMode.DEMO),
        valuation_as_of=as_of_str,
        usdjpy=float(fx_rate_dec) if fx_rate_dec is not None else None,
        scenario=validated_scenario,
        total_base_value_jpy=float(sum_base),
        total_post_shock_value_jpy=float(sum_post),
        total_equity_pnl_jpy=float(sum_eq_pnl),
        total_rate_pnl_jpy=float(sum_rate_pnl),
        total_fx_pnl_jpy=float(sum_fx_pnl),
        total_cross_term_pnl_jpy=float(sum_cross_pnl),
        total_pnl_jpy=float(sum_total_pnl),
        total_return_jpy=float(total_ret_dec),
        total_contribution_share=1.0 if has_nonzero_total_pnl else None,
        equity_factor_share=(
            float(sum_eq_pnl / sum_total_pnl) if has_nonzero_total_pnl else None
        ),
        rate_factor_share=(
            float(sum_rate_pnl / sum_total_pnl) if has_nonzero_total_pnl else None
        ),
        fx_factor_share=(
            float(sum_fx_pnl / sum_total_pnl) if has_nonzero_total_pnl else None
        ),
        cross_factor_share=(
            float(sum_cross_pnl / sum_total_pnl) if has_nonzero_total_pnl else None
        ),
        holdings=tuple(breakdowns),
        assumptions=COMPOUND_ASSUMPTIONS,
        limitations=COMPOUND_LIMITATIONS,
    )


def parse_compound_stress_subrequest(
    raw_compound: Any,
    holdings: Sequence[HoldingInput],
    *,
    data_mode: DataMode,
) -> tuple[CompoundStressScenario, dict[str, HoldingSensitivityProfile]]:
    """Parse optional `compound_stress` request block from `/api/calculate` JSON payload."""
    if raw_compound is None:
        default_preset = COMPOUND_STRESS_PRESETS[0]  # 金利+1%＋円高10%
        scenario = CompoundStressScenario(
            us_equity_shock=default_preset.us_equity_shock,
            jp_equity_shock=default_preset.jp_equity_shock,
            fx_shock=default_preset.fx_shock,
            interest_rate_shock=default_preset.interest_rate_shock,
            label=default_preset.label,
        )
        sens_map = {
            h.symbol: default_sensitivity_for_holding(h, data_mode=data_mode)
            for h in holdings
        }
        return scenario, sens_map

    if not isinstance(raw_compound, Mapping):
        raise ShockCalculationError("compound_stress はオブジェクト形式で指定してください。")

    raw_shocks = raw_compound.get("shocks")
    if not isinstance(raw_shocks, Mapping):
        raise InvalidShockInputError("compound_stress.shocks オブジェクトが未指定です。")

    def _req_float(raw: Any, label: str, err_cls: type[ShockCalculationError]) -> float:
        return float(_to_decimal(raw, label, error_cls=err_cls))

    scenario = CompoundStressScenario(
        us_equity_shock=_req_float(
            raw_shocks.get("us_equity_shock"), "複合ストレス・米国株ショック", InvalidShockInputError
        ),
        jp_equity_shock=_req_float(
            raw_shocks.get("jp_equity_shock"), "複合ストレス・国内株ショック", InvalidShockInputError
        ),
        fx_shock=_req_float(
            raw_shocks.get("fx_shock"), "複合ストレス・USD/JPYショック", InvalidShockInputError
        ),
        interest_rate_shock=_req_float(
            raw_shocks.get("interest_rate_shock"), "複合ストレス・金利変動幅", InvalidShockInputError
        ),
        label=str(raw_shocks.get("label", "カスタム複合シナリオ")),
    )

    sens_map: dict[str, HoldingSensitivityProfile] = {
        h.symbol: default_sensitivity_for_holding(h, data_mode=data_mode)
        for h in holdings
    }
    raw_sens = raw_compound.get("sensitivities")
    if raw_sens is not None:
        if not isinstance(raw_sens, list):
            raise InvalidHoldingError("compound_stress.sensitivities は配列で指定してください。")
        for idx, item in enumerate(raw_sens, start=1):
            if not isinstance(item, Mapping):
                raise InvalidHoldingError(f"複合感応度 {idx}行目の形式が不正です。")
            sym = str(item.get("symbol", "")).strip()
            if not sym:
                raise InvalidHoldingError(f"複合感応度 {idx}行目の symbol が未指定です。")
            beta_val = _req_float(
                item.get("equity_beta"),
                f"{sym} の対市場ベータ",
                InvalidHoldingError,
            )
            rate_val = _req_float(
                item.get("rate_sensitivity"),
                f"{sym} の金利感応度",
                InvalidHoldingError,
            )
            sens_map[sym] = HoldingSensitivityProfile(
                symbol=sym,
                equity_beta=beta_val,
                rate_sensitivity=rate_val,
            )

    return scenario, sens_map


def compound_presets_to_list() -> list[dict[str, Any]]:
    """Serialize built-in compound stress presets (all rates strictly as decimals)."""
    return [
        {
            "preset_id": p.preset_id,
            "label": p.label,
            "description": p.description,
            "us_equity_shock": p.us_equity_shock,
            "jp_equity_shock": p.jp_equity_shock,
            "fx_shock": p.fx_shock,
            "interest_rate_shock": p.interest_rate_shock,
        }
        for p in COMPOUND_STRESS_PRESETS
    ]


def compound_result_to_dict(result: CompoundStressResult) -> dict[str, Any]:
    """Serialize `CompoundStressResult` into a JSON-ready dict (decimals + JPY)."""
    return {
        "data_mode": result.data_mode.value,
        "is_demo": result.is_demo,
        "valuation_as_of": result.valuation_as_of,
        "usdjpy": result.usdjpy,
        "scenario": {
            "us_equity_shock": result.scenario.us_equity_shock,
            "jp_equity_shock": result.scenario.jp_equity_shock,
            "fx_shock": result.scenario.fx_shock,
            "interest_rate_shock": result.scenario.interest_rate_shock,
            "label": result.scenario.label,
        },
        "summary": {
            "total_base_value_jpy": result.total_base_value_jpy,
            "total_post_shock_value_jpy": result.total_post_shock_value_jpy,
            "total_equity_pnl_jpy": result.total_equity_pnl_jpy,
            "total_rate_pnl_jpy": result.total_rate_pnl_jpy,
            "total_fx_pnl_jpy": result.total_fx_pnl_jpy,
            "total_cross_term_pnl_jpy": result.total_cross_term_pnl_jpy,
            "total_pnl_jpy": result.total_pnl_jpy,
            "total_return_jpy": result.total_return_jpy,
            "total_contribution_share": result.total_contribution_share,
            "equity_factor_share": result.equity_factor_share,
            "rate_factor_share": result.rate_factor_share,
            "fx_factor_share": result.fx_factor_share,
            "cross_factor_share": result.cross_factor_share,
        },
        "holdings": [
            {
                "symbol": h.symbol,
                "name": h.name,
                "asset_class": h.asset_class.value,
                "native_currency": h.native_currency,
                "market_value_native": h.market_value_native,
                "base_value_jpy": h.base_value_jpy,
                "portfolio_weight": h.portfolio_weight,
                "equity_beta": h.equity_beta,
                "rate_sensitivity": h.rate_sensitivity,
                "local_equity_return": h.local_equity_return,
                "local_rate_return": h.local_rate_return,
                "local_total_return": h.local_total_return,
                "equity_pnl_jpy": h.equity_pnl_jpy,
                "rate_pnl_jpy": h.rate_pnl_jpy,
                "fx_pnl_jpy": h.fx_pnl_jpy,
                "cross_term_pnl_jpy": h.cross_term_pnl_jpy,
                "total_pnl_jpy": h.total_pnl_jpy,
                "total_return_jpy": h.total_return_jpy,
                "post_shock_value_jpy": h.post_shock_value_jpy,
                "pnl_contribution_share": h.pnl_contribution_share,
                "loss_rank": h.loss_rank,
            }
            for h in result.holdings
        ],
        "assumptions": list(result.assumptions),
        "limitations": list(result.limitations),
        "meaning": (
            "金利変動（例: +1%）・為替変動（例: 円高10%）・日米株価ショックが同時に発生した場合の"
            "ポートフォリオ円建て損益を、4要因（株・金利・為替・交差項）および保有銘柄別の寄与率へ厳密分解した試算。"
        ),
        "conditions": (
            f"シナリオ「{result.scenario.label}」（米株 {result.scenario.us_equity_shock * 100:+.2f}% / "
            f"国内株 {result.scenario.jp_equity_shock * 100:+.2f}% / "
            f"USD/JPY {result.scenario.fx_shock * 100:+.2f}% / "
            f"金利 {result.scenario.interest_rate_shock * 100:+.2f}%pt）。"
            "各銘柄の対市場ベータ（β）と金利感応度に基づく線形瞬時試算。"
        ),
        "cannot_claim": (
            "過去の実現損失ではなく、仮定した感応度パラメータ下の仮想シナリオ試算である。"
            "非線形なコンベクシティ、イールドカーブの形状変化、為替と株価・金利の内生的な相関波及、受取利息の増加は含まれない。"
        ),
    }
