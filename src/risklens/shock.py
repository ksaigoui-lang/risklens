"""Stage 1 shock scenario calculation engine for JP/US equity portfolios (JPY-based).

Design constraints:
- Pure Python standard library only (zero `gs_quant` dependency, zero network calls).
- Internal units are strictly decimals for rates (e.g., -0.10 for -10%) and JPY for money.
- Missing FX rate (USD/JPY) or missing shock inputs MUST raise an explicit error and
  NEVER be silently filled with zero.
- Demo portfolio data is strictly synthetic and explicitly tagged as `DataMode.DEMO`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from decimal import Decimal, InvalidOperation
from enum import Enum
from typing import Any, Mapping, Optional, Sequence

JST = timezone(timedelta(hours=9))


class AssetClass(str, Enum):
    """Supported asset classifications for Stage 1 shock analysis."""

    JP_EQUITY = "jp_equity"  # 国内株（円）
    US_EQUITY = "us_equity"  # 米国株（ドル）
    JPY_CASH = "jpy_cash"    # 円現金


class DataMode(str, Enum):
    """Distinguishes synthetic demo data from user-entered local holdings."""

    DEMO = "demo"
    LOCAL = "local"


class ShockCalculationError(ValueError):
    """Base error for shock calculation input validation failures."""

    error_code: str = "shock_calculation_error"

    def __init__(self, message: str, *, error_code: Optional[str] = None) -> None:
        super().__init__(message)
        if error_code is not None:
            self.error_code = error_code


class MissingFxRateError(ShockCalculationError):
    """Raised when USD/JPY FX rate is missing or invalid while required (never filled with 0)."""

    error_code: str = "missing_fx_rate"


class InvalidShockInputError(ShockCalculationError):
    """Raised when a shock rate is missing, non-finite, or below -1.0 (-100%)."""

    error_code: str = "invalid_shock_input"


class InvalidHoldingError(ShockCalculationError):
    """Raised when holdings list or any holding field is missing or invalid."""

    error_code: str = "invalid_holding"


@dataclass(frozen=True)
class HoldingInput:
    """Single portfolio holding entered in its native currency."""

    symbol: str
    name: str
    asset_class: AssetClass
    market_value_native: float

    @property
    def native_currency(self) -> str:
        return "USD" if self.asset_class == AssetClass.US_EQUITY else "JPY"


@dataclass(frozen=True)
class ShockScenario:
    """Independent shock rates stored strictly as decimals (e.g., -0.10 = -10%)."""

    us_equity_shock: Optional[float] = 0.0
    jp_equity_shock: Optional[float] = 0.0
    fx_shock: Optional[float] = 0.0
    label: str = "カスタム"


@dataclass(frozen=True)
class HoldingShockBreakdown:
    """Per-holding JPY valuation and additive PnL decomposition."""

    symbol: str
    name: str
    asset_class: AssetClass
    native_currency: str
    market_value_native: float
    base_value_jpy: float
    post_shock_value_jpy: float
    local_equity_pnl_jpy: float
    fx_pnl_jpy: float
    cross_term_pnl_jpy: float
    total_pnl_jpy: float
    total_return_jpy: float  # decimal (e.g., -0.145 for -14.5%)


@dataclass(frozen=True)
class ShockValuationResult:
    """Complete portfolio shock valuation result (all money in JPY, all rates in decimals)."""

    data_mode: DataMode
    is_demo: bool
    valuation_as_of: str
    data_source_label: str
    usdjpy: Optional[float]
    scenario: ShockScenario
    total_base_value_jpy: float
    total_post_shock_value_jpy: float
    total_local_equity_pnl_jpy: float
    total_fx_pnl_jpy: float
    total_cross_term_pnl_jpy: float
    total_pnl_jpy: float
    total_return_jpy: float  # decimal
    holdings: tuple[HoldingShockBreakdown, ...]
    assumptions: tuple[str, ...]
    excluded_factors: tuple[str, ...]


DEFAULT_ASSUMPTIONS: tuple[str, ...] = (
    "米国株の円建て変化率は (1 + 現地株変化率) × (1 + USD/JPY変化率) - 1 とし、現地株要因・為替要因・交差項（現地×為替）の3項目に厳密分解する。",
    "国内株は国内株変化率のみを適用し、為替要因・交差項は 0 円とする。",
    "円現金は株価・為替ショックの影響を受けず、損益 0 円（変化率 0%）とする。",
    "指定した各ショックは基準評価額に対して同時に一括適用される瞬時ストレス試算であり、過去の実現実績ではない。",
    "内部計算の単位はすべて小数（変化率）および円（金額）で統一し、画面表示時のみ % 表記へ変換する。",
)

DEFAULT_EXCLUDED_FACTORS: tuple[str, ...] = (
    "為替変動が国内株企業の輸出入採算・業績を通じて国内株価へ与える間接的な為替影響は含めない。",
    "銘柄ごとの市場ベータ差、セクター差、決算・信用イベントなどの個別固有リスクは考慮せず、資産区分ごとに一律の変化率を適用する。",
    "配当・分配金、為替ヘッジ契約、売買手数料、スプレッド、譲渡益課税・外国税額控除は含めない。",
    "市場の急変に伴う流動性低下・スリッページや、時間差（東証と米国市場の取引時間帯差）による価格反映ラグは含めない。",
)


@dataclass(frozen=True)
class ShockPreset:
    """Named shock scenario preset (rates stored as decimals)."""

    preset_id: str
    label: str
    description: str
    us_equity_shock: float
    jp_equity_shock: float
    fx_shock: float


SHOCK_PRESETS: tuple[ShockPreset, ...] = (
    ShockPreset(
        preset_id="zero",
        label="ショックなし（全0%）",
        description="すべての変化率を 0% に戻す基準状態",
        us_equity_shock=0.0,
        jp_equity_shock=0.0,
        fx_shock=0.0,
    ),
    ShockPreset(
        preset_id="us_down10_fx_down5",
        label="米株-10%＋ドル円-5%",
        description="米国株が 10% 下落し、同時に USD/JPY が 5% 下落（円高）する想定（国内株横ばい）",
        us_equity_shock=-0.10,
        jp_equity_shock=0.0,
        fx_shock=-0.05,
    ),
)


def get_demo_portfolio() -> dict[str, Any]:
    """Return synthetic demo portfolio inputs (strictly fictional, never real holdings).

    Totals:
    - US equity: $2,500 + $1,500 = $4,000 (@ 150.0 JPY/USD => 600,000 JPY)
    - JP equity: 250,000 + 150,000 = 400,000 JPY
    - JPY cash:  200,000 JPY
    - Portfolio total: 1,200,000 JPY
    Under preset (US -10%, JP 0%, FX -5%), US equity PnL matches the exact verification
    check: local -60,000 JPY, FX -30,000 JPY, cross +3,000 JPY, total -87,000 JPY.
    """
    return {
        "data_mode": DataMode.DEMO,
        "valuation_as_of": "2026-12-26 15:30 JST（合成デモ）",
        "usdjpy": 150.0,
        "holdings": (
            HoldingInput(
                symbol="DEMO-US-A",
                name="デモ米国株A（架空）",
                asset_class=AssetClass.US_EQUITY,
                market_value_native=2500.0,
            ),
            HoldingInput(
                symbol="DEMO-US-B",
                name="デモ米国株B（架空）",
                asset_class=AssetClass.US_EQUITY,
                market_value_native=1500.0,
            ),
            HoldingInput(
                symbol="DEMO-JP-A",
                name="デモ国内株A（架空）",
                asset_class=AssetClass.JP_EQUITY,
                market_value_native=250000.0,
            ),
            HoldingInput(
                symbol="DEMO-JP-B",
                name="デモ国内株B（架空）",
                asset_class=AssetClass.JP_EQUITY,
                market_value_native=150000.0,
            ),
            HoldingInput(
                symbol="DEMO-CASH",
                name="デモ円現金（架空）",
                asset_class=AssetClass.JPY_CASH,
                market_value_native=200000.0,
            ),
        ),
    }


def _to_decimal(value: Any, field_label: str, *, error_cls: type[ShockCalculationError]) -> Decimal:
    if value is None or isinstance(value, bool):
        raise error_cls(f"{field_label}が未入力です。ゼロで自動補完しないため値を入力してください。")
    if isinstance(value, str):
        stripped = value.strip()
        if not stripped:
            raise error_cls(f"{field_label}が未入力です。ゼロで自動補完しないため値を入力してください。")
        raw = stripped
    elif isinstance(value, (int, float)):
        if not math.isfinite(float(value)):
            raise error_cls(f"{field_label}に無効な数値（NaN/無限大）が含まれています。")
        raw = str(value)
    elif isinstance(value, Decimal):
        if not value.is_finite():
            raise error_cls(f"{field_label}に無効な数値（NaN/無限大）が含まれています。")
        return value
    else:
        raise error_cls(f"{field_label}は数値で指定してください。")

    try:
        dec = Decimal(raw)
    except InvalidOperation as exc:
        raise error_cls(f"{field_label}を数値として解釈できません: {value!r}") from exc

    if not dec.is_finite():
        raise error_cls(f"{field_label}に無効な数値（NaN/無限大）が含まれています。")
    return dec


def _validate_shock_rate(value: Any, field_label: str) -> Decimal:
    dec = _to_decimal(value, field_label, error_cls=InvalidShockInputError)
    if dec < Decimal("-1"):
        raise InvalidShockInputError(
            f"{field_label}は -100%（小数 -1.0）以上で指定してください。"
        )
    return dec


def _validate_usdjpy(usdjpy: Any, *, has_us_equity: bool) -> Optional[Decimal]:
    if usdjpy is None or (isinstance(usdjpy, str) and not usdjpy.strip()):
        if has_us_equity:
            raise MissingFxRateError(
                "USD/JPY 為替レートが未入力のため、米国株の円評価額と為替損益を算出できません（0で補完しません）。"
            )
        return None

    dec = _to_decimal(usdjpy, "USD/JPY 為替レート", error_cls=MissingFxRateError)
    if dec <= Decimal("0"):
        raise MissingFxRateError(
            "USD/JPY 為替レートは 0 より大きい正の数値で指定してください（0以下では算出不可）。"
        )
    return dec


def calculate_shock(
    holdings: Sequence[HoldingInput],
    scenario: ShockScenario,
    *,
    usdjpy: Optional[float],
    data_mode: DataMode = DataMode.LOCAL,
    valuation_as_of: Optional[str] = None,
) -> ShockValuationResult:
    """Compute per-holding and portfolio JPY PnL decomposition under a shock scenario.

    All rates in `scenario` and in the returned `ShockValuationResult` are decimals.
    All monetary values in the returned result are in JPY (except `market_value_native`).
    """
    if not holdings:
        raise InvalidHoldingError("保有銘柄が1件も入力されていません。1件以上入力してください。")

    r_us = _validate_shock_rate(scenario.us_equity_shock, "米国株の変化率")
    r_jp = _validate_shock_rate(scenario.jp_equity_shock, "国内株の変化率")
    r_fx = _validate_shock_rate(scenario.fx_shock, "USD/JPYの変化率")

    has_us_equity = any(h.asset_class == AssetClass.US_EQUITY for h in holdings)
    fx_rate_dec = _validate_usdjpy(usdjpy, has_us_equity=has_us_equity)

    breakdowns: list[HoldingShockBreakdown] = []
    sum_base = Decimal("0")
    sum_post = Decimal("0")
    sum_local_eq = Decimal("0")
    sum_fx = Decimal("0")
    sum_cross = Decimal("0")
    sum_total = Decimal("0")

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

        if holding.asset_class == AssetClass.US_EQUITY:
            assert fx_rate_dec is not None  # guaranteed by _validate_usdjpy
            base_jpy = native_dec * fx_rate_dec
            local_pnl = base_jpy * r_us
            fx_pnl = base_jpy * r_fx
            cross_pnl = base_jpy * r_us * r_fx
            total_pnl = local_pnl + fx_pnl + cross_pnl
            jpy_return = (Decimal("1") + r_us) * (Decimal("1") + r_fx) - Decimal("1")
        elif holding.asset_class == AssetClass.JP_EQUITY:
            base_jpy = native_dec
            local_pnl = base_jpy * r_jp
            fx_pnl = Decimal("0")
            cross_pnl = Decimal("0")
            total_pnl = local_pnl
            jpy_return = r_jp
        elif holding.asset_class == AssetClass.JPY_CASH:
            base_jpy = native_dec
            local_pnl = Decimal("0")
            fx_pnl = Decimal("0")
            cross_pnl = Decimal("0")
            total_pnl = Decimal("0")
            jpy_return = Decimal("0")
        else:
            raise InvalidHoldingError(f"未対応の資産区分です: {holding.asset_class!r}")

        post_jpy = base_jpy + total_pnl

        sum_base += base_jpy
        sum_post += post_jpy
        sum_local_eq += local_pnl
        sum_fx += fx_pnl
        sum_cross += cross_pnl
        sum_total += total_pnl

        breakdowns.append(
            HoldingShockBreakdown(
                symbol=display_symbol,
                name=display_name,
                asset_class=holding.asset_class,
                native_currency=holding.native_currency,
                market_value_native=float(native_dec),
                base_value_jpy=float(base_jpy),
                post_shock_value_jpy=float(post_jpy),
                local_equity_pnl_jpy=float(local_pnl),
                fx_pnl_jpy=float(fx_pnl),
                cross_term_pnl_jpy=float(cross_pnl),
                total_pnl_jpy=float(total_pnl),
                total_return_jpy=float(jpy_return if base_jpy > Decimal("0") else Decimal("0")),
            )
        )

    total_return_dec = (
        sum_total / sum_base if sum_base > Decimal("0") else Decimal("0")
    )

    as_of_str = (
        valuation_as_of.strip()
        if isinstance(valuation_as_of, str) and valuation_as_of.strip()
        else datetime.now(JST).strftime("%Y-%m-%d %H:%M JST")
    )
    if data_mode == DataMode.DEMO:
        source_label = "合成デモデータ（架空の試算用ポートフォリオ・実保有額とは完全分離）"
    else:
        source_label = "ローカル手動入力（ブラウザとローカルPython間のみで処理・リポジトリ未保存）"

    validated_scenario = ShockScenario(
        us_equity_shock=float(r_us),
        jp_equity_shock=float(r_jp),
        fx_shock=float(r_fx),
        label=scenario.label,
    )

    return ShockValuationResult(
        data_mode=data_mode,
        is_demo=(data_mode == DataMode.DEMO),
        valuation_as_of=as_of_str,
        data_source_label=source_label,
        usdjpy=float(fx_rate_dec) if fx_rate_dec is not None else None,
        scenario=validated_scenario,
        total_base_value_jpy=float(sum_base),
        total_post_shock_value_jpy=float(sum_post),
        total_local_equity_pnl_jpy=float(sum_local_eq),
        total_fx_pnl_jpy=float(sum_fx),
        total_cross_term_pnl_jpy=float(sum_cross),
        total_pnl_jpy=float(sum_total),
        total_return_jpy=float(total_return_dec),
        holdings=tuple(breakdowns),
        assumptions=DEFAULT_ASSUMPTIONS,
        excluded_factors=DEFAULT_EXCLUDED_FACTORS,
    )


def parse_calculation_request(payload: Mapping[str, Any]) -> tuple[
    tuple[HoldingInput, ...],
    ShockScenario,
    Optional[float],
    DataMode,
    Optional[str],
]:
    """Parse a JSON-like request payload into typed Python calculation arguments."""
    if not isinstance(payload, Mapping):
        raise ShockCalculationError("リクエスト形式が不正です（JSONオブジェクトが必要です）。")

    raw_mode = payload.get("data_mode", DataMode.LOCAL.value)
    try:
        data_mode = DataMode(str(raw_mode))
    except ValueError as exc:
        raise ShockCalculationError(f"不正な data_mode です: {raw_mode!r}") from exc

    raw_holdings = payload.get("holdings")
    if not isinstance(raw_holdings, list):
        raise InvalidHoldingError("holdings は配列で指定してください。")

    parsed_holdings: list[HoldingInput] = []
    for idx, item in enumerate(raw_holdings, start=1):
        if not isinstance(item, Mapping):
            raise InvalidHoldingError(f"{idx}行目の保有データ形式が不正です。")
        raw_ac = item.get("asset_class")
        try:
            asset_class = AssetClass(str(raw_ac))
        except ValueError as exc:
            raise InvalidHoldingError(f"{idx}行目の資産区分が不正です: {raw_ac!r}") from exc
        raw_val = item.get("market_value_native")
        # Pass raw value through _to_decimal validation inside calculate_shock via float/None check
        dec_val = _to_decimal(
            raw_val,
            f"{str(item.get('name') or item.get('symbol') or f'{idx}行目')} の評価額",
            error_cls=InvalidHoldingError,
        )
        parsed_holdings.append(
            HoldingInput(
                symbol=str(item.get("symbol", "")),
                name=str(item.get("name", "")),
                asset_class=asset_class,
                market_value_native=float(dec_val),
            )
        )

    raw_shocks = payload.get("shocks")
    if not isinstance(raw_shocks, Mapping):
        raise InvalidShockInputError("shocks オブジェクトが未指定です。")

    def _opt_float(raw: Any, label: str, err_cls: type[ShockCalculationError]) -> Optional[float]:
        if raw is None or (isinstance(raw, str) and not raw.strip()):
            return None
        return float(_to_decimal(raw, label, error_cls=err_cls))

    scenario = ShockScenario(
        us_equity_shock=_opt_float(
            raw_shocks.get("us_equity_shock"), "米国株の変化率", InvalidShockInputError
        ),
        jp_equity_shock=_opt_float(
            raw_shocks.get("jp_equity_shock"), "国内株の変化率", InvalidShockInputError
        ),
        fx_shock=_opt_float(
            raw_shocks.get("fx_shock"), "USD/JPYの変化率", InvalidShockInputError
        ),
        label=str(raw_shocks.get("label", "カスタム")),
    )

    usdjpy = _opt_float(payload.get("usdjpy"), "USD/JPY 為替レート", MissingFxRateError)
    valuation_as_of = payload.get("valuation_as_of")
    if valuation_as_of is not None and not isinstance(valuation_as_of, str):
        valuation_as_of = str(valuation_as_of)

    return tuple(parsed_holdings), scenario, usdjpy, data_mode, valuation_as_of


def result_to_dict(result: ShockValuationResult) -> dict[str, Any]:
    """Serialize `ShockValuationResult` into a JSON-ready dict (decimals + JPY)."""
    return {
        "data_mode": result.data_mode.value,
        "is_demo": result.is_demo,
        "valuation_as_of": result.valuation_as_of,
        "data_source_label": result.data_source_label,
        "usdjpy": result.usdjpy,
        "scenario": {
            "us_equity_shock": result.scenario.us_equity_shock,
            "jp_equity_shock": result.scenario.jp_equity_shock,
            "fx_shock": result.scenario.fx_shock,
            "label": result.scenario.label,
        },
        "summary": {
            "total_base_value_jpy": result.total_base_value_jpy,
            "total_post_shock_value_jpy": result.total_post_shock_value_jpy,
            "total_local_equity_pnl_jpy": result.total_local_equity_pnl_jpy,
            "total_fx_pnl_jpy": result.total_fx_pnl_jpy,
            "total_cross_term_pnl_jpy": result.total_cross_term_pnl_jpy,
            "total_pnl_jpy": result.total_pnl_jpy,
            "total_return_jpy": result.total_return_jpy,
        },
        "holdings": [
            {
                "symbol": h.symbol,
                "name": h.name,
                "asset_class": h.asset_class.value,
                "native_currency": h.native_currency,
                "market_value_native": h.market_value_native,
                "base_value_jpy": h.base_value_jpy,
                "post_shock_value_jpy": h.post_shock_value_jpy,
                "local_equity_pnl_jpy": h.local_equity_pnl_jpy,
                "fx_pnl_jpy": h.fx_pnl_jpy,
                "cross_term_pnl_jpy": h.cross_term_pnl_jpy,
                "total_pnl_jpy": h.total_pnl_jpy,
                "total_return_jpy": h.total_return_jpy,
            }
            for h in result.holdings
        ],
        "assumptions": list(result.assumptions),
        "excluded_factors": list(result.excluded_factors),
    }


def presets_to_list() -> list[dict[str, Any]]:
    """Serialize built-in presets (rates strictly as decimals)."""
    return [
        {
            "preset_id": p.preset_id,
            "label": p.label,
            "description": p.description,
            "us_equity_shock": p.us_equity_shock,
            "jp_equity_shock": p.jp_equity_shock,
            "fx_shock": p.fx_shock,
        }
        for p in SHOCK_PRESETS
    ]
