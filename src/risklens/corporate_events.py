"""Corporate earnings calendar and ex-dividend date acquisition layer for RiskLens.

Design rules:
- Zero `gs_quant` imports; network I/O occurs only when `YahooCorporateEventSource` is explicitly used.
- Accepts a portfolio `Sequence[HoldingInput]` and returns each holding's next earnings date,
  next ex-dividend date, trailing annual dividend yield (decimal fraction, internal RiskLens unit),
  days remaining from `as_of`, and portfolio weight paired with days-to-earnings as factual
  decision material for pre-earnings position checks.
- Never extrapolates or guesses unannounced dates, and never returns a date strictly earlier
  than `as_of` as a "next" event. Unavailable or past-only fields return `None` with an explicit reason.
- Uses strictly factual, non-predictive, non-advisory wording.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
import math
from typing import Any, Mapping, Optional, Protocol, Sequence, Union
from zoneinfo import ZoneInfo

import pandas as pd

from risklens.shock import AssetClass, HoldingInput, InvalidHoldingError, MissingFxRateError

JST = timezone(timedelta(hours=9))

CORPORATE_EVENTS_DISCLAIMER = (
    "公開カレンダーおよび過去実績に基づく参考情報であり、日程の確定や将来の配当・成果を保証するものではありません。"
)

FORBIDDEN_EVENT_WORDS: tuple[str, ...] = (
    "買うべき",
    "売るべき",
    "おすすめ",
    "オススメ",
    "推奨",
    "購入すべき",
    "売却すべき",
    "縮小すべき",
    "予測",
    "予想",
    "買い時",
    "売り時",
)


def _finite_non_negative(raw: Any) -> Optional[float]:
    if isinstance(raw, bool) or raw is None:
        return None
    try:
        val = float(raw)
    except (TypeError, ValueError, OverflowError):
        return None
    if not math.isfinite(val) or val < 0.0:
        return None
    return val


def _coerce_date(raw: Any, *, tz_name: str = "UTC") -> Optional[date]:
    """Convert date / datetime / pandas Timestamp / Unix epoch seconds into a `date`."""
    if raw is None or isinstance(raw, bool):
        return None
    if isinstance(raw, datetime):
        return raw.date()
    if isinstance(raw, date):
        return raw
    if isinstance(raw, pd.Timestamp):
        if pd.isna(raw):
            return None
        return raw.date()
    if isinstance(raw, (int, float)):
        if not math.isfinite(float(raw)) or float(raw) <= 0.0:
            return None
        try:
            zone = ZoneInfo(tz_name)
        except Exception:
            zone = ZoneInfo("UTC")
        try:
            return datetime.fromtimestamp(float(raw), zone).date()
        except (OSError, OverflowError, ValueError):
            return None
    if isinstance(raw, str):
        text = raw.strip()
        if not text:
            return None
        try:
            return date.fromisoformat(text[:10])
        except ValueError:
            try:
                ts = pd.Timestamp(text)
                return None if pd.isna(ts) else ts.date()
            except Exception:
                return None
    return None


def _extract_dates_from_value(raw: Any, *, tz_name: str = "UTC") -> list[date]:
    """Extract zero or more `date` objects recursively from scalar, list, tuple, or Series/Index."""
    if raw is None:
        return []
    if isinstance(raw, (list, tuple, set)):
        out: list[date] = []
        for item in raw:
            out.extend(_extract_dates_from_value(item, tz_name=tz_name))
        return out
    if isinstance(raw, (pd.Series, pd.Index)):
        out = []
        for item in raw.tolist():
            out.extend(_extract_dates_from_value(item, tz_name=tz_name))
        return out
    single = _coerce_date(raw, tz_name=tz_name)
    return [single] if single is not None else []


def _resolve_reference_date(as_of: Optional[Union[date, str]]) -> date:
    if as_of is None:
        return datetime.now(JST).date()
    if isinstance(as_of, datetime):
        return as_of.date()
    if isinstance(as_of, date):
        return as_of
    if isinstance(as_of, str):
        text = as_of.strip()
        if not text:
            raise ValueError("as_of が空文字列です。YYYY-MM-DD 形式または date を指定してください。")
        return date.fromisoformat(text[:10])
    raise TypeError(f"as_of は date または ISO 日付文字列で指定してください: {as_of!r}")


@dataclass(frozen=True)
class RawCorporateEventData:
    """Unfiltered event snapshot returned by a `CorporateEventSource` for one ticker."""

    earnings_dates: tuple[date, ...] = ()
    ex_dividend_dates: tuple[date, ...] = ()
    dividend_yield: Optional[float] = None  # Decimal fraction (e.g. 0.025 for 2.5%)
    source_label: str = "yfinance"
    earnings_unavailable_reason: Optional[str] = None
    ex_dividend_unavailable_reason: Optional[str] = None
    dividend_yield_unavailable_reason: Optional[str] = None


class CorporateEventSource(Protocol):
    """Pluggable provider for corporate calendar & dividend yield data."""

    def fetch_events(self, ticker: str) -> RawCorporateEventData:
        ...


class YahooCorporateEventSource:
    """Fetch corporate earnings & dividend dates via `yfinance` (US & available TSE equities).

    - Uses `trailingAnnualDividendYield` (decimal fraction) to avoid inconsistent unit scaling.
    - Never fabricates missing Japanese or US calendar entries; missing fields remain empty/`None`.
    """

    def fetch_events(self, ticker: str) -> RawCorporateEventData:
        import yfinance as yf

        sym = (ticker or "").strip()
        default_tz = "Asia/Tokyo" if sym.upper().endswith(".T") else "America/New_York"
        yf_ticker = yf.Ticker(sym)

        cal_error: Optional[str] = None
        info_error: Optional[str] = None
        calendar_obj: Any = None
        info_dict: Mapping[str, Any] = {}

        try:
            calendar_obj = yf_ticker.calendar
        except Exception as exc:
            cal_error = f"カレンダー取得失敗（{type(exc).__name__}）"

        try:
            fetched_info = yf_ticker.get_info()
            if isinstance(fetched_info, Mapping):
                info_dict = fetched_info
        except Exception as exc:
            info_error = f"銘柄属性取得失敗（{type(exc).__name__}）"

        if cal_error and info_error:
            raise RuntimeError(f"{cal_error} / {info_error}")

        tz_name = str(info_dict.get("exchangeTimezoneName") or default_tz)

        earnings_candidates: list[date] = []
        ex_div_candidates: list[date] = []

        # 1. Extract from `calendar` (dict in yfinance 1.x, DataFrame in older versions)
        if isinstance(calendar_obj, Mapping):
            earnings_candidates.extend(
                _extract_dates_from_value(calendar_obj.get("Earnings Date"), tz_name=tz_name)
            )
            ex_div_candidates.extend(
                _extract_dates_from_value(calendar_obj.get("Ex-Dividend Date"), tz_name=tz_name)
            )
        elif isinstance(calendar_obj, pd.DataFrame) and not calendar_obj.empty:
            if "Earnings Date" in calendar_obj.index:
                earnings_candidates.extend(
                    _extract_dates_from_value(calendar_obj.loc["Earnings Date"], tz_name=tz_name)
                )
            elif "Earnings Date" in calendar_obj.columns:
                earnings_candidates.extend(
                    _extract_dates_from_value(calendar_obj["Earnings Date"], tz_name=tz_name)
                )
            if "Ex-Dividend Date" in calendar_obj.index:
                ex_div_candidates.extend(
                    _extract_dates_from_value(calendar_obj.loc["Ex-Dividend Date"], tz_name=tz_name)
                )
            elif "Ex-Dividend Date" in calendar_obj.columns:
                ex_div_candidates.extend(
                    _extract_dates_from_value(calendar_obj["Ex-Dividend Date"], tz_name=tz_name)
                )

        # 2. Fallback to explicit timestamps in `info` if `calendar` lacked them
        if not earnings_candidates and info_dict:
            for key in ("earningsTimestampStart", "earningsTimestampEnd", "earningsTimestamp"):
                earnings_candidates.extend(
                    _extract_dates_from_value(info_dict.get(key), tz_name=tz_name)
                )
        if not ex_div_candidates and info_dict:
            ex_div_candidates.extend(
                _extract_dates_from_value(info_dict.get("exDividendDate"), tz_name=tz_name)
            )

        # 3. Trailing annual dividend yield (decimal fraction, consistent with `valuation.py`)
        div_yield = _finite_non_negative(info_dict.get("trailingAnnualDividendYield"))
        div_reason: Optional[str] = None
        if div_yield is None:
            div_reason = info_error or "実績配当利回りデータ未提供"

        is_jp = sym.upper().endswith(".T")
        earn_reason = (
            cal_error
            or ("日本株の次回決算日データ未提供（yfinance未収録）" if is_jp else "次回決算日データ未提供")
            if not earnings_candidates
            else None
        )
        ex_reason = (
            cal_error
            or ("日本株の次回配当落ち日データ未提供（yfinance未収録）" if is_jp else "次回配当落ち日データ未提供")
            if not ex_div_candidates
            else None
        )

        return RawCorporateEventData(
            earnings_dates=tuple(sorted(set(earnings_candidates))),
            ex_dividend_dates=tuple(sorted(set(ex_div_candidates))),
            dividend_yield=div_yield,
            source_label="yfinance",
            earnings_unavailable_reason=earn_reason,
            ex_dividend_unavailable_reason=ex_reason,
            dividend_yield_unavailable_reason=div_reason,
        )


@dataclass(frozen=True)
class HoldingCorporateEvent:
    """Normalized corporate event & dividend snapshot for a single portfolio holding."""

    symbol: str
    name: str
    asset_class: str
    base_value_jpy: float
    weight: float
    next_earnings_date: Optional[str]
    earnings_window_end: Optional[str]
    days_to_earnings: Optional[int]
    earnings_reason: Optional[str]
    next_ex_dividend_date: Optional[str]
    days_to_ex_dividend: Optional[int]
    ex_dividend_reason: Optional[str]
    dividend_yield: Optional[float]  # Decimal fraction (0.025 == 2.5%)
    dividend_yield_reason: Optional[str]
    source_label: str


@dataclass(frozen=True)
class PreEarningsPositionItem:
    """Factual pairing of days-to-earnings and portfolio weight for pre-earnings position checks."""

    symbol: str
    name: str
    asset_class: str
    base_value_jpy: float
    weight: float
    next_earnings_date: Optional[str]
    days_to_earnings: Optional[int]
    is_within_notice_window: bool
    exceeds_weight_threshold: bool
    matches_notice_criteria: bool
    status_note: str


@dataclass(frozen=True)
class CorporateEventsReport:
    """Portfolio-wide corporate calendar, ex-dividend schedule, and pre-earnings position check material."""

    as_of: str
    total_base_value_jpy: float
    earnings_notice_days: int
    position_weight_threshold: float
    holdings: tuple[HoldingCorporateEvent, ...]
    position_check_items: tuple[PreEarningsPositionItem, ...]
    disclaimer: str = CORPORATE_EVENTS_DISCLAIMER


def _classify_fetch_failure(exc: Exception) -> str:
    msg = str(exc).lower()
    if isinstance(exc, ModuleNotFoundError) or ("yfinance" in msg and "module" in msg):
        return "yfinance未導入"
    if isinstance(exc, TimeoutError) or "timeout" in msg or "timed out" in msg:
        return "通信タイムアウト"
    if any(tok in msg for tok in ("connection", "network", "dns", "urlopen", "offline")):
        return "通信失敗"
    return f"データ取得失敗（{type(exc).__name__}）"


def _compute_portfolio_jpy_weights(
    holdings: Sequence[HoldingInput],
    usdjpy: Optional[float],
) -> tuple[list[float], list[float], float]:
    if not holdings:
        raise InvalidHoldingError("保有銘柄リストが空です。")

    has_us = any(h.asset_class == AssetClass.US_EQUITY for h in holdings)
    if has_us:
        if usdjpy is None or isinstance(usdjpy, bool) or not math.isfinite(float(usdjpy)) or float(usdjpy) <= 0.0:
            raise MissingFxRateError(
                "米国株を含む保有比率の算出には正の USD/JPY レートが必要です（欠損のゼロ埋めは行いません）。"
            )
    fx = float(usdjpy) if usdjpy is not None else 0.0

    base_vals: list[float] = []
    for h in holdings:
        val = float(h.market_value_native)
        if not math.isfinite(val) or val < 0.0:
            raise InvalidHoldingError(f"保有銘柄 {h.symbol!r} の評価額が不正です: {h.market_value_native!r}")
        if h.asset_class == AssetClass.US_EQUITY:
            base_vals.append(val * fx)
        else:
            base_vals.append(val)

    total_jpy = float(sum(base_vals))
    if total_jpy <= 0.0:
        weights = [0.0 for _ in base_vals]
    else:
        weights = [v / total_jpy for v in base_vals]
    return base_vals, weights, total_jpy


def _select_next_date(
    raw_dates: Sequence[date],
    ref_date: date,
    *,
    event_label: str,
    fallback_reason: Optional[str],
) -> tuple[Optional[str], Optional[str], Optional[int], Optional[str]]:
    """Select earliest date >= `ref_date`; strictly reject past dates without guessing."""
    cleaned = sorted(set(raw_dates))
    if not cleaned:
        return None, None, None, (fallback_reason or f"次回{event_label}データ未提供")

    future_or_today = [d for d in cleaned if d >= ref_date]
    if not future_or_today:
        latest_past = cleaned[-1].isoformat()
        return (
            None,
            None,
            None,
            f"次回{event_label}が未公表（取得値は過去日: {latest_past}）",
        )

    first = future_or_today[0]
    window_end = future_or_today[-1].isoformat() if len(future_or_today) > 1 else None
    days_until = int((first - ref_date).days)
    return first.isoformat(), window_end, days_until, None


def _non_applicable_reason(holding: HoldingInput) -> Optional[str]:
    sym_upper = holding.symbol.strip().upper()
    if holding.asset_class == AssetClass.JPY_CASH:
        if sym_upper.startswith("FUND-CASH-"):
            return "投資信託は個別企業の決算・配当落ち日取得の対象外です"
        return "円現金は決算・配当の対象外です"
    if sym_upper == "DEMO" or sym_upper.startswith("DEMO-"):
        return "合成デモ銘柄は公開イベントデータの対象外です"
    return None


def fetch_corporate_events(
    holdings: Sequence[HoldingInput],
    *,
    usdjpy: Optional[float] = None,
    as_of: Optional[Union[date, str]] = None,
    source: Optional[CorporateEventSource] = None,
    earnings_notice_days: int = 14,
    position_weight_threshold: float = 0.10,
) -> CorporateEventsReport:
    """Fetch next earnings date, next ex-dividend date, dividend yield, and pre-earnings position metrics.

    Args:
        holdings: Portfolio holdings (`HoldingInput`).
        usdjpy: Spot USD/JPY rate required when `holdings` contains `AssetClass.US_EQUITY`.
        as_of: Reference calendar date for `days_to_*` and past-date rejection (defaults to JST today).
        source: Pluggable `CorporateEventSource` (defaults to `YahooCorporateEventSource`).
        earnings_notice_days: Non-negative day threshold for factual pre-earnings window flag.
        position_weight_threshold: Decimal portfolio weight threshold (e.g. `0.10` = 10%) for factual flag.
    """
    if earnings_notice_days < 0:
        raise ValueError("earnings_notice_days は 0 以上の整数で指定してください。")
    if not (0.0 <= position_weight_threshold <= 1.0):
        raise ValueError("position_weight_threshold は [0.0, 1.0] の小数で指定してください。")

    ref_date = _resolve_reference_date(as_of)
    base_vals, weights, total_jpy = _compute_portfolio_jpy_weights(holdings, usdjpy)
    provider: Optional[CorporateEventSource] = source

    event_rows: list[HoldingCorporateEvent] = []
    position_items: list[PreEarningsPositionItem] = []

    for h, base_jpy, w in zip(holdings, base_vals, weights):
        sym = h.symbol.strip()
        na_reason = _non_applicable_reason(h)
        if na_reason is not None:
            row = HoldingCorporateEvent(
                symbol=sym,
                name=h.name,
                asset_class=h.asset_class.value,
                base_value_jpy=base_jpy,
                weight=w,
                next_earnings_date=None,
                earnings_window_end=None,
                days_to_earnings=None,
                earnings_reason=na_reason,
                next_ex_dividend_date=None,
                days_to_ex_dividend=None,
                ex_dividend_reason=na_reason,
                dividend_yield=None,
                dividend_yield_reason=na_reason,
                source_label="non_applicable",
            )
        else:
            if provider is None:
                provider = YahooCorporateEventSource()
            try:
                raw = provider.fetch_events(sym)
                earn_date, earn_end, earn_days, earn_reason = _select_next_date(
                    raw.earnings_dates,
                    ref_date,
                    event_label="決算日",
                    fallback_reason=raw.earnings_unavailable_reason,
                )
                ex_date, _, ex_days, ex_reason = _select_next_date(
                    raw.ex_dividend_dates,
                    ref_date,
                    event_label="配当落ち日",
                    fallback_reason=raw.ex_dividend_unavailable_reason,
                )
                div_yield = _finite_non_negative(raw.dividend_yield)
                div_reason = (
                    None
                    if div_yield is not None
                    else (raw.dividend_yield_unavailable_reason or "実績配当利回りデータ未提供")
                )
                row = HoldingCorporateEvent(
                    symbol=sym,
                    name=h.name,
                    asset_class=h.asset_class.value,
                    base_value_jpy=base_jpy,
                    weight=w,
                    next_earnings_date=earn_date,
                    earnings_window_end=earn_end,
                    days_to_earnings=earn_days,
                    earnings_reason=earn_reason,
                    next_ex_dividend_date=ex_date,
                    days_to_ex_dividend=ex_days,
                    ex_dividend_reason=ex_reason,
                    dividend_yield=div_yield,
                    dividend_yield_reason=div_reason,
                    source_label=raw.source_label,
                )
            except Exception as exc:
                fail_reason = _classify_fetch_failure(exc)
                row = HoldingCorporateEvent(
                    symbol=sym,
                    name=h.name,
                    asset_class=h.asset_class.value,
                    base_value_jpy=base_jpy,
                    weight=w,
                    next_earnings_date=None,
                    earnings_window_end=None,
                    days_to_earnings=None,
                    earnings_reason=fail_reason,
                    next_ex_dividend_date=None,
                    days_to_ex_dividend=None,
                    ex_dividend_reason=fail_reason,
                    dividend_yield=None,
                    dividend_yield_reason=fail_reason,
                    source_label="error",
                )

        event_rows.append(row)

        # Pre-earnings position check material (skip pure JPY cash, keep all equities/funds)
        if h.asset_class != AssetClass.JPY_CASH or sym.upper().startswith("FUND-CASH-"):
            in_window = (
                row.days_to_earnings is not None
                and 0 <= row.days_to_earnings <= earnings_notice_days
            )
            over_weight = w >= position_weight_threshold - 1e-12
            matches = bool(in_window and over_weight)
            pct_str = f"{w * 100.0:.1f}%"
            if row.days_to_earnings is not None and row.next_earnings_date is not None:
                note = (
                    f"次回決算日 {row.next_earnings_date}（残り {row.days_to_earnings} 日）・保有比率 {pct_str}"
                )
            else:
                note = f"次回決算日未取得（{row.earnings_reason or '理由不明'}）・保有比率 {pct_str}"

            position_items.append(
                PreEarningsPositionItem(
                    symbol=sym,
                    name=h.name,
                    asset_class=h.asset_class.value,
                    base_value_jpy=base_jpy,
                    weight=w,
                    next_earnings_date=row.next_earnings_date,
                    days_to_earnings=row.days_to_earnings,
                    is_within_notice_window=in_window,
                    exceeds_weight_threshold=over_weight,
                    matches_notice_criteria=matches,
                    status_note=note,
                )
            )

    position_items.sort(
        key=lambda item: (
            0 if item.days_to_earnings is not None else 1,
            item.days_to_earnings if item.days_to_earnings is not None else 10**9,
            -item.weight,
            item.symbol,
        )
    )

    return CorporateEventsReport(
        as_of=ref_date.isoformat(),
        total_base_value_jpy=total_jpy,
        earnings_notice_days=earnings_notice_days,
        position_weight_threshold=position_weight_threshold,
        holdings=tuple(event_rows),
        position_check_items=tuple(position_items),
        disclaimer=CORPORATE_EVENTS_DISCLAIMER,
    )


def corporate_events_to_dict(report: CorporateEventsReport) -> dict[str, Any]:
    """Serialize `CorporateEventsReport` into a JSON-ready dictionary."""
    return {
        "as_of": report.as_of,
        "total_base_value_jpy": report.total_base_value_jpy,
        "earnings_notice_days": report.earnings_notice_days,
        "position_weight_threshold": report.position_weight_threshold,
        "disclaimer": report.disclaimer,
        "holdings": [
            {
                "symbol": h.symbol,
                "name": h.name,
                "asset_class": h.asset_class,
                "base_value_jpy": h.base_value_jpy,
                "weight": h.weight,
                "next_earnings_date": h.next_earnings_date,
                "earnings_window_end": h.earnings_window_end,
                "days_to_earnings": h.days_to_earnings,
                "earnings_reason": h.earnings_reason,
                "next_ex_dividend_date": h.next_ex_dividend_date,
                "days_to_ex_dividend": h.days_to_ex_dividend,
                "ex_dividend_reason": h.ex_dividend_reason,
                "dividend_yield": h.dividend_yield,
                "dividend_yield_reason": h.dividend_yield_reason,
                "source_label": h.source_label,
            }
            for h in report.holdings
        ],
        "position_check_items": [
            {
                "symbol": p.symbol,
                "name": p.name,
                "asset_class": p.asset_class,
                "base_value_jpy": p.base_value_jpy,
                "weight": p.weight,
                "next_earnings_date": p.next_earnings_date,
                "days_to_earnings": p.days_to_earnings,
                "is_within_notice_window": p.is_within_notice_window,
                "exceeds_weight_threshold": p.exceeds_weight_threshold,
                "matches_notice_criteria": p.matches_notice_criteria,
                "status_note": p.status_note,
            }
            for p in report.position_check_items
        ],
    }
