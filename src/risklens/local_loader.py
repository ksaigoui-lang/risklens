"""Local CSV/JSON loader for portfolio holdings and daily price history.

Design rules:
1. Real holdings and local price files MUST reside either outside the repository
   or under `.gitignore`-protected paths (`local_data/`, `data/local/`, `data/cache/`,
   `*.local.csv`, `*.local.json`). Unprotected in-repo paths are rejected by default.
2. Strict separation between `DataMode.DEMO` (synthetic demo) and `DataMode.LOCAL`
   (local real/user files): local loader outputs are ALWAYS `DataMode.LOCAL` and
   reject any attempt to tag or mix `demo` mode.
3. Missing values, zero-filled missing quotes, duplicate/misaligned/stale dates,
   and currency or unit-scale mismatches (`JPY` vs `USD`, `万円`, `cents`, inverted
   `JPY/USD` rates) raise explicit typed errors and are NEVER silently zero-filled.
4. Zero `gs_quant` imports and zero outbound network calls.
"""

from __future__ import annotations

import csv
import json
import math
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

import numpy as np
import pandas as pd

from risklens.shock import (
    AssetClass,
    DataMode,
    HoldingInput,
    InvalidHoldingError,
    MissingFxRateError,
    ShockCalculationError,
)

DEFAULT_REPO_ROOT = Path(__file__).resolve().parents[2]
FX_COLUMN_ALIASES = frozenset({"USDJPY", "USD/JPY", "USD_JPY", "JPY=X", "USDJPY=X"})
MISSING_TOKENS = frozenset({"", "na", "n/a", "nan", "null", "none", "-"})
CANONICAL_UNIT_TOKENS: dict[str, str] = {
    "jpy": "JPY",
    "yen": "JPY",
    "円": "JPY",
    "1円": "JPY",
    "usd": "USD",
    "dollar": "USD",
    "dollars": "USD",
    "ドル": "USD",
    "米ドル": "USD",
    "1usd": "USD",
}
FORBIDDEN_SCALED_UNIT_TOKENS = frozenset(
    {
        "万円",
        "man",
        "man_jpy",
        "10000jpy",
        "千円",
        "sen",
        "thousand_jpy",
        "1000jpy",
        "億円",
        "cent",
        "cents",
        "usd_cent",
        "kusd",
        "musd",
    }
)


class LocalDataLoaderError(ShockCalculationError):
    """Base error for local CSV/JSON loading and validation failures."""

    error_code: str = "local_data_loader_error"


class UnprotectedLocalDataPathError(LocalDataLoaderError):
    """Raised when a local data file is placed in a non-gitignored path inside the repository."""

    error_code: str = "unprotected_local_data_path"


class DemoModeMixingError(LocalDataLoaderError):
    """Raised when a local file attempts to declare demo mode or mix synthetic demo symbols."""

    error_code: str = "demo_mode_mixing"


class CurrencyUnitMismatchError(LocalDataLoaderError):
    """Raised on currency vs asset_class mismatch, non-canonical unit scale (万円/cents), or inverted FX."""

    error_code: str = "currency_unit_mismatch"


class DateAlignmentError(LocalDataLoaderError):
    """Raised on duplicate dates, unparseable dates, insufficient common dates, or stale series lag."""

    error_code: str = "date_alignment_error"


class MissingOrInvalidPriceError(LocalDataLoaderError):
    """Raised on missing required price series, zero/negative prices, or insufficient valid quotes."""

    error_code: str = "missing_or_invalid_price"


@dataclass(frozen=True)
class LocalHoldingsSnapshot:
    """Validated local holdings loaded strictly in `DataMode.LOCAL`."""

    data_mode: DataMode
    source_path: Path
    valuation_as_of: Optional[str]
    usdjpy: Optional[float]
    holdings: tuple[HoldingInput, ...]
    warnings: tuple[str, ...]


@dataclass(frozen=True)
class LocalPriceHistoryBundle:
    """Validated local price history series and alignment diagnostics."""

    source_path: Path
    price_series_by_symbol: dict[str, pd.Series]
    usdjpy_history: Optional[pd.Series]
    currencies_by_symbol: dict[str, str]
    raw_union_days: int
    common_aligned_days: int
    dropped_asymmetric_days: int
    start_date: str
    end_date: str
    latest_date_by_symbol: dict[str, str]
    warnings: tuple[str, ...]


@dataclass(frozen=True)
class LocalPortfolioBundle:
    """Combined local holdings + local price history ready for shock & VaR/ES evaluation."""

    holdings_snapshot: LocalHoldingsSnapshot
    price_bundle: Optional[LocalPriceHistoryBundle]
    effective_usdjpy: Optional[float]
    effective_as_of: Optional[str]
    warnings: tuple[str, ...]


def is_gitignored_local_repo_path(resolved_path: Path, repo_root: Path) -> bool:
    """Return True if `resolved_path` inside `repo_root` matches protected `.gitignore` patterns."""
    try:
        rel = resolved_path.relative_to(repo_root)
    except ValueError:
        return True  # Outside repository is always safe

    parts = rel.parts
    if not parts:
        return False
    if parts[0] == "local_data":
        return True
    if len(parts) >= 2 and parts[0] == "data" and parts[1] in ("local", "cache"):
        return True
    name_lower = resolved_path.name.lower()
    if name_lower.endswith(".local.csv") or name_lower.endswith(".local.json"):
        return True
    return False


def verify_local_data_path_safety(
    path: str | Path,
    *,
    repo_root: Optional[Path] = None,
    enforce_repo_protection: bool = True,
) -> Path:
    """Ensure local data files exist and are not placed in tracked/unprotected repo paths."""
    resolved = Path(path).expanduser().resolve()
    root = (repo_root or DEFAULT_REPO_ROOT).resolve()

    if enforce_repo_protection:
        try:
            rel = resolved.relative_to(root)
            in_repo = True
        except ValueError:
            rel = None
            in_repo = False

        if in_repo and not is_gitignored_local_repo_path(resolved, root):
            raise UnprotectedLocalDataPathError(
                f"実データ誤コミット防止のため、リポジトリ内の非除外パス ({rel}) からのローカル読込を拒否しました。"
                "リポジトリ外のディレクトリ、または .gitignore 対象の local_data/ 配下・*.local.csv・*.local.json に配置してください。"
            )

    if not resolved.exists() or not resolved.is_file():
        raise LocalDataLoaderError(f"指定されたローカルデータファイルが見つかりません: {resolved}")
    return resolved


def _normalize_currency_and_unit(
    raw_currency: Any,
    raw_unit: Any,
    *,
    expected_currency: str,
    row_label: str,
) -> str:
    if raw_currency is None or str(raw_currency).strip() == "":
        raise CurrencyUnitMismatchError(
            f"{row_label}: 通貨 (currency) が未指定です。暗黙推定による円/ドル誤換算を防ぐため 'JPY' または 'USD' を明記してください。"
        )
    cur_token = str(raw_currency).strip()
    cur_lower = cur_token.lower()
    if cur_lower in FORBIDDEN_SCALED_UNIT_TOKENS:
        raise CurrencyUnitMismatchError(
            f"{row_label}: スケール付き通貨単位 ({cur_token!r}) は受け付けません。1円単位 ('JPY') または 1ドル単位 ('USD') に変換してください。"
        )
    canonical_cur = CANONICAL_UNIT_TOKENS.get(cur_lower, cur_token.upper())
    if canonical_cur not in ("JPY", "USD"):
        raise CurrencyUnitMismatchError(
            f"{row_label}: 未対応または曖昧な通貨指定です ({cur_token!r})。'JPY' または 'USD' のみ対応しています。"
        )

    if raw_unit is not None and str(raw_unit).strip() != "":
        unit_token = str(raw_unit).strip()
        unit_lower = unit_token.lower()
        if unit_lower in FORBIDDEN_SCALED_UNIT_TOKENS:
            raise CurrencyUnitMismatchError(
                f"{row_label}: 非標準の金額単位 ({unit_token!r}) が指定されています。誤計算防止のため 1円 ('JPY') または 1ドル ('USD') 単位で統一してください。"
            )
        canonical_unit = CANONICAL_UNIT_TOKENS.get(unit_lower, unit_token.upper())
        if canonical_unit != canonical_cur:
            raise CurrencyUnitMismatchError(
                f"{row_label}: 通貨 ({canonical_cur}) と金額単位 ({unit_token!r}) が一致していません。"
            )

    if canonical_cur != expected_currency:
        raise CurrencyUnitMismatchError(
            f"{row_label}: 資産区分が期待する通貨 ({expected_currency}) と入力通貨 ({canonical_cur}) が一致しません。"
            "（例: 米国株を円換算済み金額のまま us_equity として読み込むと為替が二重換算されるため拒否します）"
        )
    return canonical_cur


def _parse_money_decimal(
    raw_value: Any,
    *,
    field_label: str,
    expected_currency: Optional[str] = None,
    allow_zero: bool = True,
) -> Decimal:
    if raw_value is None or isinstance(raw_value, bool):
        raise InvalidHoldingError(f"{field_label} が欠損しています（0で自動補完しません）。")

    if isinstance(raw_value, (int, float, Decimal)):
        val_f = float(raw_value)
        if not math.isfinite(val_f):
            raise InvalidHoldingError(f"{field_label} に NaN または無限大が含まれています。")
        text = str(raw_value)
    elif isinstance(raw_value, str):
        text = raw_value.strip()
        if text.lower() in MISSING_TOKENS:
            raise InvalidHoldingError(f"{field_label} が空欄または欠損値です（0で自動補完しません）。")
        # Detect currency prefix mismatch (e.g. "¥4,000" on USD or "$250,000" on JPY)
        if text.startswith(("¥", "￥")) or text.endswith("円"):
            if text.endswith(("万円", "千円", "億円")):
                raise CurrencyUnitMismatchError(
                    f"{field_label} にスケール単位 ({text!r}) が含まれています。1円単位の数値で指定してください。"
                )
            if expected_currency == "USD":
                raise CurrencyUnitMismatchError(
                    f"{field_label} は USD 建て項目ですが円記号/円表記 ({text!r}) が付いています。"
                )
            text = text.lstrip("¥￥").rstrip("円").strip()
        elif text.startswith("$"):
            if expected_currency == "JPY":
                raise CurrencyUnitMismatchError(
                    f"{field_label} は JPY 建て項目ですがドル記号 ({text!r}) が付いています。"
                )
            text = text.lstrip("$").strip()
        text = text.replace(",", "")
    else:
        raise InvalidHoldingError(f"{field_label} の型が不正です: {type(raw_value).__name__}")

    try:
        dec = Decimal(text)
    except InvalidOperation as exc:
        raise InvalidHoldingError(f"{field_label} を数値として解釈できません: {raw_value!r}") from exc

    if not dec.is_finite():
        raise InvalidHoldingError(f"{field_label} に無効な数値が含まれています。")
    if allow_zero:
        if dec < Decimal("0"):
            raise InvalidHoldingError(f"{field_label} は 0 以上で指定してください: {raw_value!r}")
    else:
        if dec <= Decimal("0"):
            raise InvalidHoldingError(f"{field_label} は 0 より大きい正の数で指定してください: {raw_value!r}")
    return dec


def _parse_holding_record(record: Mapping[str, Any], row_num: int) -> HoldingInput:
    raw_mode = record.get("data_mode")
    if raw_mode is not None and str(raw_mode).strip().lower() == DataMode.DEMO.value:
        raise DemoModeMixingError(
            f"{row_num}行目: ローカル取込ファイルに data_mode='demo' は指定できません（合成デモと実データの混在禁止）。"
        )

    raw_symbol = str(record.get("symbol") or "").strip()
    if not raw_symbol:
        raise InvalidHoldingError(f"{row_num}行目: symbol（銘柄コード）が未入力です。")
    if raw_symbol.upper().startswith("DEMO-"):
        raise DemoModeMixingError(
            f"{row_num}行目: ローカル取込ファイルに合成デモ専用コード ({raw_symbol!r}) が含まれています。合成デモと実データは混在できません。"
        )

    raw_name = str(record.get("name") or "").strip() or raw_symbol
    raw_ac = str(record.get("asset_class") or "").strip()
    try:
        asset_class = AssetClass(raw_ac)
    except ValueError as exc:
        raise InvalidHoldingError(
            f"{row_num}行目 ({raw_symbol}): asset_class が不正です ({raw_ac!r})。'us_equity', 'jp_equity', 'jpy_cash' のいずれかを指定してください。"
        ) from exc

    expected_cur = "USD" if asset_class == AssetClass.US_EQUITY else "JPY"
    _normalize_currency_and_unit(
        record.get("currency"),
        record.get("unit") if record.get("unit") is not None else record.get("amount_unit"),
        expected_currency=expected_cur,
        row_label=f"{row_num}行目 ({raw_symbol})",
    )

    has_mv = record.get("market_value_native") not in (None, "")
    has_qty = record.get("quantity") not in (None, "")
    has_px = record.get("unit_price_native") not in (None, "")

    if has_qty or has_px:
        if not (has_qty and has_px):
            raise InvalidHoldingError(
                f"{row_num}行目 ({raw_symbol}): quantity と unit_price_native は両方揃えて指定してください。"
            )
        qty_dec = _parse_money_decimal(
            record.get("quantity"),
            field_label=f"{row_num}行目 ({raw_symbol}) の数量 (quantity)",
            allow_zero=True,
        )
        px_dec = _parse_money_decimal(
            record.get("unit_price_native"),
            field_label=f"{row_num}行目 ({raw_symbol}) の単価 (unit_price_native)",
            expected_currency=expected_cur,
            allow_zero=False,
        )
        computed_mv = qty_dec * px_dec
        if has_mv:
            explicit_mv = _parse_money_decimal(
                record.get("market_value_native"),
                field_label=f"{row_num}行目 ({raw_symbol}) の評価額 (market_value_native)",
                expected_currency=expected_cur,
                allow_zero=True,
            )
            tol = max(Decimal("0.05"), abs(computed_mv) * Decimal("0.0001"))
            if abs(explicit_mv - computed_mv) > tol:
                raise CurrencyUnitMismatchError(
                    f"{row_num}行目 ({raw_symbol}): quantity×unit_price_native ({computed_mv}) と "
                    f"market_value_native ({explicit_mv}) が一致しません（通貨換算や単位ズレを確認してください）。"
                )
            mv_dec = explicit_mv
        else:
            mv_dec = computed_mv
    elif has_mv:
        mv_dec = _parse_money_decimal(
            record.get("market_value_native"),
            field_label=f"{row_num}行目 ({raw_symbol}) の評価額 (market_value_native)",
            expected_currency=expected_cur,
            allow_zero=True,
        )
    else:
        raise InvalidHoldingError(
            f"{row_num}行目 ({raw_symbol}): market_value_native または (quantity, unit_price_native) を指定してください。"
        )

    return HoldingInput(
        symbol=raw_symbol,
        name=raw_name,
        asset_class=asset_class,
        market_value_native=float(mv_dec),
    )


def _validate_usdjpy_scale(usdjpy_val: float, context_label: str) -> float:
    if not math.isfinite(usdjpy_val) or usdjpy_val <= 0.0:
        raise MissingFxRateError(f"{context_label}: USD/JPY レートは正の有限値である必要があります ({usdjpy_val!r})。")
    if usdjpy_val < 10.0 or usdjpy_val > 1000.0:
        raise CurrencyUnitMismatchError(
            f"{context_label}: USD/JPY レート ({usdjpy_val}) の単位スケールが異常です。"
            "1米ドルあたりの円建てレート（例: 150.0）を指定してください（逆数の JPY/USD=0.0067 等は不可）。"
        )
    return float(usdjpy_val)


def load_local_holdings(
    path: str | Path,
    *,
    usdjpy_override: Optional[float] = None,
    valuation_as_of_override: Optional[str] = None,
    repo_root: Optional[Path] = None,
    enforce_repo_protection: bool = True,
) -> LocalHoldingsSnapshot:
    """Load and validate local portfolio holdings from a CSV or JSON file."""
    resolved = verify_local_data_path_safety(
        path, repo_root=repo_root, enforce_repo_protection=enforce_repo_protection
    )
    suffix = resolved.suffix.lower()

    file_usdjpy: Optional[float] = None
    file_as_of: Optional[str] = None
    records: list[Mapping[str, Any]] = []

    if suffix == ".json":
        try:
            payload = json.loads(resolved.read_text(encoding="utf-8-sig"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise LocalDataLoaderError(f"保有データ JSON の読込に失敗しました: {exc}") from exc

        if isinstance(payload, Mapping):
            raw_mode = payload.get("data_mode")
            if raw_mode is not None and str(raw_mode).strip().lower() == DataMode.DEMO.value:
                raise DemoModeMixingError(
                    "ローカル保有 JSON に data_mode='demo' が指定されています。合成デモと実データの混在は禁止されています。"
                )
            if payload.get("is_demo") is True:
                raise DemoModeMixingError(
                    "ローカル保有 JSON に is_demo=true が指定されています。合成デモと実データの混在は禁止されています。"
                )
            if payload.get("usdjpy") not in (None, ""):
                dec_fx = _parse_money_decimal(
                    payload.get("usdjpy"),
                    field_label="JSON の usdjpy",
                    allow_zero=False,
                )
                file_usdjpy = _validate_usdjpy_scale(float(dec_fx), "保有JSON usdjpy")
            if payload.get("valuation_as_of") not in (None, ""):
                file_as_of = str(payload.get("valuation_as_of")).strip()
            raw_list = payload.get("holdings")
            if not isinstance(raw_list, list):
                raise InvalidHoldingError("保有データ JSON には 'holdings' 配列が必要です。")
            for idx, item in enumerate(raw_list, start=1):
                if not isinstance(item, Mapping):
                    raise InvalidHoldingError(f"{idx}行目の保有レコードは JSON オブジェクトである必要があります。")
                records.append(item)
        elif isinstance(payload, list):
            for idx, item in enumerate(payload, start=1):
                if not isinstance(item, Mapping):
                    raise InvalidHoldingError(f"{idx}行目の保有レコードは JSON オブジェクトである必要があります。")
                records.append(item)
        else:
            raise InvalidHoldingError("保有データ JSON のトップレベルはオブジェクトまたは配列である必要があります。")

    elif suffix == ".csv":
        try:
            text = resolved.read_text(encoding="utf-8-sig")
        except (OSError, UnicodeDecodeError) as exc:
            raise LocalDataLoaderError(f"保有データ CSV の読込に失敗しました: {exc}") from exc

        non_comment_lines = [
            line for line in text.splitlines() if line.strip() and not line.lstrip().startswith("#")
        ]
        if not non_comment_lines:
            raise InvalidHoldingError("保有データ CSV が空です。")
        reader = csv.DictReader(non_comment_lines)
        if not reader.fieldnames:
            raise InvalidHoldingError("保有データ CSV にヘッダ行がありません。")
        for row in reader:
            records.append({(k.strip() if k else ""): v for k, v in row.items()})
    else:
        raise LocalDataLoaderError(
            f"未対応の保有ファイル拡張子です ({suffix!r})。.csv または .json を使用してください。"
        )

    if not records:
        raise InvalidHoldingError("保有データファイルに銘柄が1件も含まれていません。")

    parsed: list[HoldingInput] = []
    seen_symbols: set[str] = set()
    for idx, rec in enumerate(records, start=1):
        h = _parse_holding_record(rec, idx)
        if h.symbol in seen_symbols:
            raise InvalidHoldingError(
                f"{idx}行目: 銘柄コード {h.symbol!r} が重複しています。同一銘柄は合算して1行で指定してください。"
            )
        seen_symbols.add(h.symbol)
        parsed.append(h)

    eff_usdjpy = file_usdjpy
    if usdjpy_override is not None:
        eff_usdjpy = _validate_usdjpy_scale(float(usdjpy_override), "usdjpy_override")

    eff_as_of = valuation_as_of_override.strip() if valuation_as_of_override else file_as_of
    warnings: list[str] = []
    has_us = any(h.asset_class == AssetClass.US_EQUITY for h in parsed)
    if has_us and eff_usdjpy is None:
        warnings.append(
            "保有ファイルに基準 USD/JPY レートが含まれていません。計算時には USD/JPY スポット値または価格履歴の最新 USD/JPY が必須です。"
        )

    return LocalHoldingsSnapshot(
        data_mode=DataMode.LOCAL,
        source_path=resolved,
        valuation_as_of=eff_as_of,
        usdjpy=eff_usdjpy,
        holdings=tuple(parsed),
        warnings=tuple(warnings),
    )


def _parse_strict_date_index(raw_dates: Sequence[Any], label: str) -> pd.DatetimeIndex:
    parsed_list: list[pd.Timestamp] = []
    for i, raw in enumerate(raw_dates, start=1):
        s = str(raw).strip() if raw is not None else ""
        if not s or s.lower() in MISSING_TOKENS:
            raise DateAlignmentError(f"{label} ({i}行目): 日付が空欄または欠損しています。")
        try:
            ts = pd.Timestamp(s)
        except Exception as exc:
            raise DateAlignmentError(f"{label} ({i}行目): 日付を解釈できません ({raw!r})。") from exc
        if pd.isna(ts):
            raise DateAlignmentError(f"{label} ({i}行目): 無効な日付です ({raw!r})。")
        if ts.tzinfo is not None:
            ts = ts.tz_convert("UTC").tz_localize(None)
        parsed_list.append(ts.normalize())

    idx = pd.DatetimeIndex(parsed_list)
    if idx.has_duplicates:
        dup_val = idx[idx.duplicated()][0].strftime("%Y-%m-%d")
        raise DateAlignmentError(f"{label}: 重複した日付 ({dup_val}) が含まれています。")
    return idx


def _parse_price_cell(raw: Any, label: str) -> float:
    if raw is None or isinstance(raw, bool):
        return float("nan")
    if isinstance(raw, (int, float)):
        val = float(raw)
        if math.isnan(val):
            return float("nan")
        if not math.isfinite(val):
            raise MissingOrInvalidPriceError(f"{label}: 価格に無限大が含まれています。")
    elif isinstance(raw, str):
        s = raw.strip()
        if s.lower() in MISSING_TOKENS:
            return float("nan")
        s = s.replace(",", "")
        try:
            val = float(s)
        except ValueError as exc:
            raise MissingOrInvalidPriceError(f"{label}: 価格を数値として解釈できません ({raw!r})。") from exc
        if math.isnan(val):
            return float("nan")
        if not math.isfinite(val):
            raise MissingOrInvalidPriceError(f"{label}: 価格に無限大が含まれています。")
    else:
        raise MissingOrInvalidPriceError(f"{label}: 価格の型が不正です ({type(raw).__name__})。")

    if val <= 0.0:
        raise MissingOrInvalidPriceError(
            f"{label}: 0 以下の価格 ({val}) が検出されました（欠損日の 0 埋めや負の価格は禁止されています）。"
        )
    return val


def load_local_price_history(
    path: str | Path,
    *,
    required_holdings: Sequence[HoldingInput] = (),
    min_common_days: int = 2,
    max_end_date_lag_days: Optional[int] = 7,
    repo_root: Optional[Path] = None,
    enforce_repo_protection: bool = True,
) -> LocalPriceHistoryBundle:
    """Load and validate daily price history (wide CSV, tidy long CSV, or JSON).

    Validates:
    - Missing quotes & zero-fill rejection (<= 0 raises MissingOrInvalidPriceError; blanks become NaN
      and are strictly dropped via common-date pre-alignment, never zero-filled).
    - Date alignment (duplicate dates, unparseable dates, insufficient common dates, and stale
      end-date lag across required symbols).
    - Currency & FX scale consistency against `required_holdings` when provided.
    """
    if min_common_days < 2:
        raise ValueError(f"min_common_days must be >= 2, got {min_common_days}")

    resolved = verify_local_data_path_safety(
        path, repo_root=repo_root, enforce_repo_protection=enforce_repo_protection
    )
    suffix = resolved.suffix.lower()

    raw_series_map: dict[str, pd.Series] = {}
    currencies_by_symbol: dict[str, str] = {}

    if suffix == ".json":
        try:
            payload = json.loads(resolved.read_text(encoding="utf-8-sig"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise LocalDataLoaderError(f"価格履歴 JSON の読込に失敗しました: {exc}") from exc

        if not isinstance(payload, Mapping):
            raise LocalDataLoaderError("価格履歴 JSON のトップレベルはオブジェクトである必要があります。")
        if str(payload.get("data_mode") or "").strip().lower() == DataMode.DEMO.value or payload.get("is_demo") is True:
            raise DemoModeMixingError("ローカル価格履歴 JSON に demo フラグは指定できません。")

        raw_curs = payload.get("currencies") or {}
        if not isinstance(raw_curs, Mapping):
            raise CurrencyUnitMismatchError("'currencies' は銘柄->通貨のオブジェクトで指定してください。")
        for sym_k, cur_v in raw_curs.items():
            sym_clean = str(sym_k).strip()
            cur_clean = str(cur_v).strip()
            if cur_clean.lower() in FORBIDDEN_SCALED_UNIT_TOKENS:
                raise CurrencyUnitMismatchError(
                    f"価格履歴 JSON ({sym_clean}): スケール付き単位 ({cur_clean!r}) は不可です。"
                )
            currencies_by_symbol[sym_clean] = CANONICAL_UNIT_TOKENS.get(
                cur_clean.lower(), cur_clean.upper()
            )

        raw_prices = payload.get("prices")
        if not isinstance(raw_prices, Mapping) or not raw_prices:
            raise MissingOrInvalidPriceError("価格履歴 JSON には非空の 'prices' オブジェクトが必要です。")

        for sym_k, date_map in raw_prices.items():
            sym = str(sym_k).strip()
            if not isinstance(date_map, Mapping) or not date_map:
                raise MissingOrInvalidPriceError(f"銘柄 {sym!r} の価格系列が空です。")
            dates_raw = list(date_map.keys())
            idx = _parse_strict_date_index(dates_raw, f"価格JSON[{sym}]")
            vals = [_parse_price_cell(v, f"価格JSON[{sym}@{d}]") for d, v in date_map.items()]
            raw_series_map[sym] = pd.Series(vals, index=idx, name=sym, dtype="float64").sort_index()

        if payload.get("usdjpy") is not None:
            fx_map = payload["usdjpy"]
            if not isinstance(fx_map, Mapping) or not fx_map:
                raise MissingFxRateError("価格履歴 JSON の 'usdjpy' が空または不正です。")
            idx_fx = _parse_strict_date_index(list(fx_map.keys()), "価格JSON[USDJPY]")
            vals_fx = [_parse_price_cell(v, f"価格JSON[USDJPY@{d}]") for d, v in fx_map.items()]
            raw_series_map["USDJPY"] = pd.Series(
                vals_fx, index=idx_fx, name="USDJPY", dtype="float64"
            ).sort_index()

    elif suffix == ".csv":
        try:
            text = resolved.read_text(encoding="utf-8-sig")
        except (OSError, UnicodeDecodeError) as exc:
            raise LocalDataLoaderError(f"価格履歴 CSV の読込に失敗しました: {exc}") from exc

        # Optional "# currency: SYM=USD, ..." header comment support for wide CSVs
        non_comment_lines: list[str] = []
        for line in text.splitlines():
            stripped = line.strip()
            if not stripped:
                continue
            if stripped.startswith("#"):
                body = stripped.lstrip("#").strip()
                if body.lower().startswith("currency:"):
                    pairs_str = body.split(":", 1)[1]
                    for pair in pairs_str.split(","):
                        if "=" in pair:
                            k_sym, v_cur = pair.split("=", 1)
                            v_clean = v_cur.strip()
                            if v_clean.lower() in FORBIDDEN_SCALED_UNIT_TOKENS:
                                raise CurrencyUnitMismatchError(
                                    f"価格CSVヘッダ ({k_sym.strip()}): スケール単位 ({v_clean!r}) は不可です。"
                                )
                            currencies_by_symbol[k_sym.strip()] = CANONICAL_UNIT_TOKENS.get(
                                v_clean.lower(), v_clean.upper()
                            )
                continue
            non_comment_lines.append(line)

        if not non_comment_lines:
            raise MissingOrInvalidPriceError("価格履歴 CSV が空です。")

        reader = csv.DictReader(non_comment_lines)
        if not reader.fieldnames:
            raise MissingOrInvalidPriceError("価格履歴 CSV にヘッダ行がありません。")

        headers = [h.strip() for h in reader.fieldnames if h is not None]
        lower_map = {h.lower(): h for h in headers}
        if "date" not in lower_map:
            raise DateAlignmentError("価格履歴 CSV には 'date' 列が必須です。")
        date_col = lower_map["date"]
        rows = [{(k.strip() if k else ""): v for k, v in r.items()} for r in reader]
        if not rows:
            raise MissingOrInvalidPriceError("価格履歴 CSV にデータ行がありません。")

        # Detect tidy long format: date, symbol, close/price [, currency]
        if "symbol" in lower_map and ("close" in lower_map or "price" in lower_map):
            sym_col = lower_map["symbol"]
            px_col = lower_map.get("close") or lower_map["price"]
            cur_col = lower_map.get("currency")
            unit_col = lower_map.get("unit")

            grouped_dates: dict[str, list[Any]] = {}
            grouped_vals: dict[str, list[float]] = {}
            for row_idx, r in enumerate(rows, start=1):
                sym = str(r.get(sym_col) or "").strip()
                if not sym:
                    raise MissingOrInvalidPriceError(f"価格CSV ({row_idx}行目): symbol が空です。")
                if unit_col and r.get(unit_col) not in (None, ""):
                    u_str = str(r[unit_col]).strip()
                    if u_str.lower() in FORBIDDEN_SCALED_UNIT_TOKENS:
                        raise CurrencyUnitMismatchError(
                            f"価格CSV ({row_idx}行目 {sym}): スケール単位 ({u_str!r}) は不可です。"
                        )
                if cur_col and r.get(cur_col) not in (None, ""):
                    c_raw = str(r[cur_col]).strip()
                    if c_raw.lower() in FORBIDDEN_SCALED_UNIT_TOKENS:
                        raise CurrencyUnitMismatchError(
                            f"価格CSV ({row_idx}行目 {sym}): スケール単位 ({c_raw!r}) は不可です。"
                        )
                    c_norm = CANONICAL_UNIT_TOKENS.get(c_raw.lower(), c_raw.upper())
                    prev_c = currencies_by_symbol.get(sym)
                    if prev_c is not None and prev_c != c_norm:
                        raise CurrencyUnitMismatchError(
                            f"価格CSV ({sym}): 同一銘柄内で異なる通貨 ({prev_c} と {c_norm}) が混在しています。"
                        )
                    currencies_by_symbol[sym] = c_norm

                grouped_dates.setdefault(sym, []).append(r.get(date_col))
                grouped_vals.setdefault(sym, []).append(
                    _parse_price_cell(r.get(px_col), f"価格CSV[{sym} 行{row_idx}]")
                )

            for sym, d_list in grouped_dates.items():
                idx = _parse_strict_date_index(d_list, f"価格CSV[{sym}]")
                raw_series_map[sym] = pd.Series(
                    grouped_vals[sym], index=idx, name=sym, dtype="float64"
                ).sort_index()
        else:
            # Wide format: date, SYM1, SYM2, USDJPY, ...
            value_cols = [h for h in headers if h != date_col]
            if not value_cols:
                raise MissingOrInvalidPriceError("価格履歴 CSV に価格列が1列もありません。")
            idx = _parse_strict_date_index([r.get(date_col) for r in rows], "価格CSV[date]")
            for col in value_cols:
                vals = [
                    _parse_price_cell(r.get(col), f"価格CSV[{col} 行{r_i}]")
                    for r_i, r in enumerate(rows, start=1)
                ]
                raw_series_map[col] = pd.Series(vals, index=idx, name=col, dtype="float64").sort_index()
    else:
        raise LocalDataLoaderError(
            f"未対応の価格履歴ファイル拡張子です ({suffix!r})。.csv または .json を使用してください。"
        )

    # Extract USD/JPY series if present under any standard alias
    usdjpy_history: Optional[pd.Series] = None
    price_series_by_symbol: dict[str, pd.Series] = {}
    for sym, s in raw_series_map.items():
        if sym.upper().startswith("DEMO-"):
            raise DemoModeMixingError(
                f"ローカル価格履歴に合成デモ銘柄コード ({sym!r}) が含まれています。合成デモと実データは混在できません。"
            )
        if sym.upper() in FX_COLUMN_ALIASES:
            if usdjpy_history is not None:
                raise LocalDataLoaderError("価格履歴に複数の USD/JPY 為替列が含まれています。1列に統一してください。")
            valid_fx = s.dropna()
            if valid_fx.empty:
                raise MissingFxRateError("USD/JPY 価格系列が全期間欠損しています。")
            for dt_k, fx_v in valid_fx.items():
                _validate_usdjpy_scale(float(fx_v), f"USDJPY@{pd.Timestamp(dt_k).strftime('%Y-%m-%d')}")
            usdjpy_history = s.rename("USDJPY")
        else:
            valid_s = s.dropna()
            if len(valid_s) < 2:
                raise MissingOrInvalidPriceError(
                    f"銘柄 {sym!r} の有効価格観測数が {len(valid_s)} 日しかありません（2日以上必要）。"
                )
            price_series_by_symbol[sym] = s

    # Validate currency & required symbols against holdings when provided
    has_us_holding = any(h.asset_class == AssetClass.US_EQUITY for h in required_holdings)
    if has_us_holding and usdjpy_history is None:
        raise MissingFxRateError(
            "米国株を保有していますが、価格履歴ファイルに USDJPY 列が含まれていません（0で補完しません）。"
        )

    target_series_for_alignment: dict[str, pd.Series] = {}
    if required_holdings:
        for h in required_holdings:
            if h.asset_class == AssetClass.JPY_CASH:
                continue
            if h.symbol not in price_series_by_symbol:
                raise MissingOrInvalidPriceError(
                    f"保有銘柄 {h.symbol!r} ({h.name}) の価格系列が価格履歴ファイルに存在しません。"
                )
            declared_cur = currencies_by_symbol.get(h.symbol)
            if declared_cur is not None and declared_cur != h.native_currency:
                raise CurrencyUnitMismatchError(
                    f"銘柄 {h.symbol!r}: 保有資産区分 ({h.asset_class.value}, {h.native_currency}) と "
                    f"価格履歴の通貨 ({declared_cur}) が一致しません。"
                )
            target_series_for_alignment[h.symbol] = price_series_by_symbol[h.symbol]
        if has_us_holding and usdjpy_history is not None:
            target_series_for_alignment["USDJPY"] = usdjpy_history
    else:
        target_series_for_alignment.update(price_series_by_symbol)
        if usdjpy_history is not None:
            target_series_for_alignment["USDJPY"] = usdjpy_history

    latest_date_by_symbol: dict[str, str] = {}
    latest_timestamps: dict[str, pd.Timestamp] = {}
    for sym, s in target_series_for_alignment.items():
        last_ts = pd.Timestamp(s.dropna().index[-1])
        latest_timestamps[sym] = last_ts
        latest_date_by_symbol[sym] = last_ts.strftime("%Y-%m-%d")

    warnings: list[str] = []
    if not target_series_for_alignment:
        # Cash-only portfolio with optional usdjpy_history
        if usdjpy_history is not None and len(usdjpy_history.dropna()) >= min_common_days:
            clean_fx = usdjpy_history.dropna()
            raw_union_days = len(clean_fx)
            common_aligned_days = len(clean_fx)
            dropped_days = 0
            start_str = pd.Timestamp(clean_fx.index[0]).strftime("%Y-%m-%d")
            end_str = pd.Timestamp(clean_fx.index[-1]).strftime("%Y-%m-%d")
        else:
            raw_union_days = 0
            common_aligned_days = 0
            dropped_days = 0
            start_str = ""
            end_str = ""
    else:
        if max_end_date_lag_days is not None and len(latest_timestamps) >= 2:
            newest_sym, newest_ts = max(latest_timestamps.items(), key=lambda kv: kv[1])
            oldest_sym, oldest_ts = min(latest_timestamps.items(), key=lambda kv: kv[1])
            lag_days = int((newest_ts - oldest_ts).days)
            if lag_days > max_end_date_lag_days:
                raise DateAlignmentError(
                    f"系列間の最終日ズレが許容上限 ({max_end_date_lag_days}暦日) を超えています: "
                    f"{newest_sym} 最終日={newest_ts.strftime('%Y-%m-%d')} vs "
                    f"{oldest_sym} 最終日={oldest_ts.strftime('%Y-%m-%d')} ({lag_days}日差)。古い価格ファイルが混在していないか確認してください。"
                )

        union_df = pd.concat(target_series_for_alignment, axis=1, join="outer").sort_index()
        raw_union_days = len(union_df)
        aligned_df = union_df.dropna(how="any")
        common_aligned_days = len(aligned_df)
        dropped_days = raw_union_days - common_aligned_days

        if common_aligned_days < min_common_days:
            raise DateAlignmentError(
                f"全系列の共通非欠損日が {common_aligned_days} 日しかなく、必要最小日数 ({min_common_days} 日) を満たしません"
                f"（全カレンダー {raw_union_days} 日中 {dropped_days} 日が欠損または日付不一致）。"
            )

        if raw_union_days > 0 and (dropped_days / raw_union_days) > 0.20:
            warnings.append(
                f"日米祝日差や欠損により全 {raw_union_days} 日中 {dropped_days} 日 ({dropped_days / raw_union_days * 100:.1f}%) が共通日アラインで除外されました。"
            )

        start_str = pd.Timestamp(aligned_df.index[0]).strftime("%Y-%m-%d")
        end_str = pd.Timestamp(aligned_df.index[-1]).strftime("%Y-%m-%d")

    return LocalPriceHistoryBundle(
        source_path=resolved,
        price_series_by_symbol=price_series_by_symbol,
        usdjpy_history=usdjpy_history,
        currencies_by_symbol=currencies_by_symbol,
        raw_union_days=raw_union_days,
        common_aligned_days=common_aligned_days,
        dropped_asymmetric_days=dropped_days,
        start_date=start_str,
        end_date=end_str,
        latest_date_by_symbol=latest_date_by_symbol,
        warnings=tuple(warnings),
    )


def load_local_portfolio_bundle(
    holdings_path: str | Path,
    prices_path: Optional[str | Path] = None,
    *,
    usdjpy_override: Optional[float] = None,
    valuation_as_of_override: Optional[str] = None,
    min_common_days: int = 2,
    max_end_date_lag_days: Optional[int] = 7,
    repo_root: Optional[Path] = None,
    enforce_repo_protection: bool = True,
) -> LocalPortfolioBundle:
    """Load local holdings and optional local price history as a cohesive `DataMode.LOCAL` bundle."""
    holdings_snap = load_local_holdings(
        holdings_path,
        usdjpy_override=usdjpy_override,
        valuation_as_of_override=valuation_as_of_override,
        repo_root=repo_root,
        enforce_repo_protection=enforce_repo_protection,
    )

    price_bundle: Optional[LocalPriceHistoryBundle] = None
    if prices_path is not None:
        price_bundle = load_local_price_history(
            prices_path,
            required_holdings=holdings_snap.holdings,
            min_common_days=min_common_days,
            max_end_date_lag_days=max_end_date_lag_days,
            repo_root=repo_root,
            enforce_repo_protection=enforce_repo_protection,
        )

    eff_usdjpy = holdings_snap.usdjpy
    warnings_list: list[str] = []
    if eff_usdjpy is None and price_bundle is not None and price_bundle.usdjpy_history is not None:
        clean_fx = price_bundle.usdjpy_history.dropna()
        eff_usdjpy = float(clean_fx.iloc[-1])
        fx_dt = pd.Timestamp(clean_fx.index[-1]).strftime("%Y-%m-%d")
        warnings_list.append(
            f"基準 USD/JPY レートが保有ファイルに未指定のため、価格履歴の最新 USD/JPY ({fx_dt}: {eff_usdjpy:.4f} 円) を使用しています。"
        )
    else:
        warnings_list.extend(holdings_snap.warnings)

    if price_bundle is not None:
        warnings_list.extend(price_bundle.warnings)

    has_us = any(h.asset_class == AssetClass.US_EQUITY for h in holdings_snap.holdings)
    if has_us and eff_usdjpy is None:
        raise MissingFxRateError(
            "米国株が含まれていますが、保有ファイルにも価格履歴にも USD/JPY レートが存在しないため円評価できません（0で補完しません）。"
        )

    eff_as_of = holdings_snap.valuation_as_of
    if not eff_as_of and price_bundle is not None and price_bundle.end_date:
        eff_as_of = f"{price_bundle.end_date}（ローカルファイル取込）"

    return LocalPortfolioBundle(
        holdings_snapshot=holdings_snap,
        price_bundle=price_bundle,
        effective_usdjpy=eff_usdjpy,
        effective_as_of=eff_as_of,
        warnings=tuple(warnings_list),
    )
