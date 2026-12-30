"""JPX official stock index fetcher (TOPIX from indices_stock_price3.txt).

The JPX endpoint publishes a JSON-formatted text file containing daily index
snapshots (closing/current level, previous-day point change, previous-day
percent ratio) without an embedded observation date field. This module parses
TOPIX strictly without zero-filling or estimating missing values, and records
the fetch timestamp (`fetched_at`) for freshness display.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import json
import math
from typing import Any, Callable, Optional
import urllib.request

JPX_INDICES_URL = "https://www.jpx.co.jp/market/indices/indices_stock_price3.txt"
JPX_SOURCE_ID = "jpx"
JPX_SOURCE_LABEL = "JPX公式 (indices_stock_price3.txt)"
DEFAULT_TIMEOUT_SEC = 15.0
JST = timezone(timedelta(hours=9))
USER_AGENT = "risklens/0.1 (+https://www.jpx.co.jp/)"


class JpxError(RuntimeError):
    """Base error for JPX index retrieval and parsing."""


class JpxNetworkError(JpxError):
    """Raised when communicating with the JPX endpoint fails."""


class JpxFormatError(JpxError):
    """Raised when the JPX payload structure or numeric fields are invalid."""


@dataclass(frozen=True)
class JpxTopixQuote:
    """Normalized TOPIX snapshot fetched from JPX `indices_stock_price3.txt`."""

    available: bool
    symbol: str
    market_name: Optional[str]
    last_close: Optional[float]
    change_points: Optional[float]
    change_pct: Optional[float]
    change_pct_points: Optional[float]
    fetched_at: str
    last_modified: Optional[str] = None
    source: str = JPX_SOURCE_ID
    source_label: str = JPX_SOURCE_LABEL
    status_label: Optional[str] = None
    reason_label: Optional[str] = None
    error_category: Optional[str] = None
    error_detail: Optional[str] = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "available": self.available,
            "symbol": self.symbol,
            "market_name": self.market_name,
            "last_close": self.last_close,
            "change_points": self.change_points,
            "change_pct": self.change_pct,
            "change_pct_points": self.change_pct_points,
            "fetched_at": self.fetched_at,
            "last_modified": self.last_modified,
            "source": self.source,
            "source_label": self.source_label,
            "status_label": self.status_label,
            "reason_label": self.reason_label,
            "error_category": self.error_category,
            "error_detail": self.error_detail,
        }


def _format_fetched_at(dt: Optional[datetime]) -> str:
    if dt is None:
        resolved = datetime.now(JST)
    elif dt.tzinfo is None:
        resolved = dt.replace(tzinfo=JST)
    else:
        resolved = dt.astimezone(JST)
    return resolved.isoformat(timespec="seconds")


def _parse_jpx_number(value: Any, field_name: str, *, require_positive: bool = False) -> float:
    if isinstance(value, bool) or value is None:
        raise JpxFormatError(f"JPX Topix field {field_name!r} is missing or boolean")
    if isinstance(value, (int, float)):
        num = float(value)
    elif isinstance(value, str):
        cleaned = value.strip().replace(",", "")
        if cleaned.endswith("%"):
            cleaned = cleaned[:-1].strip()
        if cleaned.startswith("+"):
            cleaned = cleaned[1:].strip()
        if not cleaned or cleaned in ("-", "--", "N/A", "null", "None"):
            raise JpxFormatError(f"JPX Topix field {field_name!r} has non-numeric placeholder: {value!r}")
        try:
            num = float(cleaned)
        except ValueError as exc:
            raise JpxFormatError(f"JPX Topix field {field_name!r} is not numeric: {value!r}") from exc
    else:
        raise JpxFormatError(f"JPX Topix field {field_name!r} has unexpected type: {type(value).__name__}")

    if not math.isfinite(num):
        raise JpxFormatError(f"JPX Topix field {field_name!r} is not finite: {value!r}")
    if require_positive and num <= 0.0:
        raise JpxFormatError(f"JPX Topix field {field_name!r} must be positive: {num!r}")
    return num


def parse_jpx_topix_text(
    raw_text: str,
    *,
    fetched_at: Optional[datetime] = None,
    last_modified: Optional[str] = None,
) -> JpxTopixQuote:
    """Parse TOPIX close and previous-day change from JPX `indices_stock_price3.txt`.

    Raises `JpxFormatError` if JSON structure or required numeric fields are invalid.
    Never returns 0 or estimated values.
    """
    if not isinstance(raw_text, str) or not raw_text.strip():
        raise JpxFormatError("JPX indices payload is empty")

    cleaned_text = raw_text.lstrip("\ufeff")
    try:
        payload = json.loads(cleaned_text)
    except json.JSONDecodeError as exc:
        raise JpxFormatError(f"JPX indices payload is not valid JSON: {exc}") from exc

    if not isinstance(payload, dict):
        raise JpxFormatError("JPX indices payload root must be a JSON object")

    main_section = payload.get("MainStockIndex")
    if not isinstance(main_section, dict):
        raise JpxFormatError("JPX indices payload missing 'MainStockIndex' object")

    topix = main_section.get("Topix")
    if not isinstance(topix, dict):
        raise JpxFormatError("JPX indices payload missing 'MainStockIndex.Topix' object")

    last_close = _parse_jpx_number(topix.get("currentPrice"), "currentPrice", require_positive=True)
    change_points = _parse_jpx_number(topix.get("previousDayComparison"), "previousDayComparison")
    ratio_points = _parse_jpx_number(topix.get("previousDayRatio"), "previousDayRatio")

    market_name_raw = topix.get("marketName")
    market_name = str(market_name_raw).strip() if isinstance(market_name_raw, str) and market_name_raw.strip() else None

    return JpxTopixQuote(
        available=True,
        symbol="TOPIX",
        market_name=market_name,
        last_close=round(last_close, 2),
        change_points=round(change_points, 2),
        change_pct=ratio_points / 100.0,
        change_pct_points=round(ratio_points, 4),
        fetched_at=_format_fetched_at(fetched_at),
        last_modified=last_modified,
        source=JPX_SOURCE_ID,
        source_label=JPX_SOURCE_LABEL,
        status_label=None,
        reason_label=None,
        error_category=None,
        error_detail=None,
    )


def _unavailable_topix(
    *,
    fetched_at: str,
    reason_label: str,
    error_category: str,
    error_detail: str,
) -> JpxTopixQuote:
    return JpxTopixQuote(
        available=False,
        symbol="TOPIX",
        market_name=None,
        last_close=None,
        change_points=None,
        change_pct=None,
        change_pct_points=None,
        fetched_at=fetched_at,
        last_modified=None,
        source=JPX_SOURCE_ID,
        source_label=JPX_SOURCE_LABEL,
        status_label="取得不可",
        reason_label=reason_label,
        error_category=error_category,
        error_detail=error_detail,
    )


def fetch_jpx_topix(
    *,
    url: str = JPX_INDICES_URL,
    timeout: float = DEFAULT_TIMEOUT_SEC,
    opener: Optional[Callable[..., Any]] = None,
    now_fn: Optional[Callable[[], datetime]] = None,
) -> JpxTopixQuote:
    """Fetch and parse TOPIX from JPX official `indices_stock_price3.txt`.

    On failure, returns `available=False`, `status_label='取得不可'`, and a
    classified `reason_label` without filling 0 or estimated values.
    """
    fetched_dt = now_fn() if now_fn is not None else datetime.now(JST)
    fetched_at_str = _format_fetched_at(fetched_dt)
    open_fn = opener if opener is not None else urllib.request.urlopen
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})

    try:
        with open_fn(request, timeout=timeout) as response:
            raw_bytes = response.read()
            headers = getattr(response, "headers", None)
            last_modified = headers.get("Last-Modified") if headers is not None else None
    except (ModuleNotFoundError, ImportError) as exc:
        return _unavailable_topix(
            fetched_at=fetched_at_str,
            reason_label="未導入",
            error_category="missing_dependency",
            error_detail=str(exc),
        )
    except Exception as exc:
        return _unavailable_topix(
            fetched_at=fetched_at_str,
            reason_label="通信失敗",
            error_category="network",
            error_detail=str(exc),
        )

    try:
        if isinstance(raw_bytes, bytes):
            raw_text = raw_bytes.decode("utf-8-sig")
        elif isinstance(raw_bytes, str):
            raw_text = raw_bytes
        else:
            raise JpxFormatError(f"unexpected response body type: {type(raw_bytes).__name__}")
        return parse_jpx_topix_text(
            raw_text,
            fetched_at=fetched_dt,
            last_modified=last_modified,
        )
    except (UnicodeDecodeError, JpxFormatError) as exc:
        return _unavailable_topix(
            fetched_at=fetched_at_str,
            reason_label="形式変更",
            error_category="format",
            error_detail=str(exc),
        )
