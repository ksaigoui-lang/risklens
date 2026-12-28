"""Keyless FRED daily observations.

DGS10 / DGS3MO are annual percent rates, DEXJPUS is JPY/USD
(New York noon buying rate, not the Yahoo close). Never fill holidays.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from typing import Callable
from urllib.request import urlopen

import numpy as np
import pandas as pd

from risklens.prices import PriceError

SUPPORTED_FRED_CODES = ("DEXJPUS", "DGS10", "DGS3MO")
DEFAULT_RF_CODE = "DGS3MO"


@dataclass(frozen=True)
class RiskFreeRateSnapshot:
    """Latest risk-free short-term interest rate with explicit fallback state."""

    code: str
    rate_decimal: float
    rate_percent: float
    observation_date: str | None
    source_label: str
    is_fallback: bool
    fallback_reason: str | None = None

    def to_dict(self) -> dict:
        return {
            "code": self.code,
            "rate_decimal": self.rate_decimal,
            "rate_percent": self.rate_percent,
            "observation_date": self.observation_date,
            "source_label": self.source_label,
            "is_fallback": self.is_fallback,
            "fallback_reason": self.fallback_reason,
        }


def fred_series(code: str, start: str, end: str) -> pd.Series:
    """Fetch one supported series for ISO dates [start, end)."""
    if code not in SUPPORTED_FRED_CODES or date.fromisoformat(start) >= date.fromisoformat(end):
        raise PriceError(
            f"expected one of {SUPPORTED_FRED_CODES} and start < end"
        )
    url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={code}"
    try:
        with urlopen(url, timeout=20) as response:
            frame = pd.read_csv(response, na_values=["."], keep_default_na=False,
                                na_filter=True, dtype=str)
        if list(frame) != ["observation_date", code]:
            raise ValueError("unexpected FRED columns")
        frame.index = pd.to_datetime(frame.observation_date, format="%Y-%m-%d")
        if frame.index.hasnans or frame.index.has_duplicates:
            raise ValueError("invalid FRED dates")
        values = pd.to_numeric(frame[code].replace("", np.nan)).sort_index()
        values = values[(values.index >= start) & (values.index < end)]
        valid = values.dropna()
        if valid.empty or not np.isfinite(valid).all() or (code == "DEXJPUS" and (valid <= 0).any()):
            raise ValueError("invalid or absent observations")
        return values
    except Exception as exc:
        raise PriceError(f"FRED {code}: {exc}") from exc


def compute_sharpe_ratio(
    annual_return: float,
    annual_volatility: float,
    risk_free_rate: float = 0.0,
) -> float | None:
    """Compute annualized Sharpe ratio `(R_p - R_f) / sigma_p` (None if volatility is zero)."""
    if not (np.isfinite(annual_return) and np.isfinite(annual_volatility) and np.isfinite(risk_free_rate)):
        return None
    if annual_volatility <= 1e-12:
        return None
    return float((annual_return - risk_free_rate) / annual_volatility)


def latest_risk_free_rate(
    code: str = DEFAULT_RF_CODE,
    *,
    start: str | None = None,
    end: str | None = None,
    fetcher: Callable[[str, str, str], pd.Series] | None = None,
) -> RiskFreeRateSnapshot:
    """Fetch the latest FRED short-term Treasury rate, falling back cleanly to 0% on failure."""
    if start is None or end is None:
        today_us = datetime.now(timezone(timedelta(hours=-5))).date()
        req_end = end or (today_us + timedelta(days=1)).isoformat()
        req_start = start or (today_us - timedelta(days=45)).isoformat()
    else:
        req_start, req_end = start, end

    fetch_fn = fetcher if fetcher is not None else fred_series
    try:
        series = fetch_fn(code, req_start, req_end)
        valid = series.dropna()
        if valid.empty:
            raise PriceError(f"FRED {code}: no valid non-null observations in [{req_start}, {req_end})")
        last_ts = valid.index[-1]
        pct = float(valid.iloc[-1])
        if not np.isfinite(pct):
            raise PriceError(f"FRED {code}: non-finite latest rate {pct!r}")
        obs_date = last_ts.strftime("%Y-%m-%d") if hasattr(last_ts, "strftime") else str(last_ts)
        return RiskFreeRateSnapshot(
            code=code,
            rate_decimal=pct / 100.0,
            rate_percent=pct,
            observation_date=obs_date,
            source_label=f"FRED {code}（米国3ヶ月国債利回り・{obs_date} 時点 {pct:.2f}%）",
            is_fallback=False,
            fallback_reason=None,
        )
    except Exception as exc:
        return RiskFreeRateSnapshot(
            code=code,
            rate_decimal=0.0,
            rate_percent=0.0,
            observation_date=None,
            source_label=f"無リスク金利 0.00%（FRED {code} 取得失敗のためフォールバック）",
            is_fallback=True,
            fallback_reason=str(exc),
        )
