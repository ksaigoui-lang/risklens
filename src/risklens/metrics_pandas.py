"""Independent pure pandas/numpy implementations of daily risk metrics.

This module MUST NOT import `gs_quant`.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from risklens.specs import (
    InputKind,
    MetricResult,
    MetricSpec,
    MissingPolicy,
    ReturnKind,
    VolatilityUnit,
)


def _validate_series(series: pd.Series, name: str) -> pd.Series:
    if not isinstance(series, pd.Series):
        raise TypeError(f"{name} must be a pandas Series, got {type(series).__name__}")
    if series.empty:
        raise ValueError(f"{name} must not be empty")
    if not series.index.is_monotonic_increasing:
        raise ValueError(f"{name} index must be monotonic increasing")
    if series.index.has_duplicates:
        raise ValueError(f"{name} index must not contain duplicates")
    return series.astype("float64")


def compute_returns(prices: pd.Series, return_kind: ReturnKind) -> pd.Series:
    """Compute 1-period daily simple or logarithmic returns from a price series."""
    px = _validate_series(prices, "prices")
    if return_kind == ReturnKind.SIMPLE:
        return px / px.shift(1) - 1.0
    if return_kind == ReturnKind.LOG:
        if (px.dropna() <= 0.0).any():
            raise ValueError("Logarithmic returns require strictly positive prices")
        return np.log(px / px.shift(1))
    raise ValueError(f"Unsupported return_kind: {return_kind}")


def _prepare_single(series: pd.Series, spec: MetricSpec) -> pd.Series:
    s = _validate_series(series, "series")
    if spec.missing_policy == MissingPolicy.RAISE:
        if s.isna().any():
            raise ValueError("Input series contains NaN while missing_policy is 'raise'")
        clean = s
    elif spec.missing_policy == MissingPolicy.DROP_PAIR_BEFORE_RETURNS:
        clean = s.dropna()
    else:
        raise ValueError(f"Unsupported missing_policy: {spec.missing_policy}")

    if spec.input_kind == InputKind.PRICES:
        ret = compute_returns(clean, spec.return_kind).dropna()
    elif spec.input_kind == InputKind.RETURNS:
        ret = clean
    else:
        raise ValueError(f"Unsupported input_kind: {spec.input_kind}")

    if len(ret) < spec.min_periods:
        raise ValueError(
            f"Not enough return observations ({len(ret)}) for min_periods={spec.min_periods}"
        )
    return ret


def _prepare_pair(x: pd.Series, y: pd.Series, spec: MetricSpec) -> tuple[pd.Series, pd.Series]:
    sx = _validate_series(x, "x")
    sy = _validate_series(y, "y")

    if spec.missing_policy == MissingPolicy.RAISE:
        if not sx.index.equals(sy.index):
            raise ValueError("Input series indexes differ while missing_policy is 'raise'")
        if sx.isna().any() or sy.isna().any():
            raise ValueError("Input series contain NaN while missing_policy is 'raise'")
        cx, cy = sx, sy
    elif spec.missing_policy == MissingPolicy.DROP_PAIR_BEFORE_RETURNS:
        paired = pd.concat({"x": sx, "y": sy}, axis=1, join="inner").dropna()
        cx, cy = paired["x"], paired["y"]
    else:
        raise ValueError(f"Unsupported missing_policy: {spec.missing_policy}")

    if spec.input_kind == InputKind.PRICES:
        rx = compute_returns(cx, spec.return_kind).dropna()
        ry = compute_returns(cy, spec.return_kind).dropna()
    elif spec.input_kind == InputKind.RETURNS:
        rx, ry = cx, cy
    else:
        raise ValueError(f"Unsupported input_kind: {spec.input_kind}")

    if len(rx) < spec.min_periods:
        raise ValueError(
            f"Not enough paired return observations ({len(rx)}) for min_periods={spec.min_periods}"
        )
    return rx, ry


def compute_volatility(series: pd.Series, spec: MetricSpec) -> MetricResult:
    """Compute rolling annualized volatility using pure pandas/numpy."""
    ret = _prepare_single(series, spec)

    if spec.assume_zero_mean:
        # RMS formula with population denominator N: sqrt((1/N) * sum(r_i^2))
        daily_vol = np.sqrt(
            (ret**2).rolling(spec.window, min_periods=spec.min_periods).mean()
        )
    else:
        daily_vol = ret.rolling(spec.window, min_periods=spec.min_periods).std(
            ddof=spec.ddof
        )

    scale = math.sqrt(spec.annualization_factor)
    if spec.volatility_unit == VolatilityUnit.PERCENT:
        scale *= 100.0
        unit = "percent"
    elif spec.volatility_unit == VolatilityUnit.DECIMAL:
        unit = "decimal"
    else:
        raise ValueError(f"Unsupported volatility_unit: {spec.volatility_unit}")

    values = (daily_vol * scale).iloc[spec.min_periods - 1 :]
    values.name = "volatility"
    return MetricResult(
        metric="volatility",
        engine="pandas",
        unit=unit,
        spec=spec,
        values=values,
    )


def compute_correlation(x: pd.Series, y: pd.Series, spec: MetricSpec) -> MetricResult:
    """Compute rolling correlation using pure pandas/numpy."""
    rx, ry = _prepare_pair(x, y, spec)

    if spec.assume_zero_mean:
        num = (rx * ry).rolling(spec.window, min_periods=spec.min_periods).mean()
        den_x = (rx**2).rolling(spec.window, min_periods=spec.min_periods).mean()
        den_y = (ry**2).rolling(spec.window, min_periods=spec.min_periods).mean()
        denom = np.sqrt(den_x * den_y)
        corr = (num / denom).where(denom > 0.0)
    else:
        corr = rx.rolling(spec.window, min_periods=spec.min_periods).corr(ry)
        rx_const = (
            rx.rolling(spec.window, min_periods=spec.min_periods).max()
            == rx.rolling(spec.window, min_periods=spec.min_periods).min()
        )
        ry_const = (
            ry.rolling(spec.window, min_periods=spec.min_periods).max()
            == ry.rolling(spec.window, min_periods=spec.min_periods).min()
        )
        corr = corr.where(~(rx_const | ry_const))

    values = corr.iloc[spec.min_periods - 1 :]
    values.name = "correlation"
    return MetricResult(
        metric="correlation",
        engine="pandas",
        unit="ratio",
        spec=spec,
        values=values,
    )


def compute_beta(
    asset: pd.Series, benchmark: pd.Series, spec: MetricSpec
) -> MetricResult:
    """Compute rolling beta = Cov(R_asset, R_bench) / Var(R_bench) using pure pandas/numpy."""
    if spec.assume_zero_mean:
        raise ValueError("compute_beta does not support assume_zero_mean=True")

    ra, rb = _prepare_pair(asset, benchmark, spec)

    rolling_cov = ra.rolling(spec.window, min_periods=spec.min_periods).cov(
        rb, ddof=spec.ddof
    )
    rolling_var = rb.rolling(spec.window, min_periods=spec.min_periods).var(
        ddof=spec.ddof
    )
    rb_const = (
        rb.rolling(spec.window, min_periods=spec.min_periods).max()
        == rb.rolling(spec.window, min_periods=spec.min_periods).min()
    )
    beta_series = (rolling_cov / rolling_var).where((rolling_var > 0.0) & (~rb_const))

    values = beta_series.iloc[spec.min_periods - 1 :]
    values.name = "beta"
    return MetricResult(
        metric="beta",
        engine="pandas",
        unit="ratio",
        spec=spec,
        values=values,
    )
