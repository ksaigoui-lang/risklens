"""Independent pure pandas/numpy implementations of daily risk metrics.

This module MUST NOT import `gs_quant`.
"""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np
import pandas as pd

from risklens.specs import (
    ExponentialVolatilitySpec,
    InputKind,
    MetricResult,
    MetricSpec,
    MissingPolicy,
    ReturnKind,
    RollingRegressionResult,
    RollingRegressionSpec,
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


def _prepare_single(series: pd.Series, spec: MetricSpec | ExponentialVolatilitySpec) -> pd.Series:
    s = _validate_series(series, "series")
    if spec.missing_policy == MissingPolicy.RAISE:
        if not np.all(np.isfinite(s.to_numpy(dtype="float64"))):
            raise ValueError("Input series contains NaN/inf while missing_policy is 'raise'")
        clean = s
    elif spec.missing_policy == MissingPolicy.DROP_PAIR_BEFORE_RETURNS:
        clean = s[np.isfinite(s.to_numpy(dtype="float64"))]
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


def _ewma_unbiased_std_array(values: np.ndarray, decay: float) -> np.ndarray:
    """Compute unbiased recursive EWMA standard deviation via Welford-style updates.

    Weights at step t >= 1 satisfy w_{t,0} = decay^t and w_{t,k} = (1 - decay) * decay^(t - k)
    for 1 <= k <= t, with sum_{k=0}^t w_{t,k} == 1.0 identically.
    Unbiased sample variance divides the weighted squared deviations S_t by (1 - sum_{k=0}^t w_{t,k}^2),
    avoiding catastrophic cancellation of E[X^2] - E[X]^2 on low-volatility series.
    """
    n = int(values.size)
    out = np.full(n, np.nan, dtype="float64")
    if n < 2:
        return out

    alpha = 1.0 - decay
    mu = float(values[0])
    s_var = 0.0
    sum_w2 = 1.0
    running_min = mu
    running_max = mu

    for t in range(1, n):
        x_t = float(values[t])
        running_min = min(running_min, x_t)
        running_max = max(running_max, x_t)
        delta = x_t - mu
        mu = decay * mu + alpha * x_t
        s_var = decay * s_var + decay * alpha * (delta * delta)
        sum_w2 = (decay * decay) * sum_w2 + (alpha * alpha)
        denom = 1.0 - sum_w2
        if running_min == running_max:
            out[t] = 0.0
        elif denom > 0.0:
            out[t] = math.sqrt(max(0.0, s_var / denom))

    return out


def compute_exponential_volatility(
    series: pd.Series, spec: ExponentialVolatilitySpec
) -> MetricResult:
    """Compute unbiased EWMA annualized volatility using pure numpy/pandas."""
    ret = _prepare_single(series, spec)
    daily_ewma_std = _ewma_unbiased_std_array(ret.to_numpy(dtype="float64"), spec.decay)

    scale = math.sqrt(spec.annualization_factor)
    if spec.volatility_unit == VolatilityUnit.PERCENT:
        scale *= 100.0
        unit = "percent"
    elif spec.volatility_unit == VolatilityUnit.DECIMAL:
        unit = "decimal"
    else:
        raise ValueError(f"Unsupported volatility_unit: {spec.volatility_unit}")

    full_series = pd.Series(
        daily_ewma_std * scale,
        index=ret.index,
        name="exponential_volatility",
        dtype="float64",
    )
    values = full_series.iloc[spec.min_periods - 1 :]
    return MetricResult(
        metric="exponential_volatility",
        engine="pandas",
        unit=unit,
        spec=spec,
        values=values,
    )


def _normalize_predictors(
    predictors: pd.Series | Sequence[pd.Series] | pd.DataFrame,
) -> list[tuple[str, pd.Series]]:
    if isinstance(predictors, pd.Series):
        name = str(predictors.name) if predictors.name not in (None, "") else "x1"
        return [(name, _validate_series(predictors, name))]
    if isinstance(predictors, pd.DataFrame):
        if predictors.empty or len(predictors.columns) == 0:
            raise ValueError("predictors DataFrame must contain at least one column")
        items: list[tuple[str, pd.Series]] = []
        seen: set[str] = set()
        for idx, col in enumerate(predictors.columns, start=1):
            base = str(col) if col not in (None, "") else f"x{idx}"
            name = base if base not in seen else f"{base}_{idx}"
            seen.add(name)
            items.append((name, _validate_series(predictors[col], name)))
        return items
    if isinstance(predictors, Sequence):
        if len(predictors) == 0:
            raise ValueError("predictors sequence must contain at least one Series")
        items = []
        seen = set()
        for idx, s in enumerate(predictors, start=1):
            raw_name = getattr(s, "name", None)
            base = str(raw_name) if raw_name not in (None, "") else f"x{idx}"
            name = base if base not in seen else f"x{idx}"
            seen.add(name)
            items.append((name, _validate_series(s, name)))
        return items
    raise TypeError(
        f"predictors must be a pandas Series, sequence of Series, or DataFrame, got {type(predictors).__name__}"
    )


def compute_rolling_linear_regression(
    predictors: pd.Series | Sequence[pd.Series] | pd.DataFrame,
    target: pd.Series,
    spec: RollingRegressionSpec,
) -> RollingRegressionResult:
    """Compute rolling multi-factor OLS regression via pure numpy SVD least squares.

    Avoids statsmodels/GS Quant pitfalls:
    1. Always prepends an explicit 1.0 intercept column when fit_intercept=True (never
       silently dropped when a predictor happens to be constant).
    2. Detects rank-deficient windows (rank < p) and emits NaN instead of arbitrary or
       index-shifted coefficients.
    3. Explicitly pre-aligns all X and y series on common finite dates before computing
       returns when input_kind == InputKind.PRICES.
    """
    pred_items = _normalize_predictors(predictors)
    sy = _validate_series(target, "target")
    k_predictors = len(pred_items)
    n_params = k_predictors + (1 if spec.fit_intercept else 0)

    if spec.window <= n_params:
        raise ValueError(
            f"Rolling regression window ({spec.window}) must strictly exceed total parameters ({n_params})"
        )

    pred_names = tuple(name for name, _ in pred_items)

    if spec.missing_policy == MissingPolicy.RAISE:
        for name, sx in pred_items:
            if not sx.index.equals(sy.index):
                raise ValueError(
                    f"Predictor '{name}' index differs from target while missing_policy is 'raise'"
                )
            if not np.all(np.isfinite(sx.to_numpy(dtype="float64"))):
                raise ValueError(
                    f"Predictor '{name}' contains NaN/inf while missing_policy is 'raise'"
                )
        if not np.all(np.isfinite(sy.to_numpy(dtype="float64"))):
            raise ValueError("Target series contains NaN/inf while missing_policy is 'raise'")
        aligned_df = pd.DataFrame({name: sx for name, sx in pred_items}, index=sy.index)
        aligned_y = sy
    elif spec.missing_policy == MissingPolicy.DROP_PAIR_BEFORE_RETURNS:
        combined = pd.concat(
            {**{name: sx for name, sx in pred_items}, "__target__": sy},
            axis=1,
            join="inner",
        )
        finite_mask = np.all(np.isfinite(combined.to_numpy(dtype="float64")), axis=1)
        clean_combined = combined.loc[finite_mask]
        aligned_df = clean_combined[list(pred_names)]
        aligned_y = clean_combined["__target__"]
    else:
        raise ValueError(f"Unsupported missing_policy: {spec.missing_policy}")

    if spec.input_kind == InputKind.PRICES:
        min_px_len = spec.window + 1
        if len(aligned_y) < min_px_len:
            raise ValueError(
                f"Not enough aligned price observations ({len(aligned_y)}) for window={spec.window}"
            )
        reg_x = pd.DataFrame(
            {
                name: compute_returns(aligned_df[name], spec.return_kind).dropna()
                for name in pred_names
            }
        )
        reg_y = compute_returns(aligned_y, spec.return_kind).dropna()
    elif spec.input_kind == InputKind.RETURNS:
        if len(aligned_y) < spec.window:
            raise ValueError(
                f"Not enough aligned observations ({len(aligned_y)}) for window={spec.window}"
            )
        reg_x = aligned_df
        reg_y = aligned_y
    else:
        raise ValueError(f"Unsupported input_kind: {spec.input_kind}")

    n_obs = len(reg_y)
    w = spec.window
    x_mat = reg_x.to_numpy(dtype="float64")
    y_vec = reg_y.to_numpy(dtype="float64")

    params_out = np.full((n_obs, n_params), np.nan, dtype="float64")
    r2_out = np.full(n_obs, np.nan, dtype="float64")
    fitted_out = np.full(n_obs, np.nan, dtype="float64")
    sde_out = np.full(n_obs, np.nan, dtype="float64")

    ones_col = np.ones((w, 1), dtype="float64") if spec.fit_intercept else None

    for end_pos in range(w - 1, n_obs):
        start_pos = end_pos - w + 1
        x_win = x_mat[start_pos : end_pos + 1]
        y_win = y_vec[start_pos : end_pos + 1]
        design = np.hstack([ones_col, x_win]) if ones_col is not None else x_win

        theta, _, rank, _ = np.linalg.lstsq(design, y_win, rcond=None)
        if int(rank) < n_params:
            continue

        params_out[end_pos, :] = theta
        fitted_out[end_pos] = float(design[-1] @ theta)
        resid = y_win - (design @ theta)
        rss = max(0.0, float(resid @ resid))
        sde_out[end_pos] = math.sqrt(rss / float(w - n_params))

        if spec.fit_intercept:
            y_const = float(np.max(y_win)) == float(np.min(y_win))
            tss = float(np.sum((y_win - np.mean(y_win)) ** 2))
            if not y_const and tss > 0.0:
                r2_out[end_pos] = 1.0 - (rss / tss)
        else:
            tss = float(y_win @ y_win)
            if tss > 0.0:
                r2_out[end_pos] = 1.0 - (rss / tss)

    slice_start = 0 if spec.include_leading_nans else (w - 1)
    out_index = reg_y.index[slice_start:]

    if spec.fit_intercept:
        intercept_series: pd.Series | None = pd.Series(
            params_out[slice_start:, 0],
            index=out_index,
            name="intercept",
            dtype="float64",
        )
        col_offset = 1
    else:
        intercept_series = None
        col_offset = 0

    coef_dict = {
        name: pd.Series(
            params_out[slice_start:, col_offset + j],
            index=out_index,
            name=name,
            dtype="float64",
        )
        for j, name in enumerate(pred_names)
    }

    return RollingRegressionResult(
        engine="pandas",
        spec=spec,
        predictor_names=pred_names,
        intercept=intercept_series,
        coefficients=coef_dict,
        r_squared=pd.Series(r2_out[slice_start:], index=out_index, name="r_squared", dtype="float64"),
        fitted_values=pd.Series(
            fitted_out[slice_start:], index=out_index, name="fitted_values", dtype="float64"
        ),
        standard_deviation_of_errors=pd.Series(
            sde_out[slice_start:],
            index=out_index,
            name="standard_deviation_of_errors",
            dtype="float64",
        ),
    )

