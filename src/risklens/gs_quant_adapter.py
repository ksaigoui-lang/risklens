"""Dedicated isolation module for all GS Quant dependencies.

Design rules:
1. Every `gs_quant` import in `src/risklens/` MUST live inside this file only.
2. If `gs_quant` is unavailable, fails to execute, or cannot faithfully satisfy
   a `MetricSpec`, raise an explicit `GsQuantError` subclass. NEVER fall back
   silently to pandas or any other implementation.
3. No GS Marquee authentication (`GsSession.use`) or network calls are made.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Sequence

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


class GsQuantError(RuntimeError):
    """Base exception for all GS Quant adapter failures."""


class GsQuantUnavailableError(GsQuantError):
    """Raised when `gs_quant` cannot be imported in the active environment."""


class GsQuantUnsupportedSpecError(GsQuantError):
    """Raised when a MetricSpec cannot be faithfully mapped to gs-quant==1.6.35."""


class GsQuantExecutionError(GsQuantError):
    """Raised when a GS Quant call raises an unexpected runtime error."""


@dataclass(frozen=True)
class _GsQuantHandles:
    version: str
    session_cls: Any
    econometrics: Any
    Window: Any
    Returns: Any
    SeriesType: Any
    statistics: Any = None
    technicals: Any = None


def _load_gs_quant() -> _GsQuantHandles:
    """Import GS Quant strictly inside this adapter; never fall back on failure."""
    try:
        import gs_quant
        from gs_quant.session import GsSession
        from gs_quant.timeseries import econometrics, statistics, technicals
        from gs_quant.timeseries.helper import Returns, SeriesType, Window
    except Exception as exc:
        raise GsQuantUnavailableError(
            "gs_quant is not importable in the active Python environment. "
            "Refusing to fall back silently to another implementation."
        ) from exc

    return _GsQuantHandles(
        version=str(getattr(gs_quant, "__version__", "unknown")),
        session_cls=GsSession,
        econometrics=econometrics,
        Window=Window,
        Returns=Returns,
        SeriesType=SeriesType,
        statistics=statistics,
        technicals=technicals,
    )


def get_gs_quant_version() -> str:
    """Return the installed gs_quant version or raise GsQuantUnavailableError."""
    return _load_gs_quant().version


def assert_no_active_gs_session() -> None:
    """Verify that GsSession is NOT initialized (no GS credentials active)."""
    handles = _load_gs_quant()
    if getattr(handles.session_cls, "current_is_set", False):
        raise GsQuantExecutionError(
            "GsSession is unexpectedly initialized during offline calculation"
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


def _prepare_single_input(series: pd.Series, spec: MetricSpec) -> pd.Series:
    s = _validate_series(series, "series")
    if spec.missing_policy == MissingPolicy.RAISE:
        if s.isna().any():
            raise ValueError("Input series contains NaN while missing_policy is 'raise'")
        clean = s
    elif spec.missing_policy == MissingPolicy.DROP_PAIR_BEFORE_RETURNS:
        clean = s.dropna()
    else:
        raise ValueError(f"Unsupported missing_policy: {spec.missing_policy}")

    required_len = (
        spec.min_periods + 1 if spec.input_kind == InputKind.PRICES else spec.min_periods
    )
    if len(clean) < required_len:
        raise ValueError(
            f"Not enough observations ({len(clean)}) for input_kind={spec.input_kind.value}, "
            f"min_periods={spec.min_periods}"
        )
    return clean


def _prepare_pair_input(
    x: pd.Series, y: pd.Series, spec: MetricSpec
) -> tuple[pd.Series, pd.Series]:
    sx = _validate_series(x, "x")
    sy = _validate_series(y, "y")

    if spec.missing_policy == MissingPolicy.RAISE:
        if not sx.index.equals(sy.index):
            raise ValueError("Input series indexes differ while missing_policy is 'raise'")
        if sx.isna().any() or sy.isna().any():
            raise ValueError("Input series contain NaN while missing_policy is 'raise'")
        cx, cy = sx, sy
    elif spec.missing_policy == MissingPolicy.DROP_PAIR_BEFORE_RETURNS:
        # Explicitly align on common non-NaN dates BEFORE invoking gs-quant==1.6.35.
        # In 1.6.35, raw unaligned NaNs cause beta() to compute cov() and var()
        # over mismatched date sets and returns() over mismatched holding periods.
        paired = pd.concat({"x": sx, "y": sy}, axis=1, join="inner").dropna()
        cx, cy = paired["x"], paired["y"]
    else:
        raise ValueError(f"Unsupported missing_policy: {spec.missing_policy}")

    required_len = (
        spec.min_periods + 1 if spec.input_kind == InputKind.PRICES else spec.min_periods
    )
    if len(cx) < required_len:
        raise ValueError(
            f"Not enough paired observations ({len(cx)}) for input_kind={spec.input_kind.value}, "
            f"min_periods={spec.min_periods}"
        )
    return cx, cy


def _map_return_kind(handles: _GsQuantHandles, return_kind: ReturnKind) -> Any:
    if return_kind == ReturnKind.SIMPLE:
        return handles.Returns.SIMPLE
    if return_kind == ReturnKind.LOG:
        return handles.Returns.LOGARITHMIC
    raise GsQuantUnsupportedSpecError(f"Unsupported return_kind: {return_kind}")


def compute_volatility(series: pd.Series, spec: MetricSpec) -> MetricResult:
    """Compute rolling annualized volatility via `gs_quant.timeseries.econometrics.volatility`."""
    handles = _load_gs_quant()
    if not spec.assume_zero_mean and spec.ddof != 1:
        raise GsQuantUnsupportedSpecError(
            "gs_quant volatility with assume_zero_mean=False only supports ddof=1"
        )

    clean = _prepare_single_input(series, spec)
    if spec.input_kind == InputKind.PRICES:
        gs_returns_type = _map_return_kind(handles, spec.return_kind)
        ramp = spec.min_periods
    elif spec.input_kind == InputKind.RETURNS:
        gs_returns_type = None
        ramp = spec.min_periods - 1
    else:
        raise GsQuantUnsupportedSpecError(f"Unsupported input_kind: {spec.input_kind}")

    try:
        raw_percent = handles.econometrics.volatility(
            clean,
            w=handles.Window(spec.window, ramp),
            returns_type=gs_returns_type,
            annualization_factor=spec.annualization_factor,
            assume_zero_mean=spec.assume_zero_mean,
        )
    except Exception as exc:
        raise GsQuantExecutionError(f"gs_quant volatility execution failed: {exc}") from exc

    if spec.volatility_unit == VolatilityUnit.PERCENT:
        values = raw_percent.astype("float64")
        unit = "percent"
    elif spec.volatility_unit == VolatilityUnit.DECIMAL:
        values = (raw_percent / 100.0).astype("float64")
        unit = "decimal"
    else:
        raise GsQuantUnsupportedSpecError(f"Unsupported volatility_unit: {spec.volatility_unit}")

    values.name = "volatility"
    return MetricResult(
        metric="volatility",
        engine="gs_quant",
        unit=unit,
        spec=spec,
        values=values,
    )


def compute_correlation(x: pd.Series, y: pd.Series, spec: MetricSpec) -> MetricResult:
    """Compute rolling correlation via `gs_quant.timeseries.econometrics.correlation`."""
    handles = _load_gs_quant()
    if not spec.assume_zero_mean and spec.ddof != 1:
        raise GsQuantUnsupportedSpecError(
            "gs_quant correlation with assume_zero_mean=False only supports sample Pearson (ddof=1)"
        )

    cx, cy = _prepare_pair_input(x, y, spec)
    if spec.input_kind == InputKind.PRICES:
        gs_series_type = handles.SeriesType.PRICES
        gs_returns_type = _map_return_kind(handles, spec.return_kind)
        ramp = spec.min_periods
    elif spec.input_kind == InputKind.RETURNS:
        gs_series_type = handles.SeriesType.RETURNS
        gs_returns_type = handles.Returns.SIMPLE  # unused by gs_quant when type_=RETURNS
        ramp = spec.min_periods - 1
    else:
        raise GsQuantUnsupportedSpecError(f"Unsupported input_kind: {spec.input_kind}")

    try:
        if spec.assume_zero_mean:
            # In gs-quant==1.6.35, correlation(..., assume_zero_mean=True) passes `w`
            # (including ramp `w.r`) into both inner mean()/volatility() AND outer apply_ramp(),
            # causing an off-by-one leading NaN when type_=PRICES and w.r > 0.
            # Passing Window(spec.window, 0) into gs_quant and applying the single ramp slice
            # here avoids the double-ramp bug while still executing gs_quant's math.
            raw = handles.econometrics.correlation(
                cx,
                cy,
                w=handles.Window(spec.window, 0),
                type_=gs_series_type,
                returns_type=gs_returns_type,
                assume_zero_mean=True,
            )
            values = raw.iloc[ramp:].astype("float64")
        else:
            raw = handles.econometrics.correlation(
                cx,
                cy,
                w=handles.Window(spec.window, ramp),
                type_=gs_series_type,
                returns_type=gs_returns_type,
                assume_zero_mean=False,
            )
            values = raw.astype("float64")
    except Exception as exc:
        raise GsQuantExecutionError(f"gs_quant correlation execution failed: {exc}") from exc

    values.name = "correlation"
    return MetricResult(
        metric="correlation",
        engine="gs_quant",
        unit="ratio",
        spec=spec,
        values=values,
    )


def compute_beta(
    asset: pd.Series, benchmark: pd.Series, spec: MetricSpec
) -> MetricResult:
    """Compute rolling beta via `gs_quant.timeseries.econometrics.beta`."""
    handles = _load_gs_quant()
    if spec.assume_zero_mean:
        raise GsQuantUnsupportedSpecError(
            "gs_quant beta does not support assume_zero_mean=True"
        )
    if spec.ddof != 1:
        raise GsQuantUnsupportedSpecError("gs_quant beta only supports ddof=1")
    if spec.min_periods < 4:
        raise GsQuantUnsupportedSpecError(
            "gs_quant beta unconditionally blanks the first 3 return points (result[0:3] = np.nan), "
            "so min_periods < 4 cannot match standard rolling beta."
        )

    ca, cb = _prepare_pair_input(asset, benchmark, spec)

    try:
        if spec.input_kind == InputKind.PRICES and spec.return_kind == ReturnKind.SIMPLE:
            raw = handles.econometrics.beta(
                ca,
                cb,
                w=handles.Window(spec.window, spec.min_periods),
                prices=True,
            )
        elif spec.input_kind == InputKind.PRICES and spec.return_kind == ReturnKind.LOG:
            # gs_quant beta(..., prices=True) always uses simple returns; compute log returns
            # via gs_quant's own returns() helper and pass prices=False.
            ra = handles.econometrics.returns(ca, type=handles.Returns.LOGARITHMIC).dropna()
            rb = handles.econometrics.returns(cb, type=handles.Returns.LOGARITHMIC).dropna()
            raw = handles.econometrics.beta(
                ra,
                rb,
                w=handles.Window(spec.window, spec.min_periods - 1),
                prices=False,
            )
        elif spec.input_kind == InputKind.RETURNS:
            raw = handles.econometrics.beta(
                ca,
                cb,
                w=handles.Window(spec.window, spec.min_periods - 1),
                prices=False,
            )
        else:
            raise GsQuantUnsupportedSpecError(
                f"Unsupported combination: input_kind={spec.input_kind}, return_kind={spec.return_kind}"
            )
    except GsQuantError:
        raise
    except Exception as exc:
        raise GsQuantExecutionError(f"gs_quant beta execution failed: {exc}") from exc

    values = raw.astype("float64")
    values.name = "beta"
    return MetricResult(
        metric="beta",
        engine="gs_quant",
        unit="ratio",
        spec=spec,
        values=values,
    )


def compute_exponential_volatility(
    series: pd.Series, spec: ExponentialVolatilitySpec
) -> MetricResult:
    """Compute EWMA annualized volatility via `gs_quant` (`exponential_volatility` / `exponential_std`)."""
    handles = _load_gs_quant()
    if handles.technicals is None or handles.statistics is None:
        raise GsQuantUnavailableError("gs_quant technicals/statistics modules are unavailable")
    if not (0.0 < spec.decay < 1.0):
        raise GsQuantUnsupportedSpecError(
            f"gs_quant unbiased exponential volatility requires 0 < decay < 1, got {spec.decay}"
        )

    s = _validate_series(series, "series")
    if spec.missing_policy == MissingPolicy.RAISE:
        if not np.all(np.isfinite(s.to_numpy(dtype="float64"))):
            raise ValueError("Input series contains NaN/inf while missing_policy is 'raise'")
        clean = s
    elif spec.missing_policy == MissingPolicy.DROP_PAIR_BEFORE_RETURNS:
        clean = s[np.isfinite(s.to_numpy(dtype="float64"))]
    else:
        raise GsQuantUnsupportedSpecError(f"Unsupported missing_policy: {spec.missing_policy}")

    required_len = (
        spec.min_periods + 1 if spec.input_kind == InputKind.PRICES else spec.min_periods
    )
    if len(clean) < required_len:
        raise ValueError(
            f"Not enough observations ({len(clean)}) for input_kind={spec.input_kind.value}, "
            f"min_periods={spec.min_periods}"
        )

    # Check whether index spacing allows direct `technicals.exponential_volatility` (which hardcodes
    # `annualize()` -> `_get_annualization_factor()` requiring avg calendar spacing < 2.1 days -> 252).
    can_use_direct_exp_vol = False
    if (
        spec.input_kind == InputKind.PRICES
        and spec.return_kind == ReturnKind.SIMPLE
        and spec.annualization_factor == 252
        and len(clean) >= 2
    ):
        try:
            idx_ts = pd.DatetimeIndex(clean.index)
            avg_days = float(np.mean((idx_ts[1:] - idx_ts[:-1]).days))
            can_use_direct_exp_vol = 0.0 < avg_days < 2.1
        except Exception:
            can_use_direct_exp_vol = False

    try:
        if can_use_direct_exp_vol:
            raw_pct = handles.technicals.exponential_volatility(clean, beta=spec.decay)
            raw_pct = raw_pct.iloc[spec.min_periods :].astype("float64")
        else:
            if spec.input_kind == InputKind.PRICES:
                gs_ret_type = _map_return_kind(handles, spec.return_kind)
                ret = handles.econometrics.returns(clean, type=gs_ret_type).dropna()
            elif spec.input_kind == InputKind.RETURNS:
                ret = clean
            else:
                raise GsQuantUnsupportedSpecError(f"Unsupported input_kind: {spec.input_kind}")
            ewma_std = handles.statistics.exponential_std(ret, beta=spec.decay)
            raw_pct = (
                ewma_std.iloc[spec.min_periods - 1 :]
                * math.sqrt(spec.annualization_factor)
                * 100.0
            ).astype("float64")
    except GsQuantError:
        raise
    except Exception as exc:
        raise GsQuantExecutionError(
            f"gs_quant exponential_volatility execution failed: {exc}"
        ) from exc

    if spec.volatility_unit == VolatilityUnit.PERCENT:
        values = raw_pct
        unit = "percent"
    elif spec.volatility_unit == VolatilityUnit.DECIMAL:
        values = (raw_pct / 100.0).astype("float64")
        unit = "decimal"
    else:
        raise GsQuantUnsupportedSpecError(f"Unsupported volatility_unit: {spec.volatility_unit}")

    values.name = "exponential_volatility"
    return MetricResult(
        metric="exponential_volatility",
        engine="gs_quant",
        unit=unit,
        spec=spec,
        values=values,
    )


def _normalize_adapter_predictors(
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
    """Compute rolling OLS regression via `gs_quant.timeseries.statistics.RollingLinearRegression`."""
    handles = _load_gs_quant()
    if handles.statistics is None:
        raise GsQuantUnavailableError("gs_quant statistics module is unavailable")

    pred_items = _normalize_adapter_predictors(predictors)
    sy = _validate_series(target, "target")
    k_predictors = len(pred_items)
    n_params = k_predictors + (1 if spec.fit_intercept else 0)

    if spec.window <= n_params:
        raise GsQuantUnsupportedSpecError(
            f"gs_quant RollingLinearRegression requires window ({spec.window}) > parameters ({n_params})"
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
        raise GsQuantUnsupportedSpecError(f"Unsupported missing_policy: {spec.missing_policy}")

    try:
        if spec.input_kind == InputKind.PRICES:
            if len(aligned_y) < spec.window + 1:
                raise ValueError(
                    f"Not enough aligned price observations ({len(aligned_y)}) for window={spec.window}"
                )
            gs_ret_type = _map_return_kind(handles, spec.return_kind)
            reg_x_list = [
                handles.econometrics.returns(aligned_df[name], type=gs_ret_type).dropna()
                for name in pred_names
            ]
            reg_y = handles.econometrics.returns(aligned_y, type=gs_ret_type).dropna()
        elif spec.input_kind == InputKind.RETURNS:
            if len(aligned_y) < spec.window:
                raise ValueError(
                    f"Not enough aligned observations ({len(aligned_y)}) for window={spec.window}"
                )
            reg_x_list = [aligned_df[name] for name in pred_names]
            reg_y = aligned_y
        else:
            raise GsQuantUnsupportedSpecError(f"Unsupported input_kind: {spec.input_kind}")

        # Guard against GS Quant's sm.add_constant(..., has_constant='skip') bug:
        # if fit_intercept=True and any predictor is constant across the sample, GS Quant
        # silently omits the 1.0 intercept column and shifts predictor column indices by -1!
        if spec.fit_intercept:
            for name, s_col in zip(pred_names, reg_x_list):
                arr = s_col.to_numpy(dtype="float64")
                if arr.size > 0 and float(np.max(arr)) == float(np.min(arr)):
                    raise GsQuantUnsupportedSpecError(
                        f"Predictor '{name}' is constant while fit_intercept=True; "
                        "gs_quant RollingLinearRegression uses sm.add_constant(has_constant='skip') "
                        "which silently drops the intercept and shifts coefficient indices."
                    )

        x_arg: Any = reg_x_list[0] if len(reg_x_list) == 1 else reg_x_list
        rlr = handles.statistics.RollingLinearRegression(
            x_arg,
            reg_y,
            w=spec.window,
            fit_intercept=spec.fit_intercept,
        )

        slice_start = 0 if spec.include_leading_nans else (spec.window - 1)
        if spec.fit_intercept:
            intercept_series: pd.Series | None = (
                rlr.coefficient(0).iloc[slice_start:].astype("float64").rename("intercept")
            )
        else:
            intercept_series = None

        coef_dict = {
            name: rlr.coefficient(idx).iloc[slice_start:].astype("float64").rename(name)
            for idx, name in enumerate(pred_names, start=1)
        }
        r2_series = rlr.r_squared().iloc[slice_start:].astype("float64").rename("r_squared")
        fitted_series = (
            rlr.fitted_values().iloc[slice_start:].astype("float64").rename("fitted_values")
        )
        sde_series = (
            rlr.standard_deviation_of_errors()
            .iloc[slice_start:]
            .astype("float64")
            .rename("standard_deviation_of_errors")
        )
    except GsQuantError:
        raise
    except Exception as exc:
        raise GsQuantExecutionError(
            f"gs_quant RollingLinearRegression execution failed: {exc}"
        ) from exc

    return RollingRegressionResult(
        engine="gs_quant",
        spec=spec,
        predictor_names=pred_names,
        intercept=intercept_series,
        coefficients=coef_dict,
        r_squared=r2_series,
        fitted_values=fitted_series,
        standard_deviation_of_errors=sde_series,
    )


def compute_raw_unaligned_beta_for_diagnostic(
    asset: pd.Series, benchmark: pd.Series, window: int = 20
) -> pd.Series:
    """Invoke gs_quant beta directly without pre-alignment (diagnostic use only).

    Used exclusively by verification tests/scripts to quantify the known
    gs-quant==1.6.35 asymmetric-NaN discrepancy that was fixed in master.
    """
    handles = _load_gs_quant()
    try:
        raw = handles.econometrics.beta(
            asset,
            benchmark,
            w=handles.Window(window, window),
            prices=True,
        )
    except Exception as exc:
        raise GsQuantExecutionError(f"gs_quant diagnostic beta failed: {exc}") from exc
    return raw.astype("float64")


def compute_raw_zero_mean_correlation_for_diagnostic(
    x: pd.Series, y: pd.Series, window: int = 20
) -> pd.Series:
    """Invoke gs_quant correlation(..., assume_zero_mean=True) directly with ramp=window (diagnostic only)."""
    handles = _load_gs_quant()
    try:
        raw = handles.econometrics.correlation(
            x,
            y,
            w=handles.Window(window, window),
            type_=handles.SeriesType.PRICES,
            returns_type=handles.Returns.SIMPLE,
            assume_zero_mean=True,
        )
    except Exception as exc:
        raise GsQuantExecutionError(f"gs_quant diagnostic correlation failed: {exc}") from exc
    return raw.astype("float64")


def compute_raw_exponential_volatility_for_diagnostic(
    prices: pd.Series, beta: float = 0.75
) -> pd.Series:
    """Invoke gs_quant technicals.exponential_volatility directly (diagnostic use only)."""
    handles = _load_gs_quant()
    if handles.technicals is None:
        raise GsQuantUnavailableError("gs_quant technicals module is unavailable")
    try:
        raw = handles.technicals.exponential_volatility(prices, beta=beta)
    except Exception as exc:
        raise GsQuantExecutionError(
            f"gs_quant diagnostic exponential_volatility failed: {exc}"
        ) from exc
    return raw.astype("float64")


def compute_raw_rolling_regression_for_diagnostic(
    predictors: pd.Series | list[pd.Series],
    target: pd.Series,
    window: int,
    fit_intercept: bool = True,
) -> Any:
    """Invoke gs_quant RollingLinearRegression directly without constant-column guard (diagnostic only)."""
    handles = _load_gs_quant()
    if handles.statistics is None:
        raise GsQuantUnavailableError("gs_quant statistics module is unavailable")
    try:
        return handles.statistics.RollingLinearRegression(
            predictors, target, w=window, fit_intercept=fit_intercept
        )
    except Exception as exc:
        raise GsQuantExecutionError(
            f"gs_quant diagnostic RollingLinearRegression failed: {exc}"
        ) from exc


def compute_raw_max_drawdown_for_diagnostic(
    prices: pd.Series, window: int = 20
) -> pd.Series:
    """Invoke gs_quant econometrics.max_drawdown directly (diagnostic use only)."""
    handles = _load_gs_quant()
    try:
        raw = handles.econometrics.max_drawdown(
            prices,
            w=handles.Window(window, window - 1),
        )
    except Exception as exc:
        raise GsQuantExecutionError(
            f"gs_quant diagnostic max_drawdown failed: {exc}"
        ) from exc
    return raw.astype("float64")


def probe_auth_required_sharpe_ratio(prices: pd.Series, window: int = 20) -> pd.Series:
    """Invoke gs_quant sharpe_ratio with RiskFreeRateCurrency.USD to verify auth failure offline."""
    handles = _load_gs_quant()
    return handles.econometrics.sharpe_ratio(
        prices,
        handles.econometrics.RiskFreeRateCurrency.USD,
        w=window,
    )


