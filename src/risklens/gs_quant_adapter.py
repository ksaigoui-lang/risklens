"""Dedicated isolation module for all GS Quant dependencies.

Design rules:
1. Every `gs_quant` import in `src/risklens/` MUST live inside this file only.
2. If `gs_quant` is unavailable, fails to execute, or cannot faithfully satisfy
   a `MetricSpec`, raise an explicit `GsQuantError` subclass. NEVER fall back
   silently to pandas or any other implementation.
3. No GS Marquee authentication (`GsSession.use`) or network calls are made.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pandas as pd

from risklens.specs import (
    InputKind,
    MetricResult,
    MetricSpec,
    MissingPolicy,
    ReturnKind,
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


def _load_gs_quant() -> _GsQuantHandles:
    """Import GS Quant strictly inside this adapter; never fall back on failure."""
    try:
        import gs_quant
        from gs_quant.session import GsSession
        from gs_quant.timeseries import econometrics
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


def probe_auth_required_sharpe_ratio(prices: pd.Series, window: int = 20) -> pd.Series:
    """Invoke gs_quant sharpe_ratio with RiskFreeRateCurrency.USD to verify auth failure offline."""
    handles = _load_gs_quant()
    return handles.econometrics.sharpe_ratio(
        prices,
        handles.econometrics.RiskFreeRateCurrency.USD,
        w=window,
    )

