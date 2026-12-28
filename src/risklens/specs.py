"""Explicit mathematical assumptions and contracts for daily risk metrics."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

import pandas as pd


class InputKind(str, Enum):
    """Whether input series represent price levels or precomputed returns."""

    PRICES = "prices"
    RETURNS = "returns"


class ReturnKind(str, Enum):
    """Return definition applied when InputKind.PRICES is used."""

    SIMPLE = "simple"
    LOG = "log"


class MissingPolicy(str, Enum):
    """Explicit policy for handling missing values (NaN or non-overlapping dates)."""

    RAISE = "raise"
    DROP_PAIR_BEFORE_RETURNS = "drop_pair_before_returns"


class VolatilityUnit(str, Enum):
    """Output scale for annualized volatility."""

    DECIMAL = "decimal"  # e.g., 0.20 for 20%
    PERCENT = "percent"  # e.g., 20.0 for 20% (GS Quant native convention)


@dataclass(frozen=True)
class MetricSpec:
    """Fully explicit parameter set to align pandas and GS Quant calculations.

    Attributes:
        input_kind: Whether inputs are price levels or already daily returns.
        return_kind: Simple ((P_t / P_{t-1}) - 1) or log (ln(P_t / P_{t-1})) returns.
        window: Rolling window size in return observations (e.g., 20 or 60).
        min_periods: Minimum number of return observations required to emit a value.
            Defaults to `window` (full-window rolling).
        annualization_factor: Periods per year used for volatility annualization (e.g., 252).
            Always explicit; frequency auto-detection is avoided.
        ddof: Degrees of freedom for sample variance/covariance/std (1 for N-1, 0 only when
            `assume_zero_mean=True` RMS/zero-mean formula is selected).
        assume_zero_mean: If True, compute zero-mean RMS volatility (denominator N) or
            zero-mean cosine/swap correlation instead of sample-demeaned statistics.
        missing_policy: How missing dates / NaN values are handled prior to return calculation.
        volatility_unit: Output unit for volatility ("decimal" or "percent").
    """

    input_kind: InputKind = InputKind.PRICES
    return_kind: ReturnKind = ReturnKind.SIMPLE
    window: int = 20
    min_periods: int = 20
    annualization_factor: int = 252
    ddof: int = 1
    assume_zero_mean: bool = False
    missing_policy: MissingPolicy = MissingPolicy.RAISE
    volatility_unit: VolatilityUnit = VolatilityUnit.PERCENT

    def __post_init__(self) -> None:
        if self.window <= 0:
            raise ValueError(f"window must be positive, got {self.window}")
        if self.min_periods <= 0 or self.min_periods > self.window:
            raise ValueError(
                f"min_periods must satisfy 1 <= min_periods <= window, "
                f"got min_periods={self.min_periods}, window={self.window}"
            )
        if self.annualization_factor <= 0:
            raise ValueError(
                f"annualization_factor must be positive, got {self.annualization_factor}"
            )
        if self.ddof not in (0, 1):
            raise ValueError(f"ddof must be 0 or 1, got {self.ddof}")
        if self.assume_zero_mean and self.ddof != 0:
            raise ValueError(
                "assume_zero_mean=True uses population denominator N and requires ddof=0"
            )
        if not self.assume_zero_mean and self.ddof == 1 and self.min_periods < 2:
            raise ValueError("ddof=1 requires min_periods >= 2")


@dataclass(frozen=True)
class MetricResult:
    """Container for a calculated metric series and its provenance."""

    metric: str
    engine: str
    unit: str
    spec: MetricSpec | ExponentialVolatilitySpec
    values: pd.Series


@dataclass(frozen=True)
class ExponentialVolatilitySpec:
    """Explicit parameter contract for EWMA annualized volatility.

    Attributes:
        decay: Exponential weight placed on previous variance/mean state (0 < decay < 1).
            Corresponds to RiskMetrics lambda (commonly 0.94) and GS Quant `beta` (default 0.75),
            with smoothing weight alpha = 1 - decay. Note that decay == 0 degenerates to a
            1-observation sample with zero degrees of freedom (all NaN in GS Quant).
        input_kind: Whether input is price levels or precomputed returns.
        return_kind: Simple or logarithmic returns when input_kind == InputKind.PRICES.
        min_periods: Minimum number of return observations before emitting values (>= 2).
        annualization_factor: Explicit periods per year (e.g., 252), avoiding brittle calendar
            gap auto-detection.
        missing_policy: How NaN values are handled prior to return calculation.
        volatility_unit: Output unit ("percent" or "decimal").
    """

    decay: float = 0.94
    input_kind: InputKind = InputKind.PRICES
    return_kind: ReturnKind = ReturnKind.SIMPLE
    min_periods: int = 2
    annualization_factor: int = 252
    missing_policy: MissingPolicy = MissingPolicy.RAISE
    volatility_unit: VolatilityUnit = VolatilityUnit.PERCENT

    def __post_init__(self) -> None:
        if not (0.0 < self.decay < 1.0) or pd.isna(self.decay):
            raise ValueError(
                f"decay must satisfy 0 < decay < 1 for unbiased EWMA volatility, got {self.decay}"
            )
        if self.min_periods < 2:
            raise ValueError(
                f"Unbiased EWMA volatility requires min_periods >= 2, got {self.min_periods}"
            )
        if self.annualization_factor <= 0:
            raise ValueError(
                f"annualization_factor must be positive, got {self.annualization_factor}"
            )


@dataclass(frozen=True)
class RollingRegressionSpec:
    """Explicit parameter contract for rolling multi-factor OLS linear regression.

    Attributes:
        window: Rolling window size in aligned regression observations. Must strictly exceed
            the total number of estimated parameters p = K + (1 if fit_intercept else 0).
        fit_intercept: If True, prepend an explicit constant 1.0 column (never skipped even
            when an explanatory variable is constant) and compute centered R^2. If False,
            omit intercept and compute uncentered R^2 = 1 - RSS / sum(y^2).
        input_kind: If RETURNS, regress aligned X and y directly. If PRICES, pre-align all
            X and y price series on common non-NaN dates before computing returns.
        return_kind: Simple or logarithmic returns when input_kind == InputKind.PRICES.
        missing_policy: RAISE on any NaN / index mismatch, or DROP_PAIR_BEFORE_RETURNS to
            align all series on common finite dates prior to return/regression calculation.
        include_leading_nans: If False (default), slice output to valid windows [window - 1:].
            If True, preserve the leading (window - 1) NaN rows like raw GS Quant RollingOLS.
    """

    window: int = 20
    fit_intercept: bool = True
    input_kind: InputKind = InputKind.RETURNS
    return_kind: ReturnKind = ReturnKind.SIMPLE
    missing_policy: MissingPolicy = MissingPolicy.RAISE
    include_leading_nans: bool = False

    def __post_init__(self) -> None:
        if self.window <= 1:
            raise ValueError(f"window must be >= 2, got {self.window}")


@dataclass(frozen=True)
class RollingRegressionResult:
    """Container for rolling OLS regression outputs across a fixed window."""

    engine: str
    spec: RollingRegressionSpec
    predictor_names: tuple[str, ...]
    intercept: pd.Series | None
    coefficients: dict[str, pd.Series]
    r_squared: pd.Series
    fitted_values: pd.Series
    standard_deviation_of_errors: pd.Series

    def coefficient(self, i: int) -> pd.Series:
        """Return parameter series using 1-based predictor indexing (0 = intercept if fitted)."""
        if i == 0:
            if not self.spec.fit_intercept or self.intercept is None:
                raise KeyError("Intercept (index 0) is unavailable when fit_intercept=False")
            return self.intercept
        if 1 <= i <= len(self.predictor_names):
            name = self.predictor_names[i - 1]
            return self.coefficients[name]
        raise KeyError(
            f"Predictor index {i} out of range for {len(self.predictor_names)} predictors"
        )

