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
    spec: MetricSpec
    values: pd.Series
