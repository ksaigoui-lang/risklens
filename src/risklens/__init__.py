"""RiskLens: independent daily risk metrics and verification contracts.

Note: `gs_quant_adapter` is intentionally NOT imported here so that importing
`risklens` never pulls in `gs_quant` unless explicitly requested.
"""

from risklens.metrics_pandas import (
    compute_beta,
    compute_correlation,
    compute_returns,
    compute_volatility,
)
from risklens.shock import (
    AssetClass,
    DataMode,
    HoldingInput,
    HoldingShockBreakdown,
    InvalidHoldingError,
    InvalidShockInputError,
    MissingFxRateError,
    ShockCalculationError,
    ShockScenario,
    ShockValuationResult,
    calculate_shock,
    get_demo_portfolio,
)
from risklens.specs import (
    InputKind,
    MetricResult,
    MetricSpec,
    MissingPolicy,
    ReturnKind,
    VolatilityUnit,
)

__all__ = [
    "AssetClass",
    "DataMode",
    "HoldingInput",
    "HoldingShockBreakdown",
    "InputKind",
    "InvalidHoldingError",
    "InvalidShockInputError",
    "MetricResult",
    "MetricSpec",
    "MissingFxRateError",
    "MissingPolicy",
    "ReturnKind",
    "ShockCalculationError",
    "ShockScenario",
    "ShockValuationResult",
    "VolatilityUnit",
    "calculate_shock",
    "compute_beta",
    "compute_correlation",
    "compute_returns",
    "compute_volatility",
    "get_demo_portfolio",
]
