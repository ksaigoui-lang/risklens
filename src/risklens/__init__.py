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
from risklens.specs import (
    InputKind,
    MetricResult,
    MetricSpec,
    MissingPolicy,
    ReturnKind,
    VolatilityUnit,
)

__all__ = [
    "InputKind",
    "MetricResult",
    "MetricSpec",
    "MissingPolicy",
    "ReturnKind",
    "VolatilityUnit",
    "compute_beta",
    "compute_correlation",
    "compute_returns",
    "compute_volatility",
]
