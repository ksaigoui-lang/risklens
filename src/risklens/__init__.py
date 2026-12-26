"""RiskLens: independent daily risk metrics and verification contracts.

Note: `gs_quant_adapter` is intentionally NOT imported here so that importing
`risklens` never pulls in `gs_quant` unless explicitly requested.
"""

from risklens.jpy_returns import (
    AlignedJpyReturnPanel,
    ReturnDefinition,
    SeriesNature,
    build_jpy_return_panel,
    compose_jpy_return_series,
    generate_demo_price_history,
)
from risklens.metrics_pandas import (
    compute_beta,
    compute_correlation,
    compute_returns,
    compute_volatility,
)
from risklens.risk_metrics import (
    HistoricalRiskReport,
    HoldingRiskContribution,
    MaxDrawdownSummary,
    RiskContributionResult,
    SensitivityRow,
    VarEsResult,
    compute_historical_risk_report,
    compute_historical_var_es,
    compute_max_drawdown_summary,
    compute_risk_contribution,
    compute_rolling_max_drawdown,
    compute_var_sensitivity_table,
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
    "AlignedJpyReturnPanel",
    "AssetClass",
    "DataMode",
    "HistoricalRiskReport",
    "HoldingInput",
    "HoldingRiskContribution",
    "HoldingShockBreakdown",
    "InputKind",
    "InvalidHoldingError",
    "InvalidShockInputError",
    "MaxDrawdownSummary",
    "MetricResult",
    "MetricSpec",
    "MissingFxRateError",
    "MissingPolicy",
    "ReturnDefinition",
    "ReturnKind",
    "RiskContributionResult",
    "SensitivityRow",
    "SeriesNature",
    "ShockCalculationError",
    "ShockScenario",
    "ShockValuationResult",
    "VarEsResult",
    "VolatilityUnit",
    "build_jpy_return_panel",
    "calculate_shock",
    "compose_jpy_return_series",
    "compute_beta",
    "compute_correlation",
    "compute_historical_risk_report",
    "compute_historical_var_es",
    "compute_max_drawdown_summary",
    "compute_returns",
    "compute_risk_contribution",
    "compute_rolling_max_drawdown",
    "compute_var_sensitivity_table",
    "compute_volatility",
    "generate_demo_price_history",
    "get_demo_portfolio",
]
