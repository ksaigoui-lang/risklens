"""Stage 2 historical VaR, Expected Shortfall, Risk Contribution, Sensitivity & Max Drawdown.

Design rules:
- Pure pandas/numpy/stdlib implementation (ZERO `gs_quant` imports).
- Internal units are strictly JPY for money and decimals for rates/shares.
- Loss is defined as positive (L_t = -PnL_t).
- VaR is the left-continuous inverse of the empirical loss CDF: F_n^{-1}(alpha) = L_{(ceil(alpha * n))}.
- ES is the exact tail average over the worst (1 - alpha) probability mass, allocating
  any fractional boundary count proportionally to the boundary observation.
- Portfolio VaR is ALWAYS computed from the combined portfolio loss series (NEVER by summing
  standalone per-holding VaRs).
- Risk contribution allows negative values and is explicitly marked undefined when
  portfolio variance is zero (or sample size < 2).
- Rolling Max Drawdown is strictly window-contained (both peak and trough inside the window),
  avoiding the gs-quant==1.6.35 out-of-window peak bug.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from decimal import Decimal
from typing import Any, Mapping, Optional, Sequence

import numpy as np
import pandas as pd

from risklens.jpy_returns import (
    AlignedJpyReturnPanel,
    ReturnDefinition,
    build_jpy_return_panel,
)
from risklens.shock import DataMode, HoldingInput, ShockValuationResult


@dataclass(frozen=True)
class VarEsResult:
    """1-day Historical Value-at-Risk and Expected Shortfall result (loss > 0)."""

    confidence_level: float       # decimal, e.g. 0.95 or 0.99
    tail_probability: float       # decimal, e.g. 0.05 or 0.01
    n_observations: int
    tail_obs_count: float         # exact tail count = (1 - alpha) * n (e.g., 12.5 or 2.5)
    weighting: str                # "equal" or "ewma"
    ewma_lambda: Optional[float]  # e.g., 0.94 when weighting == "ewma"
    var_jpy: float                # positive = loss (JPY)
    es_jpy: float                 # positive = loss (JPY)
    var_rate: float               # decimal fraction of base_value_jpy
    es_rate: float                # decimal fraction of base_value_jpy
    is_thin_sample: bool
    warnings: tuple[str, ...]


@dataclass(frozen=True)
class HoldingRiskContribution:
    """Per-holding variance/risk contribution (allows negative share for diversifiers)."""

    symbol: str
    name: str
    asset_class: str
    weight: float                                # decimal
    risk_contribution_share: Optional[float]     # decimal: w_i (Sigma w)_i / (w^T Sigma w), None if undefined
    component_vol_daily_jpy: Optional[float]     # JPY 1-day component volatility
    component_vol_annualized_jpy: Optional[float]
    risk_rank: Optional[int]                     # 1 = largest risk contributor (None if undefined)
    shock_loss_rank: Optional[int]               # 1 = largest loss under current shock scenario (separate concept!)


@dataclass(frozen=True)
class RiskContributionResult:
    """Portfolio covariance-based risk contribution breakdown."""

    is_defined: bool
    undefined_reason: Optional[str]
    n_observations: int
    ddof: int
    portfolio_variance_daily: float
    portfolio_vol_daily: float           # decimal
    portfolio_vol_annualized: float      # decimal (sqrt(252))
    portfolio_vol_daily_jpy: float       # JPY
    total_contribution_share: Optional[float]  # 1.0 when defined, None when undefined
    holdings: tuple[HoldingRiskContribution, ...]
    warnings: tuple[str, ...]


@dataclass(frozen=True)
class MaxDrawdownSummary:
    """Window-contained Max Drawdown summary on hypothetical cumulative wealth."""

    n_observations: int
    full_period_mdd_rate: float          # negative decimal (e.g. -0.12 for -12%)
    full_period_mdd_jpy_approx: float    # positive JPY drop magnitude on base notional
    full_peak_date: str
    full_trough_date: str
    rolling_window_days: int
    rolling_worst_mdd_rate: Optional[float]
    rolling_latest_mdd_rate: Optional[float]
    warnings: tuple[str, ...]


@dataclass(frozen=True)
class SensitivityRow:
    """Single row of the VaR assumption sensitivity comparison table."""

    case_id: str
    axis: str
    label: str
    return_definition: str
    window_days_requested: int
    n_observations: int
    weighting: str
    fx_hedged: bool
    var_95_jpy: float
    var_95_rate: float
    es_95_jpy: float
    es_95_rate: float
    diff_var_jpy_vs_baseline: float
    is_thin_sample: bool
    note: str


@dataclass(frozen=True)
class HistoricalRiskReport:
    """Complete Stage 2 historical risk estimation bundle (all decimals + JPY)."""

    panel: AlignedJpyReturnPanel
    var_es_95: VarEsResult
    var_es_99: VarEsResult
    risk_contribution: RiskContributionResult
    max_drawdown: MaxDrawdownSummary
    sensitivity_rows: tuple[SensitivityRow, ...]


def make_ewma_weights(n: int, lam: float = 0.94) -> np.ndarray:
    """Build normalized RiskMetrics EWMA probability weights ordered oldest -> newest."""
    if n <= 0:
        raise ValueError("n must be positive")
    if not (0.0 < lam < 1.0):
        raise ValueError(f"lam must satisfy 0 < lam < 1, got {lam}")
    exponents = np.arange(n - 1, -1, -1, dtype="float64")
    raw = (1.0 - lam) * (lam**exponents)
    return raw / raw.sum()


def compute_historical_var_es(
    losses_jpy: Sequence[float] | pd.Series | np.ndarray,
    *,
    base_value_jpy: float,
    confidence_level: float = 0.95,
    weights: Optional[Sequence[float] | np.ndarray] = None,
    ewma_lambda: Optional[float] = None,
    thin_tail_threshold: float = 5.0,
    min_obs_warning_threshold: int = 30,
) -> VarEsResult:
    """Compute 1-day Historical VaR (left-continuous inverse) and exact proportional ES.

    Convention:
        - Losses are positive numbers (L_t = -PnL_t).
        - Equal weights:
            * VaR_alpha = L_{(ceil(alpha * n))} (1-based ascending order)
            * m = (1 - alpha) * n, k = floor(m), f = m - k
            * ES_alpha = (sum_{j=1..k} W_j + f * W_{k+1}) / m
              where W_1 >= W_2 >= ... >= W_n are losses sorted descending.
        - Weighted (e.g., EWMA):
            * Exact left-continuous inverse of weighted empirical CDF and exact
              weighted expectation of the worst (1 - alpha) cumulative probability mass.
    """
    arr = np.asarray(losses_jpy, dtype="float64")
    if arr.ndim != 1 or arr.size == 0:
        raise ValueError("losses_jpy must be a non-empty 1D sequence")
    if not np.all(np.isfinite(arr)):
        raise ValueError("losses_jpy must not contain NaN or infinite values (never zero-filled)")
    if not np.isfinite(base_value_jpy) or base_value_jpy < 0.0:
        raise ValueError(f"base_value_jpy must be non-negative finite, got {base_value_jpy}")
    if not (0.0 < confidence_level < 1.0):
        raise ValueError(f"confidence_level must be strictly between 0 and 1, got {confidence_level}")

    n = int(arr.size)
    alpha_dec = Decimal(str(confidence_level))
    p_dec = Decimal("1") - alpha_dec
    tail_obs_dec = p_dec * Decimal(n)
    tail_obs_count = float(tail_obs_dec)

    if weights is None:
        # Equal-weight exact Decimal index arithmetic (immune to float ceil overshoot)
        sorted_asc = np.sort(arr)
        sorted_desc = sorted_asc[::-1]

        var_pos_dec = alpha_dec * Decimal(n)
        var_rank_1based = int(math.ceil(var_pos_dec))
        var_rank_1based = max(1, min(n, var_rank_1based))
        var_jpy = float(sorted_asc[var_rank_1based - 1])

        k_whole = int(math.floor(tail_obs_dec))
        frac = float(tail_obs_dec - Decimal(k_whole))

        if k_whole == 0:
            es_jpy = float(sorted_desc[0])
        else:
            tail_sum = float(math.fsum(sorted_desc[:k_whole]))
            if frac > 0.0 and k_whole < n:
                tail_sum += frac * float(sorted_desc[k_whole])
            es_jpy = tail_sum / tail_obs_count
        weighting_label = "equal"
    else:
        w_arr = np.asarray(weights, dtype="float64")
        if w_arr.shape != (n,):
            raise ValueError(f"weights length ({w_arr.size}) must match losses length ({n})")
        if not np.all(np.isfinite(w_arr)) or np.any(w_arr < 0.0):
            raise ValueError("weights must be finite and non-negative")
        w_sum = float(w_arr.sum())
        if w_sum <= 0.0:
            raise ValueError("weights must sum to a positive number")
        w_norm = w_arr / w_sum

        # Left-continuous inverse of weighted empirical CDF
        asc_order = np.argsort(arr, kind="mergesort")
        s_asc = arr[asc_order]
        w_asc = w_norm[asc_order]
        cum_asc = np.cumsum(w_asc)
        idx_var = int(np.searchsorted(cum_asc, confidence_level - 1e-15, side="left"))
        idx_var = min(idx_var, n - 1)
        var_jpy = float(s_asc[idx_var])

        # Weighted ES: exact expectation over worst p = (1 - alpha) cumulative probability mass
        p_tail = float(p_dec)
        desc_order = asc_order[::-1]
        s_desc = arr[desc_order]
        w_desc = w_norm[desc_order]

        remaining = p_tail
        weighted_loss_sum = 0.0
        for loss_val, w_val in zip(s_desc, w_desc):
            if remaining <= 0.0:
                break
            take = min(float(w_val), remaining)
            weighted_loss_sum += take * float(loss_val)
            remaining -= take
        es_jpy = weighted_loss_sum / p_tail
        weighting_label = "ewma"

    # Guard against 1-ULP binary float rounding violating ES >= VaR on identical values
    if es_jpy < var_jpy and math.isclose(es_jpy, var_jpy, rel_tol=1e-12, abs_tol=1e-12):
        es_jpy = var_jpy

    var_rate = var_jpy / base_value_jpy if base_value_jpy > 0.0 else 0.0
    es_rate = es_jpy / base_value_jpy if base_value_jpy > 0.0 else 0.0

    warnings_list: list[str] = []
    is_thin = False
    if n < min_obs_warning_threshold:
        is_thin = True
        warnings_list.append(
            f"観測数が {n} 日と少ないため（推奨 {min_obs_warning_threshold} 日以上）、推定のばらつきが大きくなります。"
        )
    if tail_obs_count < thin_tail_threshold:
        is_thin = True
        pct_str = f"{confidence_level * 100:.0f}%"
        warnings_list.append(
            f"{pct_str} 水準のテール観測数は {tail_obs_count:.1f} 件相当とサンプルが薄く、極端値 1〜2 日の影響で推定値が大きく変動します。"
        )

    return VarEsResult(
        confidence_level=float(confidence_level),
        tail_probability=float(p_dec),
        n_observations=n,
        tail_obs_count=tail_obs_count,
        weighting=weighting_label,
        ewma_lambda=ewma_lambda if weighting_label == "ewma" else None,
        var_jpy=var_jpy,
        es_jpy=es_jpy,
        var_rate=var_rate,
        es_rate=es_rate,
        is_thin_sample=is_thin,
        warnings=tuple(warnings_list),
    )


def compute_risk_contribution(
    panel: AlignedJpyReturnPanel,
    holdings: Sequence[HoldingInput],
    *,
    shock_result: Optional[ShockValuationResult] = None,
    ddof: int = 1,
    variance_zero_tol: float = 1e-24,
) -> RiskContributionResult:
    """Compute covariance-based risk contribution share = w_i (Sigma w)_i / (w^T Sigma w).

    - Uses aligned JPY returns on the exact same observation dates.
    - Allows negative contributions (diversifying assets).
    - Explicitly marks `is_defined=False` when portfolio variance is zero or n < 2.
    """
    symbols = list(panel.returns_df.columns)
    n = panel.n_observations
    w_vec = np.array([panel.weights[sym] for sym in symbols], dtype="float64")

    # Compute separate shock-loss ranking if shock_result is provided (to contrast with risk rank!)
    shock_rank_map: dict[str, int] = {}
    if shock_result is not None and len(shock_result.holdings) == len(symbols):
        # Loss magnitude = -total_pnl_jpy (largest loss = rank 1)
        shock_pairs = [
            (sym, -sh.total_pnl_jpy) for sym, sh in zip(symbols, shock_result.holdings)
        ]
        # Only rank if at least one holding has nonzero shock PnL
        if any(abs(loss) > 1e-9 for _, loss in shock_pairs):
            sorted_shock = sorted(shock_pairs, key=lambda kv: kv[1], reverse=True)
            for r_idx, (sym, _) in enumerate(sorted_shock, start=1):
                shock_rank_map[sym] = r_idx

    warnings_list: list[str] = []
    if n < 2:
        reason = f"共通観測数が {n} 日のため共分散行列を算出できず、リスク寄与率は未定義です（2日以上必要）。"
        rows = tuple(
            HoldingRiskContribution(
                symbol=sym,
                name=h.name,
                asset_class=h.asset_class.value,
                weight=panel.weights[sym],
                risk_contribution_share=None,
                component_vol_daily_jpy=None,
                component_vol_annualized_jpy=None,
                risk_rank=None,
                shock_loss_rank=shock_rank_map.get(sym),
            )
            for sym, h in zip(symbols, holdings)
        )
        return RiskContributionResult(
            is_defined=False,
            undefined_reason=reason,
            n_observations=n,
            ddof=ddof,
            portfolio_variance_daily=0.0,
            portfolio_vol_daily=0.0,
            portfolio_vol_annualized=0.0,
            portfolio_vol_daily_jpy=0.0,
            total_contribution_share=None,
            holdings=rows,
            warnings=(reason,),
        )

    ret_mat = panel.returns_df.to_numpy(dtype="float64")
    if ret_mat.shape[1] == 1:
        cov_mat = np.array([[float(np.var(ret_mat[:, 0], ddof=ddof))]], dtype="float64")
    else:
        cov_mat = np.cov(ret_mat, rowvar=False, ddof=ddof)

    sigma_w = np.sum(cov_mat * w_vec[None, :], axis=1)
    port_var = float(np.sum(w_vec * sigma_w))
    direct_port_var = float(np.var(panel.portfolio_returns.to_numpy(dtype="float64"), ddof=ddof))
    max_asset_var = float(np.max(np.abs(np.diag(cov_mat)))) if cov_mat.size > 0 else 0.0
    effective_zero_tol = max(variance_zero_tol, 1e-14 * max_asset_var)

    if (
        not np.isfinite(port_var)
        or port_var <= effective_zero_tol
        or direct_port_var <= variance_zero_tol
    ):
        reason = "ポートフォリオ全体の分散がゼロ（円現金のみ・定数リターン・完全相殺等）のため、リスク寄与率は未定義です。"
        rows = tuple(
            HoldingRiskContribution(
                symbol=sym,
                name=h.name,
                asset_class=h.asset_class.value,
                weight=panel.weights[sym],
                risk_contribution_share=None,
                component_vol_daily_jpy=None,
                component_vol_annualized_jpy=None,
                risk_rank=None,
                shock_loss_rank=shock_rank_map.get(sym),
            )
            for sym, h in zip(symbols, holdings)
        )
        return RiskContributionResult(
            is_defined=False,
            undefined_reason=reason,
            n_observations=n,
            ddof=ddof,
            portfolio_variance_daily=0.0,
            portfolio_vol_daily=0.0,
            portfolio_vol_annualized=0.0,
            portfolio_vol_daily_jpy=0.0,
            total_contribution_share=None,
            holdings=rows,
            warnings=(reason,),
        )

    port_vol_daily = math.sqrt(port_var)
    port_vol_ann = port_vol_daily * math.sqrt(252.0)
    port_vol_daily_jpy = port_vol_daily * panel.total_base_value_jpy

    shares = (w_vec * sigma_w) / port_var  # Signed: negative contribution allowed!
    comp_vol_daily = shares * port_vol_daily
    comp_vol_daily_jpy = comp_vol_daily * panel.total_base_value_jpy
    comp_vol_ann_jpy = comp_vol_daily_jpy * math.sqrt(252.0)

    # Rank descending by risk contribution share
    ranked_indices = sorted(range(len(symbols)), key=lambda i: float(shares[i]), reverse=True)
    risk_rank_map = {symbols[i]: rank for rank, i in enumerate(ranked_indices, start=1)}

    if np.any(shares < -1e-12):
        warnings_list.append(
            "負のリスク寄与（全体リスクを低減する分散効果）を持つ銘柄が含まれています。寄与率は符号付きのまま合計 100% になります。"
        )
    if n < 30:
        warnings_list.append(
            f"共分散の観測数が {n} 日と少なく、相関・寄与率の推定誤差が大きい可能性があります。"
        )

    rows = tuple(
        HoldingRiskContribution(
            symbol=sym,
            name=h.name,
            asset_class=h.asset_class.value,
            weight=panel.weights[sym],
            risk_contribution_share=float(shares[i]),
            component_vol_daily_jpy=float(comp_vol_daily_jpy[i]),
            component_vol_annualized_jpy=float(comp_vol_ann_jpy[i]),
            risk_rank=risk_rank_map[sym],
            shock_loss_rank=shock_rank_map.get(sym),
        )
        for i, (sym, h) in enumerate(zip(symbols, holdings))
    )

    return RiskContributionResult(
        is_defined=True,
        undefined_reason=None,
        n_observations=n,
        ddof=ddof,
        portfolio_variance_daily=port_var,
        portfolio_vol_daily=port_vol_daily,
        portfolio_vol_annualized=port_vol_ann,
        portfolio_vol_daily_jpy=port_vol_daily_jpy,
        total_contribution_share=float(np.sum(shares)),
        holdings=rows,
        warnings=tuple(warnings_list),
    )


def _max_drawdown_in_window_array(values: np.ndarray) -> float:
    """Compute exact peak-to-trough drawdown strictly inside `values` (negative decimal)."""
    if values.size == 0:
        return float("nan")
    peaks = np.maximum.accumulate(values)
    with np.errstate(divide="ignore", invalid="ignore"):
        drawdowns = values / peaks - 1.0
    valid = drawdowns[np.isfinite(drawdowns)]
    return float(np.min(valid)) if valid.size > 0 else float("nan")


def compute_rolling_max_drawdown(
    wealth_or_prices: pd.Series,
    window: Optional[int] = None,
) -> pd.Series:
    """Compute strictly window-contained rolling Max Drawdown (negative decimal in [-1, 0]).

    Both the peak and the subsequent trough are constrained to lie within the rolling window,
    avoiding the out-of-window peak reference bug present in gs-quant==1.6.35.
    """
    if not isinstance(wealth_or_prices, pd.Series) or wealth_or_prices.empty:
        raise ValueError("wealth_or_prices must be a non-empty pandas Series")
    s = wealth_or_prices.astype("float64")
    if s.isna().any():
        raise ValueError("wealth_or_prices must not contain NaN")
    if (s <= 0.0).any():
        raise ValueError("wealth_or_prices must be strictly positive")

    arr = s.to_numpy(dtype="float64")
    n = len(arr)

    if window is None:
        peaks = np.maximum.accumulate(arr)
        dd = arr / peaks - 1.0
        running_mdd = np.minimum.accumulate(dd)
        return pd.Series(running_mdd, index=s.index, name="max_drawdown", dtype="float64")

    if window <= 0:
        raise ValueError(f"window must be positive, got {window}")
    if window > n:
        return pd.Series(dtype="float64", name="max_drawdown")

    out = np.empty(n - window + 1, dtype="float64")
    for end_idx in range(window - 1, n):
        start_idx = end_idx - window + 1
        out[start_idx] = _max_drawdown_in_window_array(arr[start_idx : end_idx + 1])

    return pd.Series(out, index=s.index[window - 1 :], name="max_drawdown", dtype="float64")


def compute_max_drawdown_summary(
    panel: AlignedJpyReturnPanel,
    *,
    rolling_window_days: int = 60,
) -> MaxDrawdownSummary:
    """Summarize full-period and window-contained rolling Max Drawdown on hypothetical wealth."""
    ret = panel.portfolio_returns
    # Build cumulative wealth curve starting at 1.0 immediately before return day 0
    wealth_values = np.concatenate([[1.0], np.cumprod(1.0 + ret.to_numpy(dtype="float64"))])
    first_date = pd.Timestamp(ret.index[0]) - pd.Timedelta(days=1)
    wealth_index = pd.DatetimeIndex([first_date]).append(pd.DatetimeIndex(ret.index))
    wealth = pd.Series(wealth_values, index=wealth_index, dtype="float64")

    arr = wealth.to_numpy(dtype="float64")
    peaks = np.maximum.accumulate(arr)
    drawdowns = arr / peaks - 1.0
    trough_pos = int(np.argmin(drawdowns))
    full_mdd = float(drawdowns[trough_pos])
    peak_pos = int(np.argmax(arr[: trough_pos + 1]))

    peak_date_str = pd.Timestamp(wealth.index[peak_pos]).strftime("%Y-%m-%d")
    trough_date_str = pd.Timestamp(wealth.index[trough_pos]).strftime("%Y-%m-%d")

    warnings_list: list[str] = []
    if len(wealth) >= rolling_window_days:
        rolling_mdd = compute_rolling_max_drawdown(wealth, window=rolling_window_days)
        rolling_worst = float(rolling_mdd.min())
        rolling_latest = float(rolling_mdd.iloc[-1])
    else:
        rolling_worst = None
        rolling_latest = None
        warnings_list.append(
            f"観測長が {rolling_window_days} 日未満のため、{rolling_window_days} 日ローリング最大ドローダウンは算出していません。"
        )

    return MaxDrawdownSummary(
        n_observations=panel.n_observations,
        full_period_mdd_rate=full_mdd,
        full_period_mdd_jpy_approx=abs(full_mdd) * panel.total_base_value_jpy,
        full_peak_date=peak_date_str,
        full_trough_date=trough_date_str,
        rolling_window_days=rolling_window_days,
        rolling_worst_mdd_rate=rolling_worst,
        rolling_latest_mdd_rate=rolling_latest,
        warnings=tuple(warnings_list),
    )


def compute_var_sensitivity_table(
    holdings: Sequence[HoldingInput],
    price_series_by_symbol: Mapping[str, pd.Series],
    *,
    usdjpy_spot: Optional[float],
    usdjpy_history: Optional[pd.Series],
    ewma_lambda: float = 0.94,
) -> tuple[SensitivityRow, ...]:
    """Compare 1-day 95% VaR/ES across key modeling assumptions.

    Axes compared against the baseline (simple / up to 252d / equal weight / unhedged):
    - Return definition: simple vs log
    - Lookback window: 20d, 60d, 252d
    - Weighting: equal-weight vs EWMA (lambda=0.94)
    - FX hedging: unhedged vs full FX hedge (r_FX = 0, hedge cost excluded)
    """
    specs = [
        ("baseline", "基準", "基準（単純 / 全期間・最大252日 / 等重み / ヘッジなし）", ReturnDefinition.SIMPLE, 252, "equal", False, "比較の基準条件"),
        ("log_return", "リターン定義", "対数リターン（ln(P_t/P_{t-1})）", ReturnDefinition.LOG, 252, "equal", False, "単純リターンとの差を確認"),
        ("window_20d", "観測窓", "短期窓 20営業日", ReturnDefinition.SIMPLE, 20, "equal", False, "直近相場に敏感（テール1.0件と極めて薄い）"),
        ("window_60d", "観測窓", "中期窓 60営業日", ReturnDefinition.SIMPLE, 60, "equal", False, "四半期相当（テール3.0件と薄い）"),
        ("window_252d", "観測窓", "長期窓 252営業日", ReturnDefinition.SIMPLE, 252, "equal", False, "約1年分（利用可能日数が252未満なら全件）"),
        ("ewma_094", "重み付け", f"EWMA加重（λ={ewma_lambda:.2f}）", ReturnDefinition.SIMPLE, 252, "ewma", False, "直近日の重みを大きくする指数加重"),
        ("fx_hedged", "為替ヘッジ", "為替フルヘッジ想定（r_FX=0・コスト除く）", ReturnDefinition.SIMPLE, 252, "equal", True, "USD/JPY変動を遮断した場合の株式単独リスク"),
    ]

    rows: list[SensitivityRow] = []
    baseline_var_jpy: Optional[float] = None

    for case_id, axis, label, ret_def, win_days, weighting, fx_hedged, note in specs:
        panel = build_jpy_return_panel(
            holdings,
            price_series_by_symbol,
            usdjpy_spot=usdjpy_spot,
            usdjpy_history=usdjpy_history,
            return_definition=ret_def,
            fx_hedged=fx_hedged,
            window_days=win_days,
        )
        w_arr = (
            make_ewma_weights(panel.n_observations, lam=ewma_lambda)
            if weighting == "ewma"
            else None
        )
        res = compute_historical_var_es(
            panel.portfolio_loss_jpy,
            base_value_jpy=panel.total_base_value_jpy,
            confidence_level=0.95,
            weights=w_arr,
            ewma_lambda=ewma_lambda if weighting == "ewma" else None,
        )
        if baseline_var_jpy is None:
            baseline_var_jpy = res.var_jpy

        rows.append(
            SensitivityRow(
                case_id=case_id,
                axis=axis,
                label=label,
                return_definition=ret_def.value,
                window_days_requested=win_days,
                n_observations=panel.n_observations,
                weighting=weighting,
                fx_hedged=fx_hedged,
                var_95_jpy=res.var_jpy,
                var_95_rate=res.var_rate,
                es_95_jpy=res.es_jpy,
                es_95_rate=res.es_rate,
                diff_var_jpy_vs_baseline=res.var_jpy - baseline_var_jpy,
                is_thin_sample=res.is_thin_sample,
                note=note,
            )
        )

    return tuple(rows)


def compute_historical_risk_report(
    holdings: Sequence[HoldingInput],
    price_series_by_symbol: Mapping[str, pd.Series],
    *,
    usdjpy_spot: Optional[float],
    usdjpy_history: Optional[pd.Series],
    shock_result: Optional[ShockValuationResult] = None,
    history_source_label: str = "指定された日次価格系列",
    is_synthetic_history: bool = False,
    extra_warnings: Sequence[str] = (),
) -> HistoricalRiskReport:
    """Compute the complete Stage 2 historical risk report from aligned JPY returns."""
    panel = build_jpy_return_panel(
        holdings,
        price_series_by_symbol,
        usdjpy_spot=usdjpy_spot,
        usdjpy_history=usdjpy_history,
        return_definition=ReturnDefinition.SIMPLE,
        fx_hedged=False,
        window_days=None,
        history_source_label=history_source_label,
        is_synthetic_history=is_synthetic_history,
        extra_warnings=extra_warnings,
    )
    var_es_95 = compute_historical_var_es(
        panel.portfolio_loss_jpy,
        base_value_jpy=panel.total_base_value_jpy,
        confidence_level=0.95,
    )
    var_es_99 = compute_historical_var_es(
        panel.portfolio_loss_jpy,
        base_value_jpy=panel.total_base_value_jpy,
        confidence_level=0.99,
    )
    risk_contrib = compute_risk_contribution(
        panel,
        holdings,
        shock_result=shock_result,
    )
    mdd = compute_max_drawdown_summary(panel, rolling_window_days=60)
    sensitivity = compute_var_sensitivity_table(
        holdings,
        price_series_by_symbol,
        usdjpy_spot=usdjpy_spot,
        usdjpy_history=usdjpy_history,
    )
    return HistoricalRiskReport(
        panel=panel,
        var_es_95=var_es_95,
        var_es_99=var_es_99,
        risk_contribution=risk_contrib,
        max_drawdown=mdd,
        sensitivity_rows=sensitivity,
    )


def historical_risk_to_dict(report: HistoricalRiskReport) -> dict[str, Any]:
    """Serialize HistoricalRiskReport into JSON-ready dict (decimals + JPY + metadata)."""
    p = report.panel
    v95 = report.var_es_95
    v99 = report.var_es_99
    rc = report.risk_contribution
    mdd = report.max_drawdown

    return {
        "series_meta": {
            "series_nature": p.series_nature.value,
            "series_nature_label": p.series_nature_label,
            "history_source_label": p.history_source_label,
            "is_synthetic_history": p.is_synthetic_history,
            "n_observations": p.n_observations,
            "start_date": p.start_date,
            "end_date": p.end_date,
            "raw_calendar_days": p.raw_calendar_days,
            "dropped_missing_days": p.dropped_missing_days,
            "return_definition": p.return_definition.value,
            "warnings": list(p.warnings),
        },
        "var_es_95": {
            "confidence_level": v95.confidence_level,
            "tail_probability": v95.tail_probability,
            "n_observations": v95.n_observations,
            "tail_obs_count": v95.tail_obs_count,
            "var_jpy": v95.var_jpy,
            "es_jpy": v95.es_jpy,
            "var_rate": v95.var_rate,
            "es_rate": v95.es_rate,
            "is_thin_sample": v95.is_thin_sample,
            "warnings": list(v95.warnings),
            "meaning_var": "通常の20営業日のうち19日（95%）は、1日の仮想損失がこの金額以下に収まった境界値。",
            "meaning_es": "最悪の5%に当たる日（20日に1回レベル）が起きたときの、仮想損失の平均額。",
            "conditions": (
                f"過去 {v95.n_observations} 営業日（{p.start_date}〜{p.end_date}、欠損 {p.dropped_missing_days} 日を事前除外・0埋めなし）の"
                f"円建て単純リターン（r_JPY=r_local+r_FX+r_local×r_FX）に現在の保有比率を適用。VaRは経験分布の左連続逆関数、"
                f"ESは最悪 {v95.tail_obs_count:.1f} 件相当（端数比例配分）。ポートフォリオ全体系列から直接算出（個別VaRは合算しない）。"
            ),
            "limitations_var": "将来の最大損失の上限を保証しない。95%を超えた残り5%の極端な暴落の大きさは反映されない。",
            "limitations_es": "過去の観測期間に起きなかった危機・流動性枯渇・取引停止は反映されない。実績の口座損益ではなく現在比率の仮想試算。",
        },
        "var_es_99": {
            "confidence_level": v99.confidence_level,
            "tail_probability": v99.tail_probability,
            "n_observations": v99.n_observations,
            "tail_obs_count": v99.tail_obs_count,
            "var_jpy": v99.var_jpy,
            "es_jpy": v99.es_jpy,
            "var_rate": v99.var_rate,
            "es_rate": v99.es_rate,
            "is_thin_sample": v99.is_thin_sample,
            "warnings": list(v99.warnings),
            "meaning": "100営業日に1回（最悪1%）水準の1日仮想損失の境界値（VaR）とテール平均（ES）。",
            "conditions": f"同一 {v99.n_observations} 営業日系列から算出。最悪1%は {v99.tail_obs_count:.1f} 件相当（端数比例配分）。",
            "limitations": f"テール観測数が {v99.tail_obs_count:.1f} 件相当と極めて薄く、1〜2日の外れ値で大きくぶれる参考値。将来の最悪損失の上限ではない。",
        },
        "risk_contribution": {
            "is_defined": rc.is_defined,
            "undefined_reason": rc.undefined_reason,
            "n_observations": rc.n_observations,
            "ddof": rc.ddof,
            "portfolio_vol_daily": rc.portfolio_vol_daily,
            "portfolio_vol_annualized": rc.portfolio_vol_annualized,
            "portfolio_vol_daily_jpy": rc.portfolio_vol_daily_jpy,
            "total_contribution_share": rc.total_contribution_share,
            "warnings": list(rc.warnings),
            "meaning": "ポートフォリオ全体の値動きの振れ幅（分散）のうち、各銘柄が何%の原因になっているか（負の値は全体リスクを抑える分散効果）。",
            "conditions": f"共通 {rc.n_observations} 営業日の円建てリターン共分散行列 Σ（標本分散 ddof={rc.ddof}）を用い、w_i(Σw)_i / (w^T Σ w) で算出。合計 100%。",
            "limitations": "過去の相関構造が将来も続くとは限らない。特定の仮定シナリオにおける損失額順位（ショック試算）とは別概念であり一致しない場合がある。",
            "holdings": [
                {
                    "symbol": h.symbol,
                    "name": h.name,
                    "asset_class": h.asset_class,
                    "weight": h.weight,
                    "risk_contribution_share": h.risk_contribution_share,
                    "component_vol_daily_jpy": h.component_vol_daily_jpy,
                    "component_vol_annualized_jpy": h.component_vol_annualized_jpy,
                    "risk_rank": h.risk_rank,
                    "shock_loss_rank": h.shock_loss_rank,
                }
                for h in rc.holdings
            ],
        },
        "max_drawdown": {
            "n_observations": mdd.n_observations,
            "full_period_mdd_rate": mdd.full_period_mdd_rate,
            "full_period_mdd_jpy_approx": mdd.full_period_mdd_jpy_approx,
            "full_peak_date": mdd.full_peak_date,
            "full_trough_date": mdd.full_trough_date,
            "rolling_window_days": mdd.rolling_window_days,
            "rolling_worst_mdd_rate": mdd.rolling_worst_mdd_rate,
            "rolling_latest_mdd_rate": mdd.rolling_latest_mdd_rate,
            "warnings": list(mdd.warnings),
            "meaning": "現在の保有比率を過去に当てた仮想資産曲線で、高値から安値まで最大何%下落したか（連続下落の深さ）。",
            "conditions": (
                f"共通 {mdd.n_observations} 営業日の仮想累積資産曲線上で算出。ローリング {mdd.rolling_window_days} 日DDは"
                "ピークとボトム双方を窓内に限定する窓内完結型独自実装（gs-quant 1.6.35 の窓外ピーク参照バグを回避）。"
            ),
            "limitations": "過去の仮想最大下落であり、将来これ以上下がらない保証ではない。途中の配当再投資や売買リバランスは含まない。",
        },
        "sensitivity": {
            "meaning": "リターン定義・観測窓・重み付け・為替ヘッジの有無を変えたとき、1日95%VaRがいくら動くかの比較。",
            "conditions": "同一の合成／指定価格系列から、基準（単純・最大252日・等重み・ヘッジなし）に対し各仮定を1軸ずつ変更して再計算。EWMAは λ=0.94 の加重経験分布を使用。",
            "limitations": "どの仮定が「正解」かを決めるものではなく、前提の置き方でリスク推定値が動く幅を把握するための比較。為替ヘッジ想定にヘッジコストは含まない。",
            "rows": [
                {
                    "case_id": r.case_id,
                    "axis": r.axis,
                    "label": r.label,
                    "return_definition": r.return_definition,
                    "window_days_requested": r.window_days_requested,
                    "n_observations": r.n_observations,
                    "weighting": r.weighting,
                    "fx_hedged": r.fx_hedged,
                    "var_95_jpy": r.var_95_jpy,
                    "var_95_rate": r.var_95_rate,
                    "es_95_jpy": r.es_95_jpy,
                    "es_95_rate": r.es_95_rate,
                    "diff_var_jpy_vs_baseline": r.diff_var_jpy_vs_baseline,
                    "is_thin_sample": r.is_thin_sample,
                    "note": r.note,
                }
                for r in report.sensitivity_rows
            ],
        },
    }
