"""Public market data JPY return validation and comparison against synthetic demo data.

Design constraints:
- Uses strictly hypothetical portfolio weights (e.g., equal-weight on a standardized
  fictional notional such as 1,200,000 JPY). NEVER uses or stores real holdings.
- Calculation and Yahoo Finance JSON parsing functions are pure local Python/pandas/numpy
  (ZERO `gs_quant` imports and ZERO network calls inside core computation functions).
- Any live HTTP fetching is isolated in CLI scripts outside unit tests, and cached files
  must live under `.gitignore`-protected `local_data/` or outside the repository.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Optional, Sequence

import numpy as np
import pandas as pd

from risklens.jpy_returns import (
    AlignedJpyReturnPanel,
    ReturnDefinition,
    build_jpy_return_panel,
    generate_demo_price_history,
)
from risklens.metrics_pandas import compute_rolling_linear_regression
from risklens.risk_metrics import (
    HistoricalRiskReport,
    compute_historical_risk_report,
)
from risklens.shock import AssetClass, HoldingInput, get_demo_portfolio
from risklens.specs import InputKind, RollingRegressionSpec


@dataclass(frozen=True)
class ParsedPublicSeries:
    """Normalized daily price series extracted from a public chart JSON payload."""

    symbol: str
    currency: str
    exchange_timezone: str
    price_field_used: str  # "adjclose" or "close"
    series: pd.Series


@dataclass(frozen=True)
class WorstDayAttribution:
    """Exact additive JPY return breakdown on the single worst portfolio loss day."""

    date: str
    portfolio_return_jpy: float
    portfolio_loss_jpy: float
    local_equity_contrib_jpy: float
    fx_contrib_jpy: float
    cross_term_contrib_jpy: float
    usdjpy_return: Optional[float]


@dataclass(frozen=True)
class DistributionSummary:
    """Empirical return distribution and tail-risk summary for a portfolio panel."""

    label: str
    is_synthetic: bool
    total_base_value_jpy: float
    raw_calendar_days: int
    dropped_missing_days: int
    dropped_ratio: float
    n_observations: int
    start_date: str
    end_date: str
    annualized_vol: float
    skewness: float
    excess_kurtosis: float
    var_95_jpy: float
    var_95_rate: float
    es_95_jpy: float
    es_95_rate: float
    var_99_jpy: float
    var_99_rate: float
    es_99_jpy: float
    es_99_rate: float
    es95_to_var95_ratio: float
    var99_to_var95_ratio: float
    ewma_var_95_jpy: float
    fx_hedged_var_95_jpy: float
    max_drawdown_rate: float
    worst_day: WorstDayAttribution
    multifactor_latest_r2: Optional[float]


@dataclass(frozen=True)
class IndependentPandasCrossCheck:
    """Independent raw pandas/numpy recalculation check against RiskLens report."""

    max_return_abs_diff: float
    var_95_abs_diff_jpy: float
    es_95_abs_diff_jpy: float
    var_99_abs_diff_jpy: float
    es_99_abs_diff_jpy: float
    vol_annualized_abs_diff: float
    passed: bool


@dataclass(frozen=True)
class SplitGlitchAnomaly:
    """Suspected unadjusted split or multi-day vendor adjustment glitch (e.g., 1/10x then 10x)."""

    symbol: str
    date: str
    prev_price: float
    curr_price: float
    simple_return: float


def detect_suspected_split_scale_glitches(
    series: pd.Series,
    *,
    symbol: Optional[str] = None,
    abs_log_jump_threshold: float = 0.69,  # ~2x (+100%) or ~0.5x (-50%) single-day jump
) -> tuple[SplitGlitchAnomaly, ...]:
    """Flag extreme single-day scale jumps typical of unadjusted/mis-dated stock/ETF splits."""
    clean = series.dropna().astype("float64").sort_index()
    if len(clean) < 2:
        return ()
    sym_label = symbol or str(series.name or "UNKNOWN")
    vals = clean.to_numpy(dtype="float64")
    idx = clean.index
    anomalies: list[SplitGlitchAnomaly] = []
    for i in range(1, len(vals)):
        if vals[i - 1] <= 0.0 or vals[i] <= 0.0:
            continue
        log_jump = abs(float(np.log(vals[i] / vals[i - 1])))
        if log_jump >= abs_log_jump_threshold:
            anomalies.append(
                SplitGlitchAnomaly(
                    symbol=sym_label,
                    date=pd.Timestamp(idx[i]).strftime("%Y-%m-%d"),
                    prev_price=float(vals[i - 1]),
                    curr_price=float(vals[i]),
                    simple_return=float(vals[i] / vals[i - 1] - 1.0),
                )
            )
    return tuple(anomalies)


def parse_yahoo_chart_payload(
    payload: Mapping[str, Any],
    *,
    symbol_override: Optional[str] = None,
    prefer_adjclose: bool = True,
) -> ParsedPublicSeries:
    """Parse a Yahoo Finance v8 chart JSON dict into a local-exchange-date `pd.Series`.

    Normalizes timestamps in the instrument's `exchangeTimezoneName` (e.g., `Asia/Tokyo`
    for `.T` ETFs and `America/New_York` for US ETFs) so trading dates match each exchange's
    official local calendar day before strict common-date intersection.
    """
    chart = payload.get("chart")
    if not isinstance(chart, Mapping):
        raise ValueError("Invalid Yahoo chart payload: missing 'chart' object")
    if chart.get("error"):
        raise ValueError(f"Yahoo chart payload contains error: {chart['error']}")
    results = chart.get("result")
    if not isinstance(results, list) or not results:
        raise ValueError("Yahoo chart payload contains empty 'result'")

    res0 = results[0]
    meta = res0.get("meta") or {}
    symbol = symbol_override or str(meta.get("symbol") or "").strip()
    if not symbol:
        raise ValueError("Yahoo chart payload missing symbol")
    currency = str(meta.get("currency") or "").strip().upper()
    tz_name = str(meta.get("exchangeTimezoneName") or "UTC").strip()

    timestamps = res0.get("timestamp")
    if not isinstance(timestamps, list) or not timestamps:
        raise ValueError(f"Yahoo chart payload for {symbol} has no timestamps")

    indicators = res0.get("indicators") or {}
    adj_blocks = indicators.get("adjclose") or []
    quote_blocks = indicators.get("quote") or []

    values: Optional[list[Any]] = None
    field_used = "close"
    if prefer_adjclose and adj_blocks and isinstance(adj_blocks[0], Mapping):
        cand = adj_blocks[0].get("adjclose")
        if isinstance(cand, list) and len(cand) == len(timestamps):
            values = cand
            field_used = "adjclose"

    if values is None:
        if not quote_blocks or not isinstance(quote_blocks[0], Mapping):
            raise ValueError(f"Yahoo chart payload for {symbol} missing quote block")
        cand_close = quote_blocks[0].get("close")
        if not isinstance(cand_close, list) or len(cand_close) != len(timestamps):
            raise ValueError(f"Yahoo chart payload for {symbol} has invalid close array")
        values = cand_close
        field_used = "close"

    dt_index = (
        pd.to_datetime(timestamps, unit="s", utc=True)
        .tz_convert(tz_name)
        .normalize()
        .tz_localize(None)
    )
    arr = np.array(
        [float("nan") if v is None else float(v) for v in values],
        dtype="float64",
    )
    if np.any(arr[~np.isnan(arr)] <= 0.0):
        raise ValueError(f"Non-positive prices found in Yahoo chart payload for {symbol}")

    s = pd.Series(arr, index=dt_index, name=symbol, dtype="float64")
    # Deduplicate any intraday latest-quote timestamp collision on the final open session day
    s = s[~s.index.duplicated(keep="last")].sort_index()

    return ParsedPublicSeries(
        symbol=symbol,
        currency=currency,
        exchange_timezone=tz_name,
        price_field_used=field_used,
        series=s,
    )


def build_hypothetical_equal_weight_holdings(
    us_symbols: Sequence[tuple[str, str]],
    jp_symbols: Sequence[tuple[str, str]],
    *,
    usdjpy_spot: float,
    total_notional_jpy: float = 1_200_000.0,
    jpy_cash_share: float = 0.0,
) -> tuple[HoldingInput, ...]:
    """Construct a strictly hypothetical portfolio on a standardized JPY notional.

    Never uses real user quantities or amounts. Allocates `(1 - jpy_cash_share)` equally
    across all listed equity ETFs (converting US ETF target JPY slice into USD via `usdjpy_spot`).
    """
    if usdjpy_spot <= 0.0 or not np.isfinite(usdjpy_spot):
        raise ValueError("usdjpy_spot must be positive finite")
    if total_notional_jpy <= 0.0 or not np.isfinite(total_notional_jpy):
        raise ValueError("total_notional_jpy must be positive finite")
    if not (0.0 <= jpy_cash_share < 1.0):
        raise ValueError("jpy_cash_share must satisfy 0 <= jpy_cash_share < 1")

    n_eq = len(us_symbols) + len(jp_symbols)
    if n_eq == 0:
        raise ValueError("At least one equity symbol is required")

    equity_budget_jpy = total_notional_jpy * (1.0 - jpy_cash_share)
    per_equity_jpy = equity_budget_jpy / float(n_eq)

    holdings: list[HoldingInput] = []
    for sym, label in us_symbols:
        holdings.append(
            HoldingInput(
                symbol=sym,
                name=label,
                asset_class=AssetClass.US_EQUITY,
                market_value_native=per_equity_jpy / usdjpy_spot,
            )
        )
    for sym, label in jp_symbols:
        holdings.append(
            HoldingInput(
                symbol=sym,
                name=label,
                asset_class=AssetClass.JP_EQUITY,
                market_value_native=per_equity_jpy,
            )
        )
    if jpy_cash_share > 0.0:
        holdings.append(
            HoldingInput(
                symbol="HYP-CASH",
                name="仮定円現金",
                asset_class=AssetClass.JPY_CASH,
                market_value_native=total_notional_jpy * jpy_cash_share,
            )
        )
    return tuple(holdings)


def _compute_sample_skew_and_excess_kurtosis(returns: pd.Series) -> tuple[float, float]:
    """Compute sample skewness and excess kurtosis via pandas native statistical moments."""
    if len(returns) < 4:
        return 0.0, 0.0
    s = returns.astype("float64")
    if float(s.std(ddof=1)) <= 1e-15:
        return 0.0, 0.0
    return float(s.skew()), float(s.kurt())


def _extract_worst_day_attribution(
    panel: AlignedJpyReturnPanel,
    holdings: Sequence[HoldingInput],
) -> WorstDayAttribution:
    losses = panel.portfolio_loss_jpy
    worst_dt = losses.idxmax()
    worst_date_str = pd.Timestamp(worst_dt).strftime("%Y-%m-%d")

    local_jpy = 0.0
    fx_jpy = 0.0
    cross_jpy = 0.0
    fx_r = float(panel.fx_returns.loc[worst_dt]) if panel.fx_returns is not None else None

    for sym, h in zip(panel.returns_df.columns, holdings):
        v_i = panel.base_values_jpy[sym]
        r_loc_i = float(panel.local_returns_df.loc[worst_dt, sym])
        r_cross_i = float(panel.cross_term_df.loc[worst_dt, sym])
        if h.asset_class == AssetClass.US_EQUITY and not panel.fx_hedged:
            assert fx_r is not None
            local_jpy += v_i * r_loc_i
            fx_jpy += v_i * fx_r
            cross_jpy += v_i * r_cross_i
        elif h.asset_class == AssetClass.JP_EQUITY or (
            h.asset_class == AssetClass.US_EQUITY and panel.fx_hedged
        ):
            local_jpy += v_i * r_loc_i

    return WorstDayAttribution(
        date=worst_date_str,
        portfolio_return_jpy=float(panel.portfolio_returns.loc[worst_dt]),
        portfolio_loss_jpy=float(losses.loc[worst_dt]),
        local_equity_contrib_jpy=local_jpy,
        fx_contrib_jpy=fx_jpy,
        cross_term_contrib_jpy=cross_jpy,
        usdjpy_return=fx_r,
    )


def summarize_portfolio_distribution(
    label: str,
    holdings: Sequence[HoldingInput],
    price_series_by_symbol: Mapping[str, pd.Series],
    *,
    usdjpy_spot: Optional[float],
    usdjpy_history: Optional[pd.Series],
    window_days: Optional[int] = None,
    is_synthetic: bool = False,
) -> tuple[HistoricalRiskReport, DistributionSummary]:
    """Run RiskLens historical risk analysis and extract distribution & tail diagnostics."""
    panel = build_jpy_return_panel(
        holdings,
        price_series_by_symbol,
        usdjpy_spot=usdjpy_spot,
        usdjpy_history=usdjpy_history,
        return_definition=ReturnDefinition.SIMPLE,
        fx_hedged=False,
        window_days=window_days,
        history_source_label=label,
        is_synthetic_history=is_synthetic,
    )

    # Slice input price series to the exact window if window_days is requested so sensitivity
    # baseline (252d) and report use the identical observation set.
    if window_days is not None:
        cutoff_start = pd.Timestamp(panel.start_date)
        non_cash_syms = [h.symbol for h in holdings if h.asset_class != AssetClass.JPY_CASH]
        union_cols = {sym: price_series_by_symbol[sym] for sym in non_cash_syms}
        if usdjpy_history is not None:
            union_cols["__FX__"] = usdjpy_history
        aligned_px = pd.concat(union_cols, axis=1, join="outer", sort=True).dropna(how="any")
        pos = int(aligned_px.index.get_loc(cutoff_start))
        start_px_idx = max(0, pos - 1)
        start_px_date = aligned_px.index[start_px_idx]
        end_px_date = pd.Timestamp(panel.end_date)
        eff_prices = {
            sym: s.loc[(s.index >= start_px_date) & (s.index <= end_px_date)]
            for sym, s in price_series_by_symbol.items()
        }
        eff_fx = (
            usdjpy_history.loc[(usdjpy_history.index >= start_px_date) & (usdjpy_history.index <= end_px_date)]
            if usdjpy_history is not None
            else None
        )
    else:
        eff_prices = dict(price_series_by_symbol)
        eff_fx = usdjpy_history

    report = compute_historical_risk_report(
        holdings,
        eff_prices,
        usdjpy_spot=usdjpy_spot,
        usdjpy_history=eff_fx,
        history_source_label=label,
        is_synthetic_history=is_synthetic,
    )

    p = report.panel
    skew, kurt = _compute_sample_skew_and_excess_kurtosis(p.portfolio_returns)
    worst = _extract_worst_day_attribution(p, holdings)
    sens_map = {r.case_id: r for r in report.sensitivity_rows}

    # Optional 3-factor explanatory R^2 (JP local + US local + FX -> portfolio JPY return)
    mf_r2: Optional[float] = None
    jp_syms = [
        sym for sym, h in zip(p.returns_df.columns, holdings) if h.asset_class == AssetClass.JP_EQUITY
    ]
    us_syms = [
        sym for sym, h in zip(p.returns_df.columns, holdings) if h.asset_class == AssetClass.US_EQUITY
    ]
    if jp_syms and us_syms and p.fx_returns is not None and p.n_observations >= 60:
        jp_factor = p.local_returns_df[jp_syms].mean(axis=1).rename("jp_local")
        us_factor = p.local_returns_df[us_syms].mean(axis=1).rename("us_local")
        fx_factor = p.fx_returns.rename("usdjpy")
        reg_win = min(60, p.n_observations)
        reg = compute_rolling_linear_regression(
            [jp_factor, us_factor, fx_factor],
            p.portfolio_returns,
            RollingRegressionSpec(window=reg_win, fit_intercept=True, input_kind=InputKind.RETURNS),
        )
        mf_r2 = float(reg.r_squared.iloc[-1])

    v95 = report.var_es_95
    v99 = report.var_es_99
    dropped_ratio = (
        float(p.dropped_missing_days) / float(p.raw_calendar_days)
        if p.raw_calendar_days > 0
        else 0.0
    )

    summary = DistributionSummary(
        label=label,
        is_synthetic=is_synthetic,
        total_base_value_jpy=p.total_base_value_jpy,
        raw_calendar_days=p.raw_calendar_days,
        dropped_missing_days=p.dropped_missing_days,
        dropped_ratio=dropped_ratio,
        n_observations=p.n_observations,
        start_date=p.start_date,
        end_date=p.end_date,
        annualized_vol=report.risk_contribution.portfolio_vol_annualized,
        skewness=skew,
        excess_kurtosis=kurt,
        var_95_jpy=v95.var_jpy,
        var_95_rate=v95.var_rate,
        es_95_jpy=v95.es_jpy,
        es_95_rate=v95.es_rate,
        var_99_jpy=v99.var_jpy,
        var_99_rate=v99.var_rate,
        es_99_jpy=v99.es_jpy,
        es_99_rate=v99.es_rate,
        es95_to_var95_ratio=(v95.es_jpy / v95.var_jpy if v95.var_jpy > 0.0 else 1.0),
        var99_to_var95_ratio=(v99.var_jpy / v95.var_jpy if v99.var_jpy > 0.0 else 1.0),
        ewma_var_95_jpy=sens_map["ewma_094"].var_95_jpy,
        fx_hedged_var_95_jpy=sens_map["fx_hedged"].var_95_jpy,
        max_drawdown_rate=report.max_drawdown.full_period_mdd_rate,
        worst_day=worst,
        multifactor_latest_r2=mf_r2,
    )
    return report, summary


def verify_report_with_independent_pandas(
    holdings: Sequence[HoldingInput],
    price_series_by_symbol: Mapping[str, pd.Series],
    *,
    usdjpy_spot: Optional[float],
    usdjpy_history: Optional[pd.Series],
    report: HistoricalRiskReport,
    tol_rate: float = 1e-12,
    tol_jpy: float = 1e-6,
) -> IndependentPandasCrossCheck:
    """Independently recompute JPY returns, VaR, ES, and annualized volatility via raw pandas/numpy."""
    cols: dict[str, pd.Series] = {}
    for h in holdings:
        if h.asset_class != AssetClass.JPY_CASH:
            cols[h.symbol] = price_series_by_symbol[h.symbol].astype("float64")
    has_us = any(h.asset_class == AssetClass.US_EQUITY for h in holdings)
    if has_us:
        assert usdjpy_history is not None and usdjpy_spot is not None
        cols["__FX__"] = usdjpy_history.astype("float64")

    df_aligned = pd.DataFrame(cols).sort_index().dropna(how="any")
    df_ret = df_aligned.pct_change().iloc[1:]
    # Align length if report used a trailing slice
    n = report.panel.n_observations
    df_ret = df_ret.iloc[-n:]

    total_jpy = 0.0
    pnl_series = pd.Series(0.0, index=df_ret.index, dtype="float64")
    for h in holdings:
        if h.asset_class == AssetClass.US_EQUITY:
            assert usdjpy_spot is not None
            v_jpy = float(h.market_value_native) * float(usdjpy_spot)
            r_jpy = (1.0 + df_ret[h.symbol]) * (1.0 + df_ret["__FX__"]) - 1.0
        elif h.asset_class == AssetClass.JP_EQUITY:
            v_jpy = float(h.market_value_native)
            r_jpy = df_ret[h.symbol]
        else:
            v_jpy = float(h.market_value_native)
            r_jpy = pd.Series(0.0, index=df_ret.index, dtype="float64")
        total_jpy += v_jpy
        pnl_series = pnl_series + v_jpy * r_jpy

    indep_port_ret = pnl_series / total_jpy
    indep_losses = (-pnl_series).to_numpy(dtype="float64")
    sorted_asc = np.sort(indep_losses)
    sorted_desc = sorted_asc[::-1]

    def _indep_var_es(alpha: float) -> tuple[float, float]:
        rank = int(np.ceil(round(alpha * n, 12)))
        var_val = float(sorted_asc[rank - 1])
        m = round((1.0 - alpha) * n, 12)
        k = int(np.floor(m))
        frac = m - k
        if k == 0:
            es_val = float(sorted_desc[0])
        else:
            es_val = float(np.sum(sorted_desc[:k]) + (frac * sorted_desc[k] if k < n else 0.0)) / m
        return var_val, es_val

    v95, es95 = _indep_var_es(0.95)
    v99, es99 = _indep_var_es(0.99)
    indep_vol_ann = float(indep_port_ret.std(ddof=1) * np.sqrt(252.0))

    max_ret_diff = float((indep_port_ret - report.panel.portfolio_returns).abs().max())
    d_v95 = abs(v95 - report.var_es_95.var_jpy)
    d_es95 = abs(es95 - report.var_es_95.es_jpy)
    d_v99 = abs(v99 - report.var_es_99.var_jpy)
    d_es99 = abs(es99 - report.var_es_99.es_jpy)
    d_vol = abs(indep_vol_ann - report.risk_contribution.portfolio_vol_annualized)

    passed = (
        max_ret_diff <= tol_rate
        and d_v95 <= tol_jpy
        and d_es95 <= tol_jpy
        and d_v99 <= tol_jpy
        and d_es99 <= tol_jpy
        and d_vol <= tol_rate
    )
    return IndependentPandasCrossCheck(
        max_return_abs_diff=max_ret_diff,
        var_95_abs_diff_jpy=d_v95,
        es_95_abs_diff_jpy=d_es95,
        var_99_abs_diff_jpy=d_v99,
        es_99_abs_diff_jpy=d_es99,
        vol_annualized_abs_diff=d_vol,
        passed=passed,
    )


def summarize_synthetic_demo_baseline() -> tuple[HistoricalRiskReport, DistributionSummary]:
    """Compute the standardized distribution summary for the Stage 2 synthetic demo portfolio."""
    demo = get_demo_portfolio()
    price_map, fx_hist = generate_demo_price_history()
    return summarize_portfolio_distribution(
        "合成デモ（Stage 2 標準・120万円）",
        demo["holdings"],
        price_map,
        usdjpy_spot=demo["usdjpy"],
        usdjpy_history=fx_hist,
        is_synthetic=True,
    )
