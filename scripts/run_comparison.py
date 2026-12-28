#!/usr/bin/env python3
"""Reproducible offline comparison between GS Quant and independent pandas calculations.

Usage:
    PYTHONPATH=src .venv/bin/python scripts/run_comparison.py
"""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

# Allow direct script execution without editable install
REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from risklens import gs_quant_adapter, metrics_pandas  # noqa: E402
from risklens.network_guard import block_network  # noqa: E402
from risklens.specs import (  # noqa: E402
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
from risklens.synthetic import (  # noqa: E402
    generate_synthetic_market,
    inject_asymmetric_jp_us_holidays,
    inject_synchronized_missing,
)

TOLERANCE = 1e-12


@dataclass(frozen=True)
class ComparisonRow:
    case_id: str
    metric: str
    dataset: str
    spec_summary: str
    unit: str
    n_points: int
    index_equal: bool
    na_mask_equal: bool
    max_abs_error: float
    passed: bool


def _format_metric_spec(spec: MetricSpec) -> str:
    ddof_str = f"{spec.ddof}/{'0m' if spec.assume_zero_mean else 'mean'}"
    return (
        f"{spec.input_kind.value}/{spec.return_kind.value} "
        f"w={spec.window}/{spec.min_periods} ann={spec.annualization_factor} "
        f"ddof={ddof_str} {spec.missing_policy.value}"
    )


def _compare_results(
    case_id: str,
    dataset_label: str,
    pd_res: MetricResult,
    gs_res: MetricResult,
    tol: float = TOLERANCE,
) -> ComparisonRow:
    idx_eq = bool(pd_res.values.index.equals(gs_res.values.index))
    na_eq = bool(pd_res.values.isna().equals(gs_res.values.isna()))
    if idx_eq and na_eq:
        valid_mask = ~pd_res.values.isna()
        if valid_mask.any():
            max_err = float((pd_res.values[valid_mask] - gs_res.values[valid_mask]).abs().max())
        else:
            max_err = 0.0
    else:
        max_err = float("inf")

    if isinstance(pd_res.spec, MetricSpec):
        spec_str = _format_metric_spec(pd_res.spec)
    else:
        s = pd_res.spec
        spec_str = (
            f"{s.input_kind.value}/{s.return_kind.value} "
            f"decay={s.decay:.2f} min={s.min_periods} ann={s.annualization_factor} "
            f"{s.missing_policy.value}"
        )

    passed = (
        pd_res.unit == gs_res.unit
        and idx_eq
        and na_eq
        and np.isfinite(max_err)
        and max_err <= tol
    )
    return ComparisonRow(
        case_id=case_id,
        metric=pd_res.metric,
        dataset=dataset_label,
        spec_summary=spec_str,
        unit=pd_res.unit,
        n_points=len(pd_res.values),
        index_equal=idx_eq,
        na_mask_equal=na_eq,
        max_abs_error=max_err,
        passed=passed,
    )


def _compare_regression_results(
    case_id: str,
    dataset_label: str,
    pd_res: RollingRegressionResult,
    gs_res: RollingRegressionResult,
    tol: float = TOLERANCE,
) -> ComparisonRow:
    pairs: list[tuple[pd.Series, pd.Series]] = [
        (pd_res.r_squared, gs_res.r_squared),
        (pd_res.fitted_values, gs_res.fitted_values),
        (pd_res.standard_deviation_of_errors, gs_res.standard_deviation_of_errors),
    ]
    if pd_res.spec.fit_intercept:
        assert pd_res.intercept is not None and gs_res.intercept is not None
        pairs.append((pd_res.intercept, gs_res.intercept))
    for name in pd_res.predictor_names:
        pairs.append((pd_res.coefficients[name], gs_res.coefficients[name]))

    idx_eq = all(bool(a.index.equals(b.index)) for a, b in pairs)
    na_eq = all(bool(a.isna().equals(b.isna())) for a, b in pairs)
    if idx_eq and na_eq:
        errs: list[float] = []
        for a, b in pairs:
            valid = ~a.isna()
            errs.append(float((a[valid] - b[valid]).abs().max()) if valid.any() else 0.0)
        max_err = max(errs) if errs else 0.0
    else:
        max_err = float("inf")

    s = pd_res.spec
    spec_str = (
        f"{s.input_kind.value}/{s.return_kind.value} "
        f"w={s.window} K={len(pd_res.predictor_names)} "
        f"int={s.fit_intercept} {s.missing_policy.value}"
    )
    passed = idx_eq and na_eq and np.isfinite(max_err) and max_err <= tol
    return ComparisonRow(
        case_id=case_id,
        metric="rolling_ols",
        dataset=dataset_label,
        spec_summary=spec_str,
        unit="multi",
        n_points=len(pd_res.r_squared),
        index_equal=idx_eq,
        na_mask_equal=na_eq,
        max_abs_error=max_err,
        passed=passed,
    )


def run_all_comparisons() -> tuple[str, list[ComparisonRow], float]:
    """Run data generation first, then all offline calculations under network block."""
    # Ensure no GS credentials exist in process environment
    for key in list(os.environ):
        if key.startswith("GS_"):
            del os.environ[key]

    # Phase 1: Data layer (pure synthetic generation, separated from calculation)
    clean = generate_synthetic_market(periods=260, seed=20261226)
    sync_na = inject_synchronized_missing(clean)
    asym_na = inject_asymmetric_jp_us_holidays(clean)

    # Precomputed returns for InputKind.RETURNS cases
    jp_simple_ret = metrics_pandas.compute_returns(clean.jp_equity_jpy, ReturnKind.SIMPLE).dropna()
    us_usd_simple_ret = metrics_pandas.compute_returns(clean.us_equity_usd, ReturnKind.SIMPLE).dropna()
    fx_simple_ret = metrics_pandas.compute_returns(clean.usdjpy, ReturnKind.SIMPLE).dropna()
    us_jpy_simple_ret = metrics_pandas.compute_returns(clean.us_equity_jpy, ReturnKind.SIMPLE).dropna()
    us_jpy_log_ret = metrics_pandas.compute_returns(clean.us_equity_jpy, ReturnKind.LOG).dropna()
    bench_simple_ret = metrics_pandas.compute_returns(clean.benchmark_jpy, ReturnKind.SIMPLE).dropna()
    bench_log_ret = metrics_pandas.compute_returns(clean.benchmark_jpy, ReturnKind.LOG).dropna()
    port_jpy_ret = (0.5 * jp_simple_ret + 0.5 * us_jpy_simple_ret).rename("port_jpy_ret")

    cases: list[tuple[str, str, Callable[[], MetricResult], Callable[[], MetricResult]]] = [
        # --- Volatility ---
        (
            "V1_vol_prices_simple_w20_pct",
            "clean(jp_equity_jpy)",
            lambda: metrics_pandas.compute_volatility(clean.jp_equity_jpy, MetricSpec(InputKind.PRICES, ReturnKind.SIMPLE, 20, 20, 252, 1, False, MissingPolicy.RAISE, VolatilityUnit.PERCENT)),
            lambda: gs_quant_adapter.compute_volatility(clean.jp_equity_jpy, MetricSpec(InputKind.PRICES, ReturnKind.SIMPLE, 20, 20, 252, 1, False, MissingPolicy.RAISE, VolatilityUnit.PERCENT)),
        ),
        (
            "V2_vol_prices_log_w60_dec",
            "clean(us_equity_jpy)",
            lambda: metrics_pandas.compute_volatility(clean.us_equity_jpy, MetricSpec(InputKind.PRICES, ReturnKind.LOG, 60, 60, 252, 1, False, MissingPolicy.RAISE, VolatilityUnit.DECIMAL)),
            lambda: gs_quant_adapter.compute_volatility(clean.us_equity_jpy, MetricSpec(InputKind.PRICES, ReturnKind.LOG, 60, 60, 252, 1, False, MissingPolicy.RAISE, VolatilityUnit.DECIMAL)),
        ),
        (
            "V3_vol_returns_simple_w20_dec",
            "clean(jp_simple_ret)",
            lambda: metrics_pandas.compute_volatility(jp_simple_ret, MetricSpec(InputKind.RETURNS, ReturnKind.SIMPLE, 20, 20, 252, 1, False, MissingPolicy.RAISE, VolatilityUnit.DECIMAL)),
            lambda: gs_quant_adapter.compute_volatility(jp_simple_ret, MetricSpec(InputKind.RETURNS, ReturnKind.SIMPLE, 20, 20, 252, 1, False, MissingPolicy.RAISE, VolatilityUnit.DECIMAL)),
        ),
        (
            "V4_vol_prices_log_zero_mean_w20",
            "clean(us_equity_jpy)",
            lambda: metrics_pandas.compute_volatility(clean.us_equity_jpy, MetricSpec(InputKind.PRICES, ReturnKind.LOG, 20, 20, 252, 0, True, MissingPolicy.RAISE, VolatilityUnit.PERCENT)),
            lambda: gs_quant_adapter.compute_volatility(clean.us_equity_jpy, MetricSpec(InputKind.PRICES, ReturnKind.LOG, 20, 20, 252, 0, True, MissingPolicy.RAISE, VolatilityUnit.PERCENT)),
        ),
        (
            "V5_vol_ramp_w20_min10",
            "clean(jp_equity_jpy)",
            lambda: metrics_pandas.compute_volatility(clean.jp_equity_jpy, MetricSpec(InputKind.PRICES, ReturnKind.SIMPLE, 20, 10, 252, 1, False, MissingPolicy.RAISE, VolatilityUnit.PERCENT)),
            lambda: gs_quant_adapter.compute_volatility(clean.jp_equity_jpy, MetricSpec(InputKind.PRICES, ReturnKind.SIMPLE, 20, 10, 252, 1, False, MissingPolicy.RAISE, VolatilityUnit.PERCENT)),
        ),
        (
            "V6_vol_missing_drop_w20",
            "sync_na(jp_equity_jpy)",
            lambda: metrics_pandas.compute_volatility(sync_na.jp_equity_jpy, MetricSpec(InputKind.PRICES, ReturnKind.SIMPLE, 20, 20, 252, 1, False, MissingPolicy.DROP_PAIR_BEFORE_RETURNS, VolatilityUnit.PERCENT)),
            lambda: gs_quant_adapter.compute_volatility(sync_na.jp_equity_jpy, MetricSpec(InputKind.PRICES, ReturnKind.SIMPLE, 20, 20, 252, 1, False, MissingPolicy.DROP_PAIR_BEFORE_RETURNS, VolatilityUnit.PERCENT)),
        ),
        # --- Correlation ---
        (
            "C1_corr_prices_simple_w20",
            "clean(jp, bench)",
            lambda: metrics_pandas.compute_correlation(clean.jp_equity_jpy, clean.benchmark_jpy, MetricSpec(InputKind.PRICES, ReturnKind.SIMPLE, 20, 20, 252, 1, False, MissingPolicy.RAISE)),
            lambda: gs_quant_adapter.compute_correlation(clean.jp_equity_jpy, clean.benchmark_jpy, MetricSpec(InputKind.PRICES, ReturnKind.SIMPLE, 20, 20, 252, 1, False, MissingPolicy.RAISE)),
        ),
        (
            "C2_corr_prices_log_w60",
            "clean(us_jpy, bench)",
            lambda: metrics_pandas.compute_correlation(clean.us_equity_jpy, clean.benchmark_jpy, MetricSpec(InputKind.PRICES, ReturnKind.LOG, 60, 60, 252, 1, False, MissingPolicy.RAISE)),
            lambda: gs_quant_adapter.compute_correlation(clean.us_equity_jpy, clean.benchmark_jpy, MetricSpec(InputKind.PRICES, ReturnKind.LOG, 60, 60, 252, 1, False, MissingPolicy.RAISE)),
        ),
        (
            "C3_corr_returns_log_w20",
            "clean(us_jpy_ret, bench_ret)",
            lambda: metrics_pandas.compute_correlation(us_jpy_log_ret, bench_log_ret, MetricSpec(InputKind.RETURNS, ReturnKind.LOG, 20, 20, 252, 1, False, MissingPolicy.RAISE)),
            lambda: gs_quant_adapter.compute_correlation(us_jpy_log_ret, bench_log_ret, MetricSpec(InputKind.RETURNS, ReturnKind.LOG, 20, 20, 252, 1, False, MissingPolicy.RAISE)),
        ),
        (
            "C4_corr_prices_log_zero_mean_w20",
            "clean(jp, us_jpy)",
            lambda: metrics_pandas.compute_correlation(clean.jp_equity_jpy, clean.us_equity_jpy, MetricSpec(InputKind.PRICES, ReturnKind.LOG, 20, 20, 252, 0, True, MissingPolicy.RAISE)),
            lambda: gs_quant_adapter.compute_correlation(clean.jp_equity_jpy, clean.us_equity_jpy, MetricSpec(InputKind.PRICES, ReturnKind.LOG, 20, 20, 252, 0, True, MissingPolicy.RAISE)),
        ),
        (
            "C5_corr_asym_holidays_aligned_w20",
            "asym_na(jp, us_jpy)",
            lambda: metrics_pandas.compute_correlation(asym_na.jp_equity_jpy, asym_na.us_equity_jpy, MetricSpec(InputKind.PRICES, ReturnKind.SIMPLE, 20, 20, 252, 1, False, MissingPolicy.DROP_PAIR_BEFORE_RETURNS)),
            lambda: gs_quant_adapter.compute_correlation(asym_na.jp_equity_jpy, asym_na.us_equity_jpy, MetricSpec(InputKind.PRICES, ReturnKind.SIMPLE, 20, 20, 252, 1, False, MissingPolicy.DROP_PAIR_BEFORE_RETURNS)),
        ),
        # --- Beta ---
        (
            "B1_beta_prices_simple_w20",
            "clean(jp, bench)",
            lambda: metrics_pandas.compute_beta(clean.jp_equity_jpy, clean.benchmark_jpy, MetricSpec(InputKind.PRICES, ReturnKind.SIMPLE, 20, 20, 252, 1, False, MissingPolicy.RAISE)),
            lambda: gs_quant_adapter.compute_beta(clean.jp_equity_jpy, clean.benchmark_jpy, MetricSpec(InputKind.PRICES, ReturnKind.SIMPLE, 20, 20, 252, 1, False, MissingPolicy.RAISE)),
        ),
        (
            "B2_beta_prices_log_w60",
            "clean(us_jpy, bench)",
            lambda: metrics_pandas.compute_beta(clean.us_equity_jpy, clean.benchmark_jpy, MetricSpec(InputKind.PRICES, ReturnKind.LOG, 60, 60, 252, 1, False, MissingPolicy.RAISE)),
            lambda: gs_quant_adapter.compute_beta(clean.us_equity_jpy, clean.benchmark_jpy, MetricSpec(InputKind.PRICES, ReturnKind.LOG, 60, 60, 252, 1, False, MissingPolicy.RAISE)),
        ),
        (
            "B3_beta_returns_simple_w20",
            "clean(jp_ret, bench_ret)",
            lambda: metrics_pandas.compute_beta(jp_simple_ret, bench_simple_ret, MetricSpec(InputKind.RETURNS, ReturnKind.SIMPLE, 20, 20, 252, 1, False, MissingPolicy.RAISE)),
            lambda: gs_quant_adapter.compute_beta(jp_simple_ret, bench_simple_ret, MetricSpec(InputKind.RETURNS, ReturnKind.SIMPLE, 20, 20, 252, 1, False, MissingPolicy.RAISE)),
        ),
        (
            "B4_beta_ramp_w20_min10",
            "clean(us_jpy, bench)",
            lambda: metrics_pandas.compute_beta(clean.us_equity_jpy, clean.benchmark_jpy, MetricSpec(InputKind.PRICES, ReturnKind.SIMPLE, 20, 10, 252, 1, False, MissingPolicy.RAISE)),
            lambda: gs_quant_adapter.compute_beta(clean.us_equity_jpy, clean.benchmark_jpy, MetricSpec(InputKind.PRICES, ReturnKind.SIMPLE, 20, 10, 252, 1, False, MissingPolicy.RAISE)),
        ),
        (
            "B5_beta_asym_holidays_aligned_w20",
            "asym_na(jp, bench)",
            lambda: metrics_pandas.compute_beta(asym_na.jp_equity_jpy, asym_na.benchmark_jpy, MetricSpec(InputKind.PRICES, ReturnKind.SIMPLE, 20, 20, 252, 1, False, MissingPolicy.DROP_PAIR_BEFORE_RETURNS)),
            lambda: gs_quant_adapter.compute_beta(asym_na.jp_equity_jpy, asym_na.benchmark_jpy, MetricSpec(InputKind.PRICES, ReturnKind.SIMPLE, 20, 20, 252, 1, False, MissingPolicy.DROP_PAIR_BEFORE_RETURNS)),
        ),
        # --- Exponential Volatility (Distilled Task 1) ---
        (
            "EV1_exp_vol_prices_simple_d094_pct",
            "clean(us_equity_jpy)",
            lambda: metrics_pandas.compute_exponential_volatility(clean.us_equity_jpy, ExponentialVolatilitySpec(0.94, InputKind.PRICES, ReturnKind.SIMPLE, 2, 252, MissingPolicy.RAISE, VolatilityUnit.PERCENT)),
            lambda: gs_quant_adapter.compute_exponential_volatility(clean.us_equity_jpy, ExponentialVolatilitySpec(0.94, InputKind.PRICES, ReturnKind.SIMPLE, 2, 252, MissingPolicy.RAISE, VolatilityUnit.PERCENT)),
        ),
        (
            "EV2_exp_vol_prices_simple_d075_pct",
            "clean(jp_equity_jpy)",
            lambda: metrics_pandas.compute_exponential_volatility(clean.jp_equity_jpy, ExponentialVolatilitySpec(0.75, InputKind.PRICES, ReturnKind.SIMPLE, 2, 252, MissingPolicy.RAISE, VolatilityUnit.PERCENT)),
            lambda: gs_quant_adapter.compute_exponential_volatility(clean.jp_equity_jpy, ExponentialVolatilitySpec(0.75, InputKind.PRICES, ReturnKind.SIMPLE, 2, 252, MissingPolicy.RAISE, VolatilityUnit.PERCENT)),
        ),
        (
            "EV3_exp_vol_prices_log_d094_dec",
            "clean(us_equity_jpy)",
            lambda: metrics_pandas.compute_exponential_volatility(clean.us_equity_jpy, ExponentialVolatilitySpec(0.94, InputKind.PRICES, ReturnKind.LOG, 10, 252, MissingPolicy.RAISE, VolatilityUnit.DECIMAL)),
            lambda: gs_quant_adapter.compute_exponential_volatility(clean.us_equity_jpy, ExponentialVolatilitySpec(0.94, InputKind.PRICES, ReturnKind.LOG, 10, 252, MissingPolicy.RAISE, VolatilityUnit.DECIMAL)),
        ),
        (
            "EV4_exp_vol_missing_drop_d090",
            "sync_na(jp_equity_jpy)",
            lambda: metrics_pandas.compute_exponential_volatility(sync_na.jp_equity_jpy, ExponentialVolatilitySpec(0.90, InputKind.PRICES, ReturnKind.SIMPLE, 2, 252, MissingPolicy.DROP_PAIR_BEFORE_RETURNS, VolatilityUnit.PERCENT)),
            lambda: gs_quant_adapter.compute_exponential_volatility(sync_na.jp_equity_jpy, ExponentialVolatilitySpec(0.90, InputKind.PRICES, ReturnKind.SIMPLE, 2, 252, MissingPolicy.DROP_PAIR_BEFORE_RETURNS, VolatilityUnit.PERCENT)),
        ),
    ]

    reg_cases: list[
        tuple[
            str,
            str,
            Callable[[], RollingRegressionResult],
            Callable[[], RollingRegressionResult],
        ]
    ] = [
        (
            "R1_rols_1f_returns_w20_int",
            "clean(jp_ret ~ bench_ret)",
            lambda: metrics_pandas.compute_rolling_linear_regression(bench_simple_ret, jp_simple_ret, RollingRegressionSpec(20, True, InputKind.RETURNS)),
            lambda: gs_quant_adapter.compute_rolling_linear_regression(bench_simple_ret, jp_simple_ret, RollingRegressionSpec(20, True, InputKind.RETURNS)),
        ),
        (
            "R2_rols_3f_jpy_port_w60_int",
            "clean(port_jpy ~ bench+us_usd+fx)",
            lambda: metrics_pandas.compute_rolling_linear_regression([bench_simple_ret, us_usd_simple_ret, fx_simple_ret], port_jpy_ret, RollingRegressionSpec(60, True, InputKind.RETURNS)),
            lambda: gs_quant_adapter.compute_rolling_linear_regression([bench_simple_ret, us_usd_simple_ret, fx_simple_ret], port_jpy_ret, RollingRegressionSpec(60, True, InputKind.RETURNS)),
        ),
        (
            "R3_rols_2f_returns_w20_noint",
            "clean(us_jpy_ret ~ us_usd+fx, no_int)",
            lambda: metrics_pandas.compute_rolling_linear_regression([us_usd_simple_ret, fx_simple_ret], us_jpy_simple_ret, RollingRegressionSpec(20, False, InputKind.RETURNS)),
            lambda: gs_quant_adapter.compute_rolling_linear_regression([us_usd_simple_ret, fx_simple_ret], us_jpy_simple_ret, RollingRegressionSpec(20, False, InputKind.RETURNS)),
        ),
        (
            "R4_rols_2f_asym_holidays_prices_w30",
            "asym_na(us_jpy ~ bench+usdjpy)",
            lambda: metrics_pandas.compute_rolling_linear_regression([asym_na.benchmark_jpy, asym_na.usdjpy], asym_na.us_equity_jpy, RollingRegressionSpec(30, True, InputKind.PRICES, ReturnKind.SIMPLE, MissingPolicy.DROP_PAIR_BEFORE_RETURNS)),
            lambda: gs_quant_adapter.compute_rolling_linear_regression([asym_na.benchmark_jpy, asym_na.usdjpy], asym_na.us_equity_jpy, RollingRegressionSpec(30, True, InputKind.PRICES, ReturnKind.SIMPLE, MissingPolicy.DROP_PAIR_BEFORE_RETURNS)),
        ),
    ]

    # Phase 2: Computation layer under strict network block and zero GS auth
    rows: list[ComparisonRow] = []
    with block_network():
        gs_version = gs_quant_adapter.get_gs_quant_version()
        gs_quant_adapter.assert_no_active_gs_session()
        for case_id, ds_label, fn_pd, fn_gs in cases:
            pd_res = fn_pd()
            gs_res = fn_gs()
            rows.append(_compare_results(case_id, ds_label, pd_res, gs_res))
        for case_id, ds_label, fn_pd_r, fn_gs_r in reg_cases:
            pd_reg = fn_pd_r()
            gs_reg = fn_gs_r()
            rows.append(_compare_regression_results(case_id, ds_label, pd_reg, gs_reg))
        gs_quant_adapter.assert_no_active_gs_session()

        # Diagnostic (non-aligned raw beta vs paired pandas on asymmetric JP/US holidays)
        raw_gs = gs_quant_adapter.compute_raw_unaligned_beta_for_diagnostic(
            asym_na.jp_equity_jpy, asym_na.benchmark_jpy, window=20
        )
        paired_pd = metrics_pandas.compute_beta(
            asym_na.jp_equity_jpy,
            asym_na.benchmark_jpy,
            MetricSpec(InputKind.PRICES, ReturnKind.SIMPLE, 20, 20, 252, 1, False, MissingPolicy.DROP_PAIR_BEFORE_RETURNS),
        ).values
        common_idx = raw_gs.dropna().index.intersection(paired_pd.dropna().index)
        raw_asym_beta_diff = float((raw_gs.loc[common_idx] - paired_pd.loc[common_idx]).abs().max())

    return gs_version, rows, raw_asym_beta_diff


def main() -> int:
    gs_version, rows, raw_asym_beta_diff = run_all_comparisons()
    print(f"GS Quant version: {gs_version} (network blocked, GsSession uninitialized)")
    print(f"Tolerance: {TOLERANCE:.1e}")
    print()
    header = "| Case | Metric | Dataset | Spec | Unit | N | Max Abs Error | Result |"
    sep = "| --- | --- | --- | --- | --- | ---: | ---: | --- |"
    print(header)
    print(sep)
    for r in rows:
        status = "PASS" if r.passed else "FAIL"
        print(
            f"| {r.case_id} | {r.metric} | {r.dataset} | {r.spec_summary} "
            f"| {r.unit} | {r.n_points} | {r.max_abs_error:.3e} | {status} |"
        )
    print()
    passed_count = sum(1 for r in rows if r.passed)
    overall_max = max(r.max_abs_error for r in rows)
    print(f"Summary: {passed_count}/{len(rows)} PASS, overall max abs error = {overall_max:.3e}")
    print(
        f"Diagnostic (gs-quant=={gs_version} raw unaligned asymmetric-holiday beta vs paired pandas): "
        f"max abs diff = {raw_asym_beta_diff:.6f}"
    )
    return 0 if passed_count == len(rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())

