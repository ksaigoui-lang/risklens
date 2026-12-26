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
    InputKind,
    MetricResult,
    MetricSpec,
    MissingPolicy,
    ReturnKind,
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
    spec: MetricSpec
    n_points: int
    index_equal: bool
    na_mask_equal: bool
    max_abs_error: float
    passed: bool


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
        spec=pd_res.spec,
        n_points=len(pd_res.values),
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
    us_jpy_log_ret = metrics_pandas.compute_returns(clean.us_equity_jpy, ReturnKind.LOG).dropna()
    bench_simple_ret = metrics_pandas.compute_returns(clean.benchmark_jpy, ReturnKind.SIMPLE).dropna()
    bench_log_ret = metrics_pandas.compute_returns(clean.benchmark_jpy, ReturnKind.LOG).dropna()

    cases: list[tuple[str, str, MetricSpec, Callable[[], MetricResult], Callable[[], MetricResult]]] = [
        # --- Volatility ---
        (
            "V1_vol_prices_simple_w20_pct",
            "clean(jp_equity_jpy)",
            MetricSpec(InputKind.PRICES, ReturnKind.SIMPLE, 20, 20, 252, 1, False, MissingPolicy.RAISE, VolatilityUnit.PERCENT),
            lambda: metrics_pandas.compute_volatility(clean.jp_equity_jpy, MetricSpec(InputKind.PRICES, ReturnKind.SIMPLE, 20, 20, 252, 1, False, MissingPolicy.RAISE, VolatilityUnit.PERCENT)),
            lambda: gs_quant_adapter.compute_volatility(clean.jp_equity_jpy, MetricSpec(InputKind.PRICES, ReturnKind.SIMPLE, 20, 20, 252, 1, False, MissingPolicy.RAISE, VolatilityUnit.PERCENT)),
        ),
        (
            "V2_vol_prices_log_w60_dec",
            "clean(us_equity_jpy)",
            MetricSpec(InputKind.PRICES, ReturnKind.LOG, 60, 60, 252, 1, False, MissingPolicy.RAISE, VolatilityUnit.DECIMAL),
            lambda: metrics_pandas.compute_volatility(clean.us_equity_jpy, MetricSpec(InputKind.PRICES, ReturnKind.LOG, 60, 60, 252, 1, False, MissingPolicy.RAISE, VolatilityUnit.DECIMAL)),
            lambda: gs_quant_adapter.compute_volatility(clean.us_equity_jpy, MetricSpec(InputKind.PRICES, ReturnKind.LOG, 60, 60, 252, 1, False, MissingPolicy.RAISE, VolatilityUnit.DECIMAL)),
        ),
        (
            "V3_vol_returns_simple_w20_dec",
            "clean(jp_simple_ret)",
            MetricSpec(InputKind.RETURNS, ReturnKind.SIMPLE, 20, 20, 252, 1, False, MissingPolicy.RAISE, VolatilityUnit.DECIMAL),
            lambda: metrics_pandas.compute_volatility(jp_simple_ret, MetricSpec(InputKind.RETURNS, ReturnKind.SIMPLE, 20, 20, 252, 1, False, MissingPolicy.RAISE, VolatilityUnit.DECIMAL)),
            lambda: gs_quant_adapter.compute_volatility(jp_simple_ret, MetricSpec(InputKind.RETURNS, ReturnKind.SIMPLE, 20, 20, 252, 1, False, MissingPolicy.RAISE, VolatilityUnit.DECIMAL)),
        ),
        (
            "V4_vol_prices_log_zero_mean_w20",
            "clean(us_equity_jpy)",
            MetricSpec(InputKind.PRICES, ReturnKind.LOG, 20, 20, 252, 0, True, MissingPolicy.RAISE, VolatilityUnit.PERCENT),
            lambda: metrics_pandas.compute_volatility(clean.us_equity_jpy, MetricSpec(InputKind.PRICES, ReturnKind.LOG, 20, 20, 252, 0, True, MissingPolicy.RAISE, VolatilityUnit.PERCENT)),
            lambda: gs_quant_adapter.compute_volatility(clean.us_equity_jpy, MetricSpec(InputKind.PRICES, ReturnKind.LOG, 20, 20, 252, 0, True, MissingPolicy.RAISE, VolatilityUnit.PERCENT)),
        ),
        (
            "V5_vol_ramp_w20_min10",
            "clean(jp_equity_jpy)",
            MetricSpec(InputKind.PRICES, ReturnKind.SIMPLE, 20, 10, 252, 1, False, MissingPolicy.RAISE, VolatilityUnit.PERCENT),
            lambda: metrics_pandas.compute_volatility(clean.jp_equity_jpy, MetricSpec(InputKind.PRICES, ReturnKind.SIMPLE, 20, 10, 252, 1, False, MissingPolicy.RAISE, VolatilityUnit.PERCENT)),
            lambda: gs_quant_adapter.compute_volatility(clean.jp_equity_jpy, MetricSpec(InputKind.PRICES, ReturnKind.SIMPLE, 20, 10, 252, 1, False, MissingPolicy.RAISE, VolatilityUnit.PERCENT)),
        ),
        (
            "V6_vol_missing_drop_w20",
            "sync_na(jp_equity_jpy)",
            MetricSpec(InputKind.PRICES, ReturnKind.SIMPLE, 20, 20, 252, 1, False, MissingPolicy.DROP_PAIR_BEFORE_RETURNS, VolatilityUnit.PERCENT),
            lambda: metrics_pandas.compute_volatility(sync_na.jp_equity_jpy, MetricSpec(InputKind.PRICES, ReturnKind.SIMPLE, 20, 20, 252, 1, False, MissingPolicy.DROP_PAIR_BEFORE_RETURNS, VolatilityUnit.PERCENT)),
            lambda: gs_quant_adapter.compute_volatility(sync_na.jp_equity_jpy, MetricSpec(InputKind.PRICES, ReturnKind.SIMPLE, 20, 20, 252, 1, False, MissingPolicy.DROP_PAIR_BEFORE_RETURNS, VolatilityUnit.PERCENT)),
        ),
        # --- Correlation ---
        (
            "C1_corr_prices_simple_w20",
            "clean(jp, bench)",
            MetricSpec(InputKind.PRICES, ReturnKind.SIMPLE, 20, 20, 252, 1, False, MissingPolicy.RAISE),
            lambda: metrics_pandas.compute_correlation(clean.jp_equity_jpy, clean.benchmark_jpy, MetricSpec(InputKind.PRICES, ReturnKind.SIMPLE, 20, 20, 252, 1, False, MissingPolicy.RAISE)),
            lambda: gs_quant_adapter.compute_correlation(clean.jp_equity_jpy, clean.benchmark_jpy, MetricSpec(InputKind.PRICES, ReturnKind.SIMPLE, 20, 20, 252, 1, False, MissingPolicy.RAISE)),
        ),
        (
            "C2_corr_prices_log_w60",
            "clean(us_jpy, bench)",
            MetricSpec(InputKind.PRICES, ReturnKind.LOG, 60, 60, 252, 1, False, MissingPolicy.RAISE),
            lambda: metrics_pandas.compute_correlation(clean.us_equity_jpy, clean.benchmark_jpy, MetricSpec(InputKind.PRICES, ReturnKind.LOG, 60, 60, 252, 1, False, MissingPolicy.RAISE)),
            lambda: gs_quant_adapter.compute_correlation(clean.us_equity_jpy, clean.benchmark_jpy, MetricSpec(InputKind.PRICES, ReturnKind.LOG, 60, 60, 252, 1, False, MissingPolicy.RAISE)),
        ),
        (
            "C3_corr_returns_log_w20",
            "clean(us_jpy_ret, bench_ret)",
            MetricSpec(InputKind.RETURNS, ReturnKind.LOG, 20, 20, 252, 1, False, MissingPolicy.RAISE),
            lambda: metrics_pandas.compute_correlation(us_jpy_log_ret, bench_log_ret, MetricSpec(InputKind.RETURNS, ReturnKind.LOG, 20, 20, 252, 1, False, MissingPolicy.RAISE)),
            lambda: gs_quant_adapter.compute_correlation(us_jpy_log_ret, bench_log_ret, MetricSpec(InputKind.RETURNS, ReturnKind.LOG, 20, 20, 252, 1, False, MissingPolicy.RAISE)),
        ),
        (
            "C4_corr_prices_log_zero_mean_w20",
            "clean(jp, us_jpy)",
            MetricSpec(InputKind.PRICES, ReturnKind.LOG, 20, 20, 252, 0, True, MissingPolicy.RAISE),
            lambda: metrics_pandas.compute_correlation(clean.jp_equity_jpy, clean.us_equity_jpy, MetricSpec(InputKind.PRICES, ReturnKind.LOG, 20, 20, 252, 0, True, MissingPolicy.RAISE)),
            lambda: gs_quant_adapter.compute_correlation(clean.jp_equity_jpy, clean.us_equity_jpy, MetricSpec(InputKind.PRICES, ReturnKind.LOG, 20, 20, 252, 0, True, MissingPolicy.RAISE)),
        ),
        (
            "C5_corr_asym_holidays_aligned_w20",
            "asym_na(jp, us_jpy)",
            MetricSpec(InputKind.PRICES, ReturnKind.SIMPLE, 20, 20, 252, 1, False, MissingPolicy.DROP_PAIR_BEFORE_RETURNS),
            lambda: metrics_pandas.compute_correlation(asym_na.jp_equity_jpy, asym_na.us_equity_jpy, MetricSpec(InputKind.PRICES, ReturnKind.SIMPLE, 20, 20, 252, 1, False, MissingPolicy.DROP_PAIR_BEFORE_RETURNS)),
            lambda: gs_quant_adapter.compute_correlation(asym_na.jp_equity_jpy, asym_na.us_equity_jpy, MetricSpec(InputKind.PRICES, ReturnKind.SIMPLE, 20, 20, 252, 1, False, MissingPolicy.DROP_PAIR_BEFORE_RETURNS)),
        ),
        # --- Beta ---
        (
            "B1_beta_prices_simple_w20",
            "clean(jp, bench)",
            MetricSpec(InputKind.PRICES, ReturnKind.SIMPLE, 20, 20, 252, 1, False, MissingPolicy.RAISE),
            lambda: metrics_pandas.compute_beta(clean.jp_equity_jpy, clean.benchmark_jpy, MetricSpec(InputKind.PRICES, ReturnKind.SIMPLE, 20, 20, 252, 1, False, MissingPolicy.RAISE)),
            lambda: gs_quant_adapter.compute_beta(clean.jp_equity_jpy, clean.benchmark_jpy, MetricSpec(InputKind.PRICES, ReturnKind.SIMPLE, 20, 20, 252, 1, False, MissingPolicy.RAISE)),
        ),
        (
            "B2_beta_prices_log_w60",
            "clean(us_jpy, bench)",
            MetricSpec(InputKind.PRICES, ReturnKind.LOG, 60, 60, 252, 1, False, MissingPolicy.RAISE),
            lambda: metrics_pandas.compute_beta(clean.us_equity_jpy, clean.benchmark_jpy, MetricSpec(InputKind.PRICES, ReturnKind.LOG, 60, 60, 252, 1, False, MissingPolicy.RAISE)),
            lambda: gs_quant_adapter.compute_beta(clean.us_equity_jpy, clean.benchmark_jpy, MetricSpec(InputKind.PRICES, ReturnKind.LOG, 60, 60, 252, 1, False, MissingPolicy.RAISE)),
        ),
        (
            "B3_beta_returns_simple_w20",
            "clean(jp_ret, bench_ret)",
            MetricSpec(InputKind.RETURNS, ReturnKind.SIMPLE, 20, 20, 252, 1, False, MissingPolicy.RAISE),
            lambda: metrics_pandas.compute_beta(jp_simple_ret, bench_simple_ret, MetricSpec(InputKind.RETURNS, ReturnKind.SIMPLE, 20, 20, 252, 1, False, MissingPolicy.RAISE)),
            lambda: gs_quant_adapter.compute_beta(jp_simple_ret, bench_simple_ret, MetricSpec(InputKind.RETURNS, ReturnKind.SIMPLE, 20, 20, 252, 1, False, MissingPolicy.RAISE)),
        ),
        (
            "B4_beta_ramp_w20_min10",
            "clean(us_jpy, bench)",
            MetricSpec(InputKind.PRICES, ReturnKind.SIMPLE, 20, 10, 252, 1, False, MissingPolicy.RAISE),
            lambda: metrics_pandas.compute_beta(clean.us_equity_jpy, clean.benchmark_jpy, MetricSpec(InputKind.PRICES, ReturnKind.SIMPLE, 20, 10, 252, 1, False, MissingPolicy.RAISE)),
            lambda: gs_quant_adapter.compute_beta(clean.us_equity_jpy, clean.benchmark_jpy, MetricSpec(InputKind.PRICES, ReturnKind.SIMPLE, 20, 10, 252, 1, False, MissingPolicy.RAISE)),
        ),
        (
            "B5_beta_asym_holidays_aligned_w20",
            "asym_na(jp, bench)",
            MetricSpec(InputKind.PRICES, ReturnKind.SIMPLE, 20, 20, 252, 1, False, MissingPolicy.DROP_PAIR_BEFORE_RETURNS),
            lambda: metrics_pandas.compute_beta(asym_na.jp_equity_jpy, asym_na.benchmark_jpy, MetricSpec(InputKind.PRICES, ReturnKind.SIMPLE, 20, 20, 252, 1, False, MissingPolicy.DROP_PAIR_BEFORE_RETURNS)),
            lambda: gs_quant_adapter.compute_beta(asym_na.jp_equity_jpy, asym_na.benchmark_jpy, MetricSpec(InputKind.PRICES, ReturnKind.SIMPLE, 20, 20, 252, 1, False, MissingPolicy.DROP_PAIR_BEFORE_RETURNS)),
        ),
    ]

    # Phase 2: Computation layer under strict network block and zero GS auth
    rows: list[ComparisonRow] = []
    with block_network():
        gs_version = gs_quant_adapter.get_gs_quant_version()
        gs_quant_adapter.assert_no_active_gs_session()
        for case_id, ds_label, _spec, fn_pd, fn_gs in cases:
            pd_res = fn_pd()
            gs_res = fn_gs()
            rows.append(_compare_results(case_id, ds_label, pd_res, gs_res))
        gs_quant_adapter.assert_no_active_gs_session()

        # Diagnostic (non-aligned raw 1.6.35 beta vs paired pandas on asymmetric JP/US holidays)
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
    header = "| Case | Metric | Input | Ret | W/Min | Ann | ddof/0m | Missing | Unit | N | Max Abs Error | Result |"
    sep = "| --- | --- | --- | --- | --- | --- | --- | --- | --- | ---: | ---: | --- |"
    print(header)
    print(sep)
    for r in rows:
        s = r.spec
        unit = s.volatility_unit.value if r.metric == "volatility" else "ratio"
        ddof_str = f"{s.ddof}/{'0m' if s.assume_zero_mean else 'mean'}"
        status = "PASS" if r.passed else "FAIL"
        print(
            f"| {r.case_id} | {r.metric} | {s.input_kind.value} | {s.return_kind.value} "
            f"| {s.window}/{s.min_periods} | {s.annualization_factor} | {ddof_str} "
            f"| {s.missing_policy.value} | {unit} | {r.n_points} | {r.max_abs_error:.3e} | {status} |"
        )
    print()
    passed_count = sum(1 for r in rows if r.passed)
    overall_max = max(r.max_abs_error for r in rows)
    print(f"Summary: {passed_count}/{len(rows)} PASS, overall max abs error = {overall_max:.3e}")
    print(
        f"Diagnostic (gs-quant=={gs_version} raw unaligned asymmetric-holiday beta vs paired pandas): "
        f"max abs diff = {raw_asym_beta_diff:.6f} (confirms pre-alignment is required in 1.6.35)"
    )
    return 0 if passed_count == len(rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())
