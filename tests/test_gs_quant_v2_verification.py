"""Cross-version GS Quant verification tests (1.6.35 vs 2.5.1+ on Python 3.12)."""

from __future__ import annotations

import pandas as pd
import pytest

from risklens import gs_quant_adapter, metrics_pandas
from risklens.network_guard import block_network
from risklens.risk_metrics import compute_rolling_max_drawdown
from risklens.specs import InputKind, MetricSpec
from risklens.synthetic import generate_synthetic_market


def test_max_drawdown_1_6_35_bug_vs_2_5_1_window_contained_agreement() -> None:
    """Verify GS Quant 1.6.35 out-of-window peak bug (-1/3) vs 2.5.1+ exact agreement (0.0)
    with RiskLens compute_rolling_max_drawdown.
    """
    dates = pd.bdate_range("2026-01-05", periods=5)
    # Window=3 ending on day 4 contains [80, 90, 95] (monotonically rising => in-window MDD = 0.0).
    prices = pd.Series([100.0, 120.0, 80.0, 90.0, 95.0], index=dates)
    rl_mdd = compute_rolling_max_drawdown(prices, window=3)

    with block_network():
        version = gs_quant_adapter.get_gs_quant_version()
        gs_mdd = gs_quant_adapter.compute_raw_max_drawdown_for_diagnostic(prices, window=3)

    assert rl_mdd.iloc[-1] == pytest.approx(0.0, abs=1e-12)
    if version.startswith("1."):
        # 1.6.35 compares trough 80 against out-of-window peak 120 => -1/3
        assert gs_mdd.iloc[-1] == pytest.approx(80.0 / 120.0 - 1.0, abs=1e-12)
    else:
        # 2.5.1+ _max_drawdown_in_window matches RiskLens window-contained MDD across full series
        assert gs_mdd.index.equals(rl_mdd.index)
        assert float((gs_mdd - rl_mdd).abs().max()) <= 1e-12

        clean = generate_synthetic_market(periods=120, seed=20261226)
        rl_syn = compute_rolling_max_drawdown(clean.us_equity_jpy, window=30)
        with block_network():
            gs_syn = gs_quant_adapter.compute_raw_max_drawdown_for_diagnostic(
                clean.us_equity_jpy, window=30
            )
        assert gs_syn.index.equals(rl_syn.index)
        assert float((gs_syn - rl_syn).abs().max()) <= 1e-12


def test_constant_benchmark_beta_masking_across_versions() -> None:
    """Verify RiskLens always masks constant-benchmark beta to NaN, and GS Quant 2.5.1+ agrees."""
    dates = pd.bdate_range("2025-01-06", periods=40)
    clean = generate_synthetic_market(periods=40, seed=99)
    # Non-zero constant return (+0.1% daily) triggers float rounding noise in rolling var()
    const_bench_ret = pd.Series(0.001, index=dates[1:])
    spec_ret = MetricSpec(input_kind=InputKind.RETURNS, window=15, min_periods=15)
    asset_ret = metrics_pandas.compute_returns(clean.jp_equity_jpy, spec_ret.return_kind).dropna()

    pd_beta = metrics_pandas.compute_beta(asset_ret, const_bench_ret, spec_ret).values
    assert pd_beta.isna().all()

    with block_network():
        version = gs_quant_adapter.get_gs_quant_version()
        gs_beta = gs_quant_adapter.compute_beta(asset_ret, const_bench_ret, spec_ret).values

    if not version.startswith("1."):
        assert gs_beta.isna().all()
