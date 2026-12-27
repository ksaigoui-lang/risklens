"""Offline comparison, isolation, and non-fallback tests for RiskLens vs GS Quant."""

from __future__ import annotations

import ast
import builtins
import math
import os
import socket
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from risklens import gs_quant_adapter, metrics_pandas
from risklens.network_guard import NetworkBlockedError, block_network
from risklens.specs import (
    InputKind,
    MetricSpec,
    MissingPolicy,
    ReturnKind,
    VolatilityUnit,
)
from risklens.synthetic import (
    generate_synthetic_market,
    inject_asymmetric_jp_us_holidays,
    inject_synchronized_missing,
)

TOLERANCE = 1e-12
REPO_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def synthetic_clean():
    return generate_synthetic_market(periods=260, seed=20261226)


@pytest.fixture(scope="module")
def synthetic_sync_na(synthetic_clean):
    return inject_synchronized_missing(synthetic_clean)


@pytest.fixture(scope="module")
def synthetic_asym_na(synthetic_clean):
    return inject_asymmetric_jp_us_holidays(synthetic_clean)


def _assert_aligned_equal(pd_series: pd.Series, gs_series: pd.Series, tol: float = TOLERANCE) -> float:
    assert pd_series.index.equals(gs_series.index), "Index mismatch between pandas and GS Quant"
    assert pd_series.isna().equals(gs_series.isna()), "NaN mask mismatch between pandas and GS Quant"
    valid = ~pd_series.isna()
    max_diff = float((pd_series[valid] - gs_series[valid]).abs().max()) if valid.any() else 0.0
    assert max_diff <= tol, f"Max absolute error {max_diff:.3e} exceeded tolerance {tol:.1e}"
    return max_diff


# ---------------------------------------------------------------------------
# 1. Independent pandas self-verification (no gs_quant involved)
# ---------------------------------------------------------------------------


def test_pandas_analytical_identities() -> None:
    """Verify independent pandas engine against exact closed-form identities."""
    dates = pd.bdate_range("2025-01-06", periods=60)
    rng = np.random.default_rng(123)
    base_ret = pd.Series(rng.normal(0.0005, 0.01, len(dates)), index=dates)

    # Scaled returns: y = 1.75 * x + 0.001 => beta = 1.75, corr = +1.0
    pos_scaled = 1.75 * base_ret + 0.001
    neg_scaled = -0.60 * base_ret + 0.002

    spec_ret = MetricSpec(
        input_kind=InputKind.RETURNS,
        return_kind=ReturnKind.SIMPLE,
        window=20,
        min_periods=20,
        annualization_factor=252,
        ddof=1,
        assume_zero_mean=False,
        missing_policy=MissingPolicy.RAISE,
        volatility_unit=VolatilityUnit.DECIMAL,
    )

    corr_pos = metrics_pandas.compute_correlation(pos_scaled, base_ret, spec_ret).values
    corr_neg = metrics_pandas.compute_correlation(neg_scaled, base_ret, spec_ret).values
    beta_pos = metrics_pandas.compute_beta(pos_scaled, base_ret, spec_ret).values
    beta_neg = metrics_pandas.compute_beta(neg_scaled, base_ret, spec_ret).values

    assert float((corr_pos - 1.0).abs().max()) <= 1e-12
    assert float((corr_neg + 1.0).abs().max()) <= 1e-12
    assert float((beta_pos - 1.75).abs().max()) <= 1e-12
    assert float((beta_neg + 0.60).abs().max()) <= 1e-12

    # Unit scaling check: percent == 100 * decimal
    vol_dec = metrics_pandas.compute_volatility(base_ret, spec_ret).values
    spec_pct = MetricSpec(
        input_kind=InputKind.RETURNS,
        return_kind=ReturnKind.SIMPLE,
        window=20,
        min_periods=20,
        annualization_factor=252,
        ddof=1,
        assume_zero_mean=False,
        missing_policy=MissingPolicy.RAISE,
        volatility_unit=VolatilityUnit.PERCENT,
    )
    vol_pct = metrics_pandas.compute_volatility(base_ret, spec_pct).values
    assert float((vol_pct - vol_dec * 100.0).abs().max()) <= 1e-12

    # Constant return => volatility == 0, beta vs constant benchmark == NaN
    const_ret = pd.Series(0.001, index=dates)
    vol_const = metrics_pandas.compute_volatility(const_ret, spec_ret).values
    assert float(vol_const.abs().max()) == 0.0
    beta_const_bench = metrics_pandas.compute_beta(base_ret, const_ret, spec_ret).values
    assert beta_const_bench.isna().all()


def test_pandas_ddof_vs_zero_mean_volatility() -> None:
    """Verify exact N-1 sample std vs N zero-mean RMS relationship."""
    dates = pd.bdate_range("2025-01-06", periods=40)
    r = pd.Series(np.linspace(-0.01, 0.02, len(dates)), index=dates)
    w = 20
    spec_sample = MetricSpec(
        input_kind=InputKind.RETURNS,
        window=w,
        min_periods=w,
        annualization_factor=252,
        ddof=1,
        assume_zero_mean=False,
        volatility_unit=VolatilityUnit.DECIMAL,
    )
    spec_rms = MetricSpec(
        input_kind=InputKind.RETURNS,
        window=w,
        min_periods=w,
        annualization_factor=252,
        ddof=0,
        assume_zero_mean=True,
        volatility_unit=VolatilityUnit.DECIMAL,
    )
    v_sample = metrics_pandas.compute_volatility(r, spec_sample).values
    v_rms = metrics_pandas.compute_volatility(r, spec_rms).values

    # Check last window directly against numpy definitions
    last_w = r.iloc[-w:].to_numpy()
    expected_sample = math.sqrt(np.sum((last_w - last_w.mean()) ** 2) / (w - 1)) * math.sqrt(252)
    expected_rms = math.sqrt(np.sum(last_w**2) / w) * math.sqrt(252)
    assert abs(v_sample.iloc[-1] - expected_sample) <= 1e-14
    assert abs(v_rms.iloc[-1] - expected_rms) <= 1e-14
    assert not np.isclose(v_sample.iloc[-1], v_rms.iloc[-1])


def test_pandas_missing_policy_raise_rejects_nans(synthetic_asym_na) -> None:
    spec = MetricSpec(missing_policy=MissingPolicy.RAISE)
    with pytest.raises(ValueError, match="NaN"):
        metrics_pandas.compute_volatility(synthetic_asym_na.jp_equity_jpy, spec)
    with pytest.raises(ValueError, match="NaN"):
        metrics_pandas.compute_correlation(
            synthetic_asym_na.jp_equity_jpy, synthetic_asym_na.benchmark_jpy, spec
        )
    with pytest.raises(ValueError, match="NaN"):
        metrics_pandas.compute_beta(
            synthetic_asym_na.jp_equity_jpy, synthetic_asym_na.benchmark_jpy, spec
        )


# ---------------------------------------------------------------------------
# 2. Network guard & zero-GS-authentication verification
# ---------------------------------------------------------------------------


def test_network_guard_blocks_outbound_calls() -> None:
    with block_network():
        with pytest.raises(NetworkBlockedError):
            socket.getaddrinfo("api.marquee.gs.com", 443)
        with pytest.raises(NetworkBlockedError):
            socket.create_connection(("api.marquee.gs.com", 443), timeout=1)
        with pytest.raises(NetworkBlockedError):
            urllib.request.urlopen("https://api.marquee.gs.com")


def test_auth_required_gs_quant_function_fails_without_session(synthetic_clean) -> None:
    """Confirm GS Quant functions requiring Marquee data fail cleanly offline without auth."""
    with block_network():
        gs_quant_adapter.assert_no_active_gs_session()
        with pytest.raises(Exception) as exc_info:
            gs_quant_adapter.probe_auth_required_sharpe_ratio(
                synthetic_clean.jp_equity_jpy, window=20
            )
        assert type(exc_info.value).__name__ == "MqUninitialisedError"


# ---------------------------------------------------------------------------
# 3. GS Quant vs Independent Pandas comparison (network blocked, no GS auth)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "spec",
    [
        MetricSpec(InputKind.PRICES, ReturnKind.SIMPLE, 20, 20, 252, 1, False, MissingPolicy.RAISE, VolatilityUnit.PERCENT),
        MetricSpec(InputKind.PRICES, ReturnKind.SIMPLE, 20, 20, 252, 1, False, MissingPolicy.RAISE, VolatilityUnit.DECIMAL),
        MetricSpec(InputKind.PRICES, ReturnKind.LOG, 60, 60, 252, 1, False, MissingPolicy.RAISE, VolatilityUnit.PERCENT),
        MetricSpec(InputKind.PRICES, ReturnKind.LOG, 20, 20, 252, 0, True, MissingPolicy.RAISE, VolatilityUnit.PERCENT),
        MetricSpec(InputKind.PRICES, ReturnKind.SIMPLE, 20, 10, 252, 1, False, MissingPolicy.RAISE, VolatilityUnit.PERCENT),
        MetricSpec(InputKind.PRICES, ReturnKind.SIMPLE, 259, 259, 252, 1, False, MissingPolicy.RAISE, VolatilityUnit.DECIMAL),
        MetricSpec(InputKind.RETURNS, ReturnKind.SIMPLE, 20, 20, 252, 1, False, MissingPolicy.RAISE, VolatilityUnit.DECIMAL),
        MetricSpec(InputKind.RETURNS, ReturnKind.LOG, 20, 20, 252, 0, True, MissingPolicy.RAISE, VolatilityUnit.PERCENT),
    ],
)
def test_volatility_matches_gs_quant_offline(synthetic_clean, spec: MetricSpec) -> None:
    series = (
        synthetic_clean.us_equity_jpy
        if spec.input_kind == InputKind.PRICES
        else metrics_pandas.compute_returns(synthetic_clean.us_equity_jpy, spec.return_kind).dropna()
    )
    for key in list(os.environ):
        if key.startswith("GS_"):
            del os.environ[key]

    with block_network():
        gs_quant_adapter.assert_no_active_gs_session()
        pd_res = metrics_pandas.compute_volatility(series, spec)
        gs_res = gs_quant_adapter.compute_volatility(series, spec)
        gs_quant_adapter.assert_no_active_gs_session()

    assert pd_res.unit == gs_res.unit == spec.volatility_unit.value
    _assert_aligned_equal(pd_res.values, gs_res.values)


@pytest.mark.parametrize(
    "spec",
    [
        MetricSpec(InputKind.PRICES, ReturnKind.SIMPLE, 20, 20, 252, 1, False, MissingPolicy.RAISE),
        MetricSpec(InputKind.PRICES, ReturnKind.LOG, 60, 60, 252, 1, False, MissingPolicy.RAISE),
        MetricSpec(InputKind.PRICES, ReturnKind.LOG, 20, 20, 252, 0, True, MissingPolicy.RAISE),
        MetricSpec(InputKind.PRICES, ReturnKind.SIMPLE, 20, 10, 252, 1, False, MissingPolicy.RAISE),
        MetricSpec(InputKind.PRICES, ReturnKind.SIMPLE, 259, 259, 252, 1, False, MissingPolicy.RAISE),
        MetricSpec(InputKind.RETURNS, ReturnKind.SIMPLE, 20, 20, 252, 1, False, MissingPolicy.RAISE),
        MetricSpec(InputKind.RETURNS, ReturnKind.LOG, 20, 20, 252, 0, True, MissingPolicy.RAISE),
    ],
)
def test_correlation_matches_gs_quant_offline(synthetic_clean, spec: MetricSpec) -> None:
    if spec.input_kind == InputKind.PRICES:
        x, y = synthetic_clean.jp_equity_jpy, synthetic_clean.us_equity_jpy
    else:
        x = metrics_pandas.compute_returns(synthetic_clean.jp_equity_jpy, spec.return_kind).dropna()
        y = metrics_pandas.compute_returns(synthetic_clean.us_equity_jpy, spec.return_kind).dropna()

    with block_network():
        gs_quant_adapter.assert_no_active_gs_session()
        pd_res = metrics_pandas.compute_correlation(x, y, spec)
        gs_res = gs_quant_adapter.compute_correlation(x, y, spec)
        gs_quant_adapter.assert_no_active_gs_session()

    assert pd_res.unit == gs_res.unit == "ratio"
    _assert_aligned_equal(pd_res.values, gs_res.values)


@pytest.mark.parametrize(
    "spec",
    [
        MetricSpec(InputKind.PRICES, ReturnKind.SIMPLE, 20, 20, 252, 1, False, MissingPolicy.RAISE),
        MetricSpec(InputKind.PRICES, ReturnKind.LOG, 60, 60, 252, 1, False, MissingPolicy.RAISE),
        MetricSpec(InputKind.PRICES, ReturnKind.SIMPLE, 20, 10, 252, 1, False, MissingPolicy.RAISE),
        MetricSpec(InputKind.PRICES, ReturnKind.SIMPLE, 259, 259, 252, 1, False, MissingPolicy.RAISE),
        MetricSpec(InputKind.RETURNS, ReturnKind.SIMPLE, 20, 20, 252, 1, False, MissingPolicy.RAISE),
        MetricSpec(InputKind.RETURNS, ReturnKind.LOG, 20, 20, 252, 1, False, MissingPolicy.RAISE),
    ],
)
def test_beta_matches_gs_quant_offline(synthetic_clean, spec: MetricSpec) -> None:
    if spec.input_kind == InputKind.PRICES:
        a, b = synthetic_clean.jp_equity_jpy, synthetic_clean.benchmark_jpy
    else:
        a = metrics_pandas.compute_returns(synthetic_clean.jp_equity_jpy, spec.return_kind).dropna()
        b = metrics_pandas.compute_returns(synthetic_clean.benchmark_jpy, spec.return_kind).dropna()

    with block_network():
        gs_quant_adapter.assert_no_active_gs_session()
        pd_res = metrics_pandas.compute_beta(a, b, spec)
        gs_res = gs_quant_adapter.compute_beta(a, b, spec)
        gs_quant_adapter.assert_no_active_gs_session()

    assert pd_res.unit == gs_res.unit == "ratio"
    _assert_aligned_equal(pd_res.values, gs_res.values)


def test_missing_values_sync_and_asymmetric_aligned_match(synthetic_sync_na, synthetic_asym_na) -> None:
    """Verify exact agreement when missing dates (including JP/US holiday mismatch) are aligned explicitly."""
    spec = MetricSpec(
        input_kind=InputKind.PRICES,
        return_kind=ReturnKind.SIMPLE,
        window=20,
        min_periods=20,
        annualization_factor=252,
        ddof=1,
        assume_zero_mean=False,
        missing_policy=MissingPolicy.DROP_PAIR_BEFORE_RETURNS,
        volatility_unit=VolatilityUnit.PERCENT,
    )

    with block_network():
        _assert_aligned_equal(
            metrics_pandas.compute_volatility(synthetic_sync_na.jp_equity_jpy, spec).values,
            gs_quant_adapter.compute_volatility(synthetic_sync_na.jp_equity_jpy, spec).values,
        )
        _assert_aligned_equal(
            metrics_pandas.compute_correlation(
                synthetic_asym_na.jp_equity_jpy, synthetic_asym_na.us_equity_jpy, spec
            ).values,
            gs_quant_adapter.compute_correlation(
                synthetic_asym_na.jp_equity_jpy, synthetic_asym_na.us_equity_jpy, spec
            ).values,
        )
        _assert_aligned_equal(
            metrics_pandas.compute_beta(
                synthetic_asym_na.jp_equity_jpy, synthetic_asym_na.benchmark_jpy, spec
            ).values,
            gs_quant_adapter.compute_beta(
                synthetic_asym_na.jp_equity_jpy, synthetic_asym_na.benchmark_jpy, spec
            ).values,
        )


def test_gs_quant_1_6_35_raw_unaligned_beta_discrepancy_documented(synthetic_asym_na) -> None:
    """Document the known gs-quant==1.6.35 raw asymmetric-NaN beta bug and confirm its fix in >=2.5.1."""
    with block_network():
        version = gs_quant_adapter.get_gs_quant_version()
        raw_gs = gs_quant_adapter.compute_raw_unaligned_beta_for_diagnostic(
            synthetic_asym_na.jp_equity_jpy,
            synthetic_asym_na.benchmark_jpy,
            window=20,
        )
        spec_aligned = MetricSpec(
            input_kind=InputKind.PRICES,
            return_kind=ReturnKind.SIMPLE,
            window=20,
            min_periods=20,
            missing_policy=MissingPolicy.DROP_PAIR_BEFORE_RETURNS,
        )
        paired_pd = metrics_pandas.compute_beta(
            synthetic_asym_na.jp_equity_jpy,
            synthetic_asym_na.benchmark_jpy,
            spec_aligned,
        ).values

    common = raw_gs.dropna().index.intersection(paired_pd.dropna().index)
    max_diff = float((raw_gs.loc[common] - paired_pd.loc[common]).abs().max())
    if version.startswith("1."):
        # In 1.6.35, raw unaligned NaNs produce material discrepancy (~0.775) due to mismatched cov/var dates.
        assert max_diff > 0.01
    else:
        # In 2.5.1+, upstream _paired_returns() pre-aligns common non-NaN dates before returns().
        assert max_diff <= TOLERANCE


# ---------------------------------------------------------------------------
# 4. Architecture isolation & NO silent fallback guarantees
# ---------------------------------------------------------------------------


def test_gs_quant_imports_confined_to_adapter_module() -> None:
    """Verify via AST that NO Python file in src/, scripts/, or tests/ imports gs_quant except gs_quant_adapter.py."""
    offenders: list[str] = []
    scan_dirs = [REPO_ROOT / "src", REPO_ROOT / "scripts", REPO_ROOT / "tests"]

    for root in scan_dirs:
        for py_file in sorted(root.rglob("*.py")):
            tree = ast.parse(py_file.read_text(encoding="utf-8"))
            imports_gs = False
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        if alias.name == "gs_quant" or alias.name.startswith("gs_quant."):
                            imports_gs = True
                elif isinstance(node, ast.ImportFrom):
                    if node.module and (node.module == "gs_quant" or node.module.startswith("gs_quant.")):
                        imports_gs = True
            if imports_gs and py_file.name != "gs_quant_adapter.py":
                offenders.append(str(py_file.relative_to(REPO_ROOT)))

    assert offenders == [], f"Unexpected gs_quant imports outside adapter: {offenders}"


def test_no_silent_fallback_when_gs_quant_missing(monkeypatch: pytest.MonkeyPatch, synthetic_clean) -> None:
    """If gs_quant cannot be imported, adapter MUST raise GsQuantUnavailableError (never fall back)."""
    real_import = builtins.__import__

    def _fail_gs_import(name: str, *args: Any, **kwargs: Any) -> Any:
        if name == "gs_quant" or name.startswith("gs_quant."):
            raise ImportError("Simulated missing gs_quant package")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _fail_gs_import)
    spec = MetricSpec()

    with pytest.raises(gs_quant_adapter.GsQuantUnavailableError):
        gs_quant_adapter.compute_volatility(synthetic_clean.jp_equity_jpy, spec)
    with pytest.raises(gs_quant_adapter.GsQuantUnavailableError):
        gs_quant_adapter.compute_correlation(
            synthetic_clean.jp_equity_jpy, synthetic_clean.benchmark_jpy, spec
        )
    with pytest.raises(gs_quant_adapter.GsQuantUnavailableError):
        gs_quant_adapter.compute_beta(
            synthetic_clean.jp_equity_jpy, synthetic_clean.benchmark_jpy, spec
        )


def test_no_silent_fallback_on_gs_quant_runtime_error(monkeypatch: pytest.MonkeyPatch, synthetic_clean) -> None:
    """If gs_quant raises at runtime, adapter MUST raise GsQuantExecutionError (never fall back)."""
    real_handles = gs_quant_adapter._load_gs_quant()

    class _BrokenEconometrics:
        def volatility(self, *args: Any, **kwargs: Any) -> Any:
            raise RuntimeError("Simulated gs_quant volatility failure")

        def correlation(self, *args: Any, **kwargs: Any) -> Any:
            raise RuntimeError("Simulated gs_quant correlation failure")

        def beta(self, *args: Any, **kwargs: Any) -> Any:
            raise RuntimeError("Simulated gs_quant beta failure")

    broken_handles = gs_quant_adapter._GsQuantHandles(
        version=real_handles.version,
        session_cls=real_handles.session_cls,
        econometrics=_BrokenEconometrics(),
        Window=real_handles.Window,
        Returns=real_handles.Returns,
        SeriesType=real_handles.SeriesType,
    )
    monkeypatch.setattr(gs_quant_adapter, "_load_gs_quant", lambda: broken_handles)
    spec = MetricSpec()

    with pytest.raises(gs_quant_adapter.GsQuantExecutionError):
        gs_quant_adapter.compute_volatility(synthetic_clean.jp_equity_jpy, spec)
    with pytest.raises(gs_quant_adapter.GsQuantExecutionError):
        gs_quant_adapter.compute_correlation(
            synthetic_clean.jp_equity_jpy, synthetic_clean.benchmark_jpy, spec
        )
    with pytest.raises(gs_quant_adapter.GsQuantExecutionError):
        gs_quant_adapter.compute_beta(
            synthetic_clean.jp_equity_jpy, synthetic_clean.benchmark_jpy, spec
        )


def test_no_silent_fallback_on_unsupported_spec(synthetic_clean) -> None:
    """Specs unsupported by gs-quant==1.6.35 must raise GsQuantUnsupportedSpecError."""
    spec_ddof0_mean = MetricSpec(ddof=0, assume_zero_mean=False)
    with pytest.raises(gs_quant_adapter.GsQuantUnsupportedSpecError):
        gs_quant_adapter.compute_volatility(synthetic_clean.jp_equity_jpy, spec_ddof0_mean)
    with pytest.raises(gs_quant_adapter.GsQuantUnsupportedSpecError):
        gs_quant_adapter.compute_correlation(
            synthetic_clean.jp_equity_jpy, synthetic_clean.benchmark_jpy, spec_ddof0_mean
        )
    with pytest.raises(gs_quant_adapter.GsQuantUnsupportedSpecError):
        gs_quant_adapter.compute_beta(
            synthetic_clean.jp_equity_jpy, synthetic_clean.benchmark_jpy, spec_ddof0_mean
        )

    spec_beta_small_min = MetricSpec(window=20, min_periods=3)
    with pytest.raises(gs_quant_adapter.GsQuantUnsupportedSpecError):
        gs_quant_adapter.compute_beta(
            synthetic_clean.jp_equity_jpy, synthetic_clean.benchmark_jpy, spec_beta_small_min
        )
