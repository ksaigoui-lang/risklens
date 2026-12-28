"""Verification, GS Quant comparison, and trap-reproduction tests for Task 1 distillation."""

from __future__ import annotations

import builtins
import math
import os
from typing import Any

import numpy as np
import pandas as pd
import pytest

from risklens import gs_quant_adapter, metrics_pandas
from risklens.network_guard import block_network
from risklens.specs import (
    ExponentialVolatilitySpec,
    InputKind,
    MetricSpec,
    MissingPolicy,
    ReturnKind,
    RollingRegressionResult,
    RollingRegressionSpec,
    VolatilityUnit,
)
from risklens.synthetic import (
    generate_synthetic_market,
    inject_asymmetric_jp_us_holidays,
    inject_synchronized_missing,
)

TOLERANCE = 1e-12


@pytest.fixture(scope="module")
def synthetic_clean():
    return generate_synthetic_market(periods=260, seed=20261226)


@pytest.fixture(scope="module")
def synthetic_sync_na(synthetic_clean):
    return inject_synchronized_missing(synthetic_clean)


@pytest.fixture(scope="module")
def synthetic_asym_na(synthetic_clean):
    return inject_asymmetric_jp_us_holidays(synthetic_clean)


def _assert_series_equal(a: pd.Series, b: pd.Series, tol: float = TOLERANCE) -> float:
    assert a.index.equals(b.index), f"Index mismatch: {a.index[:3]} vs {b.index[:3]}"
    assert a.isna().equals(b.isna()), "NaN mask mismatch"
    valid = ~a.isna()
    max_diff = float((a[valid] - b[valid]).abs().max()) if valid.any() else 0.0
    assert max_diff <= tol, f"Max abs error {max_diff:.3e} > {tol:.1e}"
    return max_diff


def _assert_regression_equal(
    pd_res: RollingRegressionResult,
    gs_res: RollingRegressionResult,
    tol: float = TOLERANCE,
) -> None:
    assert pd_res.predictor_names == gs_res.predictor_names
    if pd_res.spec.fit_intercept:
        assert pd_res.intercept is not None and gs_res.intercept is not None
        _assert_series_equal(pd_res.intercept, gs_res.intercept, tol)
        _assert_series_equal(pd_res.coefficient(0), gs_res.coefficient(0), tol)
    else:
        assert pd_res.intercept is None and gs_res.intercept is None
        with pytest.raises(KeyError):
            pd_res.coefficient(0)

    for idx, name in enumerate(pd_res.predictor_names, start=1):
        _assert_series_equal(pd_res.coefficients[name], gs_res.coefficients[name], tol)
        _assert_series_equal(pd_res.coefficient(idx), gs_res.coefficient(idx), tol)

    _assert_series_equal(pd_res.r_squared, gs_res.r_squared, tol)
    _assert_series_equal(pd_res.fitted_values, gs_res.fitted_values, tol)
    _assert_series_equal(
        pd_res.standard_deviation_of_errors, gs_res.standard_deviation_of_errors, tol
    )


# ---------------------------------------------------------------------------
# 1. Analytical closed-form verification (検算例) without GS Quant
# ---------------------------------------------------------------------------


def test_exponential_volatility_exact_closed_form_verification() -> None:
    """検算例: 3期リターン [0.01, -0.02, 0.04], decay=0.80, 年率252
    t=1 (2点): 重み [0.8, 0.2], 平均 0.004, S_1=0.000144, 1-sum(w^2)=0.32
      => 分散 = 0.00045, 日次標準偏差 = 0.015*sqrt(2), 年率% = 9*sqrt(14)% ≈ 33.67491648%
    t=2 (3点): 重み [0.64, 0.16, 0.20], 平均 0.0112, S_2=0.00032256, 1-sum(w^2)=0.5248
      => 分散 = 0.00032256 / 0.5248
    """
    dates = pd.bdate_range("2025-01-06", periods=3)
    returns = pd.Series([0.01, -0.02, 0.04], index=dates, name="ret")
    spec = ExponentialVolatilitySpec(
        decay=0.80,
        input_kind=InputKind.RETURNS,
        min_periods=2,
        annualization_factor=252,
        volatility_unit=VolatilityUnit.PERCENT,
    )
    res = metrics_pandas.compute_exponential_volatility(returns, spec)

    expected_step1 = 9.0 * math.sqrt(14.0)  # exact closed form: 33.67491648096547...
    expected_step2 = math.sqrt(0.00032256 / 0.5248) * math.sqrt(252.0) * 100.0

    assert len(res.values) == 2
    assert res.values.iloc[0] == pytest.approx(expected_step1, abs=1e-12)
    assert res.values.iloc[1] == pytest.approx(expected_step2, abs=1e-12)

    # Independent cross-check against pandas native ewm(alpha=0.2, adjust=False).std()
    pd_ewm_ref = returns.ewm(alpha=0.20, adjust=False).std().iloc[1:] * math.sqrt(252.0) * 100.0
    _assert_series_equal(res.values, pd_ewm_ref, tol=1e-12)

    # Constant returns must yield exact 0.0 without negative-variance cancellation noise
    const_ret = pd.Series([0.005, 0.005, 0.005, 0.005], index=pd.bdate_range("2025-01-06", periods=4))
    const_res = metrics_pandas.compute_exponential_volatility(const_ret, spec)
    assert (const_res.values == 0.0).all()


def test_rolling_linear_regression_exact_multifactor_recovery_and_beta_identity() -> None:
    """検算例1: y = 0.0005 + 0.65*x1 + 0.35*x2 + 0.50*x3 (無雑音) => 係数完全復元, R^2=1.0, 誤差標準偏差=0.0
    検算例2: 単回帰 (K=1, fit_intercept=True) の傾き == compute_beta, R^2 == compute_correlation^2
    """
    dates = pd.bdate_range("2025-01-06", periods=50)
    rng = np.random.default_rng(2026)
    x1 = pd.Series(rng.normal(0.0, 0.012, 50), index=dates, name="jp_eq")
    x2 = pd.Series(rng.normal(0.0, 0.015, 50), index=dates, name="us_eq")
    x3 = pd.Series(rng.normal(0.0, 0.007, 50), index=dates, name="usdjpy")
    y_exact = (0.0005 + 0.65 * x1 + 0.35 * x2 + 0.50 * x3).rename("port_jpy")

    spec_3f = RollingRegressionSpec(window=15, fit_intercept=True, input_kind=InputKind.RETURNS)
    res_3f = metrics_pandas.compute_rolling_linear_regression([x1, x2, x3], y_exact, spec_3f)

    assert len(res_3f.r_squared) == 50 - 15 + 1
    assert float((res_3f.coefficient(0) - 0.0005).abs().max()) <= 1e-14
    assert float((res_3f.coefficient(1) - 0.65).abs().max()) <= 1e-13
    assert float((res_3f.coefficient(2) - 0.35).abs().max()) <= 1e-13
    assert float((res_3f.coefficient(3) - 0.50).abs().max()) <= 1e-13
    assert float((res_3f.r_squared - 1.0).abs().max()) <= 1e-13
    assert float((res_3f.fitted_values - y_exact.iloc[14:]).abs().max()) <= 1e-14
    assert float(res_3f.standard_deviation_of_errors.abs().max()) <= 1e-14

    # 1-factor noisy regression must match compute_beta and compute_correlation**2 identically
    y_noisy = (0.0002 + 1.15 * x1 + pd.Series(rng.normal(0.0, 0.005, 50), index=dates)).rename("y")
    spec_1f = RollingRegressionSpec(window=20, fit_intercept=True, input_kind=InputKind.RETURNS)
    res_1f = metrics_pandas.compute_rolling_linear_regression(x1, y_noisy, spec_1f)

    metric_spec = MetricSpec(input_kind=InputKind.RETURNS, window=20, min_periods=20)
    beta_ref = metrics_pandas.compute_beta(y_noisy, x1, metric_spec).values
    corr_ref = metrics_pandas.compute_correlation(y_noisy, x1, metric_spec).values

    _assert_series_equal(res_1f.coefficient(1), beta_ref, tol=1e-12)
    _assert_series_equal(res_1f.r_squared, corr_ref**2, tol=1e-12)


# ---------------------------------------------------------------------------
# 2. Offline GS Quant comparison (network blocked, no GS session)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "spec",
    [
        ExponentialVolatilitySpec(0.75, InputKind.PRICES, ReturnKind.SIMPLE, 2, 252, MissingPolicy.RAISE, VolatilityUnit.PERCENT),
        ExponentialVolatilitySpec(0.94, InputKind.PRICES, ReturnKind.SIMPLE, 2, 252, MissingPolicy.RAISE, VolatilityUnit.PERCENT),
        ExponentialVolatilitySpec(0.97, InputKind.PRICES, ReturnKind.SIMPLE, 10, 252, MissingPolicy.RAISE, VolatilityUnit.DECIMAL),
        ExponentialVolatilitySpec(0.94, InputKind.PRICES, ReturnKind.LOG, 5, 252, MissingPolicy.RAISE, VolatilityUnit.PERCENT),
        ExponentialVolatilitySpec(0.90, InputKind.PRICES, ReturnKind.SIMPLE, 2, 365, MissingPolicy.RAISE, VolatilityUnit.PERCENT),
        ExponentialVolatilitySpec(0.94, InputKind.RETURNS, ReturnKind.SIMPLE, 2, 252, MissingPolicy.RAISE, VolatilityUnit.DECIMAL),
        ExponentialVolatilitySpec(0.85, InputKind.PRICES, ReturnKind.SIMPLE, 2, 252, MissingPolicy.DROP_PAIR_BEFORE_RETURNS, VolatilityUnit.PERCENT),
    ],
)
def test_exponential_volatility_matches_gs_quant_offline(
    synthetic_clean, synthetic_sync_na, spec: ExponentialVolatilitySpec
) -> None:
    for key in list(os.environ):
        if key.startswith("GS_"):
            del os.environ[key]

    if spec.missing_policy == MissingPolicy.DROP_PAIR_BEFORE_RETURNS:
        series = synthetic_sync_na.us_equity_jpy
    elif spec.input_kind == InputKind.PRICES:
        series = synthetic_clean.us_equity_jpy
    else:
        series = metrics_pandas.compute_returns(synthetic_clean.us_equity_jpy, spec.return_kind).dropna()

    with block_network():
        gs_quant_adapter.assert_no_active_gs_session()
        pd_res = metrics_pandas.compute_exponential_volatility(series, spec)
        gs_res = gs_quant_adapter.compute_exponential_volatility(series, spec)
        gs_quant_adapter.assert_no_active_gs_session()

    assert pd_res.unit == gs_res.unit == spec.volatility_unit.value
    _assert_series_equal(pd_res.values, gs_res.values)


@pytest.mark.parametrize(
    "spec,n_factors",
    [
        (RollingRegressionSpec(20, True, InputKind.RETURNS, ReturnKind.SIMPLE, MissingPolicy.RAISE, False), 1),
        (RollingRegressionSpec(20, True, InputKind.RETURNS, ReturnKind.SIMPLE, MissingPolicy.RAISE, True), 1),
        (RollingRegressionSpec(30, True, InputKind.RETURNS, ReturnKind.SIMPLE, MissingPolicy.RAISE, False), 3),
        (RollingRegressionSpec(25, False, InputKind.RETURNS, ReturnKind.SIMPLE, MissingPolicy.RAISE, False), 2),
        (RollingRegressionSpec(20, True, InputKind.PRICES, ReturnKind.SIMPLE, MissingPolicy.RAISE, False), 2),
        (RollingRegressionSpec(40, True, InputKind.PRICES, ReturnKind.LOG, MissingPolicy.RAISE, False), 3),
        (RollingRegressionSpec(25, True, InputKind.PRICES, ReturnKind.SIMPLE, MissingPolicy.DROP_PAIR_BEFORE_RETURNS, False), 2),
    ],
)
def test_rolling_linear_regression_matches_gs_quant_offline(
    synthetic_clean, synthetic_asym_na, spec: RollingRegressionSpec, n_factors: int
) -> None:
    ds = (
        synthetic_asym_na
        if spec.missing_policy == MissingPolicy.DROP_PAIR_BEFORE_RETURNS
        else synthetic_clean
    )
    if spec.input_kind == InputKind.PRICES:
        pool = [ds.benchmark_jpy, ds.us_equity_usd, ds.usdjpy]
        target = (0.5 * ds.jp_equity_jpy + 0.5 * ds.us_equity_jpy).rename("port_px")
    else:
        pool = [
            metrics_pandas.compute_returns(ds.benchmark_jpy, ReturnKind.SIMPLE).dropna(),
            metrics_pandas.compute_returns(ds.us_equity_usd, ReturnKind.SIMPLE).dropna(),
            metrics_pandas.compute_returns(ds.usdjpy, ReturnKind.SIMPLE).dropna(),
        ]
        jp_r = metrics_pandas.compute_returns(ds.jp_equity_jpy, ReturnKind.SIMPLE).dropna()
        us_jpy_r = metrics_pandas.compute_returns(ds.us_equity_jpy, ReturnKind.SIMPLE).dropna()
        target = (0.5 * jp_r + 0.5 * us_jpy_r).rename("port_ret")

    predictors: Any = pool[0] if n_factors == 1 else pool[:n_factors]

    with block_network():
        gs_quant_adapter.assert_no_active_gs_session()
        pd_res = metrics_pandas.compute_rolling_linear_regression(predictors, target, spec)
        gs_res = gs_quant_adapter.compute_rolling_linear_regression(predictors, target, spec)
        gs_quant_adapter.assert_no_active_gs_session()

    _assert_regression_equal(pd_res, gs_res)


# ---------------------------------------------------------------------------
# 3. Reproduction & Workaround tests for distilled GS Quant specification traps
# ---------------------------------------------------------------------------


def test_trap_zero_mean_correlation_off_by_one_nan_and_workaround(synthetic_clean) -> None:
    """Trap: In gs-quant==1.6.35, correlation(..., w=20, type_=PRICES, assume_zero_mean=True)
    applies ramp w.r=20 twice, turning the first valid full-window point (index[20]) into NaN.
    (Fixed in gs-quant>=2.5.1; our adapter & pandas engine always emit non-NaN at index[20]).
    """
    spec = MetricSpec(
        input_kind=InputKind.PRICES,
        return_kind=ReturnKind.SIMPLE,
        window=20,
        min_periods=20,
        ddof=0,
        assume_zero_mean=True,
    )
    with block_network():
        version = gs_quant_adapter.get_gs_quant_version()
        raw_corr = gs_quant_adapter.compute_raw_zero_mean_correlation_for_diagnostic(
            synthetic_clean.jp_equity_jpy, synthetic_clean.us_equity_jpy, window=20
        )
        safe_gs = gs_quant_adapter.compute_correlation(
            synthetic_clean.jp_equity_jpy, synthetic_clean.us_equity_jpy, spec
        ).values
        safe_pd = metrics_pandas.compute_correlation(
            synthetic_clean.jp_equity_jpy, synthetic_clean.us_equity_jpy, spec
        ).values

    first_valid_date = synthetic_clean.jp_equity_jpy.index[20]
    assert safe_gs.index[0] == first_valid_date
    assert not np.isnan(safe_gs.iloc[0])
    _assert_series_equal(safe_pd, safe_gs)

    if version.startswith("1."):
        # Confirm off-by-one leading NaN reproduces in raw 1.6.35 call
        assert raw_corr.index[0] == first_valid_date
        assert np.isnan(raw_corr.iloc[0])
    else:
        # In 2.5.1+, upstream removed the double-ramp bug
        assert not np.isnan(raw_corr.iloc[0])


def test_trap_rolling_regression_constant_predictor_intercept_drop() -> None:
    """Trap: GS Quant RollingLinearRegression calls sm.add_constant(df) with default
    has_constant='skip'. When any predictor is constant (e.g., 0.01), GS Quant silently
    omits the 1.0 intercept column and shifts predictor indices so coefficient(0) becomes
    0.005 / 0.01 = 0.5 instead of intercept 0.005, and coefficient(2) raises KeyError!
    """
    dates = pd.bdate_range("2025-01-06", periods=15)
    rng = np.random.default_rng(7)
    x_const = pd.Series(0.01, index=dates, name="const_rate")
    x_var = pd.Series(rng.normal(0.0, 0.01, 15), index=dates, name="eq_factor")
    y = (0.005 + 1.2 * x_var).rename("target")

    with block_network():
        raw_rlr = gs_quant_adapter.compute_raw_rolling_regression_for_diagnostic(
            [x_const, x_var], y, window=6, fit_intercept=True
        )
        # Raw GS Quant silently drops intercept and shifts column indices!
        assert raw_rlr.coefficient(0).iloc[-1] == pytest.approx(0.5, abs=1e-12)
        assert raw_rlr.coefficient(1).iloc[-1] == pytest.approx(1.2, abs=1e-12)
        with pytest.raises(KeyError):
            raw_rlr.coefficient(2)

        # Adapter refuses silently shifted output with explicit GsQuantUnsupportedSpecError
        spec = RollingRegressionSpec(window=6, fit_intercept=True, input_kind=InputKind.RETURNS)
        with pytest.raises(gs_quant_adapter.GsQuantUnsupportedSpecError, match="constant"):
            gs_quant_adapter.compute_rolling_linear_regression([x_const, x_var], y, spec)

    # Custom numpy SVD implementation keeps all predictor slots intact and flags rank-deficient windows with NaN
    pd_res = metrics_pandas.compute_rolling_linear_regression([x_const, x_var], y, spec)
    assert pd_res.predictor_names == ("const_rate", "eq_factor")
    assert pd_res.coefficient(0).isna().all()
    assert pd_res.coefficient(1).isna().all()
    assert pd_res.coefficient(2).isna().all()


def test_trap_exponential_volatility_zero_beta_interior_nan_and_sparse_calendar() -> None:
    """Traps in GS Quant exponential_volatility:
    (a) Docstring allows beta=0 ('0 inclusive'), yet beta=0.0 yields all-NaN output.
    (b) Interior NaN price forward-fills stale EWMA volatility onto missing dates.
    (c) Sparse calendar spacing (avg >= 2.1 days, e.g. every 3 days) crashes _get_annualization_factor.
    """
    dates = pd.bdate_range("2025-01-06", periods=15)
    px = pd.Series(100.0 + np.arange(15, dtype="float64") * 1.5, index=dates)

    with block_network():
        # (a) beta=0.0 produces all NaN in raw GS Quant
        raw_zero_beta = gs_quant_adapter.compute_raw_exponential_volatility_for_diagnostic(px, beta=0.0)
        assert raw_zero_beta.isna().all()

        # (b) Interior NaN at iloc[5] forward-fills stale volatility onto iloc[5] and iloc[6]
        px_na = px.copy()
        px_na.iloc[5] = np.nan
        raw_na = gs_quant_adapter.compute_raw_exponential_volatility_for_diagnostic(px_na, beta=0.80)
        assert not np.isnan(raw_na.iloc[5])
        assert raw_na.iloc[5] == pytest.approx(raw_na.iloc[4], abs=1e-12)
        assert raw_na.iloc[6] == pytest.approx(raw_na.iloc[4], abs=1e-12)

        # (c) Sparse calendar (3-day spacing => avg_days = 3.0 in [2.1, 6.0) dead zone) crashes raw GS Quant
        sparse_dates = pd.date_range("2025-01-06", periods=15, freq="3D")
        px_sparse = pd.Series(100.0 * np.exp(np.linspace(0.0, 0.14, 15)), index=sparse_dates)
        with pytest.raises(gs_quant_adapter.GsQuantExecutionError, match="annualization factor"):
            gs_quant_adapter.compute_raw_exponential_volatility_for_diagnostic(px_sparse, beta=0.90)

        # Workarounds: ExponentialVolatilitySpec rejects decay=0.0, handles sparse calendar via explicit
        # annualization_factor=252, and pre-drops missing prices before return calculation.
        with pytest.raises(ValueError, match="0 < decay < 1"):
            ExponentialVolatilitySpec(decay=0.0)

        spec_sparse = ExponentialVolatilitySpec(decay=0.90, annualization_factor=252)
        pd_sparse = metrics_pandas.compute_exponential_volatility(px_sparse, spec_sparse)
        gs_sparse = gs_quant_adapter.compute_exponential_volatility(px_sparse, spec_sparse)
        _assert_series_equal(pd_sparse.values, gs_sparse.values)

        spec_drop = ExponentialVolatilitySpec(
            decay=0.80, missing_policy=MissingPolicy.DROP_PAIR_BEFORE_RETURNS
        )
        pd_drop = metrics_pandas.compute_exponential_volatility(px_na, spec_drop)
        gs_drop = gs_quant_adapter.compute_exponential_volatility(px_na, spec_drop)
        assert dates[5] not in pd_drop.values.index
        _assert_series_equal(pd_drop.values, gs_drop.values)


# ---------------------------------------------------------------------------
# 4. Non-fallback guarantees for new adapter functions
# ---------------------------------------------------------------------------


def test_distilled_functions_never_fallback_silently(
    monkeypatch: pytest.MonkeyPatch, synthetic_clean
) -> None:
    real_import = builtins.__import__

    def _fail_gs_import(name: str, *args: Any, **kwargs: Any) -> Any:
        if name == "gs_quant" or name.startswith("gs_quant."):
            raise ImportError("Simulated missing gs_quant")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _fail_gs_import)

    with pytest.raises(gs_quant_adapter.GsQuantUnavailableError):
        gs_quant_adapter.compute_exponential_volatility(
            synthetic_clean.jp_equity_jpy, ExponentialVolatilitySpec()
        )

    ret_x = metrics_pandas.compute_returns(synthetic_clean.benchmark_jpy, ReturnKind.SIMPLE).dropna()
    ret_y = metrics_pandas.compute_returns(synthetic_clean.jp_equity_jpy, ReturnKind.SIMPLE).dropna()
    with pytest.raises(gs_quant_adapter.GsQuantUnavailableError):
        gs_quant_adapter.compute_rolling_linear_regression(
            ret_x, ret_y, RollingRegressionSpec(window=20)
        )


def test_distilled_functions_raise_execution_and_spec_errors(
    monkeypatch: pytest.MonkeyPatch, synthetic_clean
) -> None:
    ret_x = metrics_pandas.compute_returns(synthetic_clean.benchmark_jpy, ReturnKind.SIMPLE).dropna()
    ret_y = metrics_pandas.compute_returns(synthetic_clean.jp_equity_jpy, ReturnKind.SIMPLE).dropna()

    # Window <= parameters raises GsQuantUnsupportedSpecError
    with pytest.raises(gs_quant_adapter.GsQuantUnsupportedSpecError):
        gs_quant_adapter.compute_rolling_linear_regression(
            [ret_x, ret_x.rename("x2")], ret_y, RollingRegressionSpec(window=3, fit_intercept=True)
        )

    # Broken runtime handles raise GsQuantExecutionError
    real_handles = gs_quant_adapter._load_gs_quant()

    class _BrokenMod:
        def exponential_volatility(self, *args: Any, **kwargs: Any) -> Any:
            raise RuntimeError("boom exp_vol")

        def exponential_std(self, *args: Any, **kwargs: Any) -> Any:
            raise RuntimeError("boom exp_std")

        def RollingLinearRegression(self, *args: Any, **kwargs: Any) -> Any:  # noqa: N802
            raise RuntimeError("boom rols")

    broken = gs_quant_adapter._GsQuantHandles(
        version=real_handles.version,
        session_cls=real_handles.session_cls,
        econometrics=real_handles.econometrics,
        Window=real_handles.Window,
        Returns=real_handles.Returns,
        SeriesType=real_handles.SeriesType,
        statistics=_BrokenMod(),
        technicals=_BrokenMod(),
    )
    monkeypatch.setattr(gs_quant_adapter, "_load_gs_quant", lambda: broken)

    with pytest.raises(gs_quant_adapter.GsQuantExecutionError):
        gs_quant_adapter.compute_exponential_volatility(
            synthetic_clean.jp_equity_jpy, ExponentialVolatilitySpec()
        )
    with pytest.raises(gs_quant_adapter.GsQuantExecutionError):
        gs_quant_adapter.compute_rolling_linear_regression(
            ret_x, ret_y, RollingRegressionSpec(window=20)
        )
