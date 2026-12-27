"""Verification tests for Task 5 out-of-sample Historical VaR backtesting engine and UI API.

Covers:
1. Exact hand-calculated out-of-sample verification example (`検算例`) proving zero look-ahead,
   exact coverage ratios, uncovered excess losses, and Equal-Weight vs EWMA adaptation after an
   initial crash.
2. Independent pure-`pandas` shifted-rolling cross-check on the full US+JP+USD/JPY demo panel
   (verifying local-equity + FX/cross attribution sums to exact actual loss on every shock day).
3. Exact closed-form verification of Kupiec (1995) Proportion of Failures (`LR_uc` and `chi2(1)`
   p-value).
4. Short-sample unavailability handling and loopback HTTP server (`/api/initial`, `/api/calculate`,
   and `shock.html` backtest section) integration tests.
"""

from __future__ import annotations

import json
import math
import threading
import urllib.error
import urllib.request
from typing import Any

import numpy as np
import pandas as pd
import pytest

from risklens.backtest import (
    compute_kupiec_pof_test,
    run_historical_var_backtest,
    var_backtest_to_dict,
)
from risklens.jpy_returns import build_jpy_return_panel, generate_demo_price_history
from risklens.shock import AssetClass, DataMode, HoldingInput, get_demo_portfolio
from risklens.shock_server import create_server


def _build_single_asset_panel_from_losses(
    daily_losses_jpy: list[float],
    base_value_jpy: float = 100_000.0,
):
    """Construct exact price series whose simple returns produce `daily_losses_jpy` on `base_value_jpy`."""
    dates = pd.bdate_range("2026-01-01", periods=len(daily_losses_jpy) + 1)
    prices = [100.0]
    for loss in daily_losses_jpy:
        ret = -loss / base_value_jpy
        prices.append(prices[-1] * (1.0 + ret))
    price_series = pd.Series(prices, index=dates, name="TEST_JP", dtype="float64")
    holdings = [
        HoldingInput(
            symbol="TEST_JP",
            name="検算用国内株",
            asset_class=AssetClass.JP_EQUITY,
            market_value_native=base_value_jpy,
        )
    ]
    panel = build_jpy_return_panel(
        holdings,
        {"TEST_JP": price_series},
        usdjpy_spot=None,
        usdjpy_history=None,
    )
    return panel, holdings


def test_hand_calculated_out_of_sample_var_backtest_example() -> None:
    """Exact 25-return (20 train + 5 eval) out-of-sample検算例 with Equal vs EWMA divergence."""
    # Days 0..19: losses 100, 200, ..., 2000 JPY on 100,000 JPY base
    initial_20 = [100.0 * k for k in range(1, 21)]
    # Days 20..24:
    # t=20: 5,000 loss (Shock #1 -> prior eq VaR=1,900 -> BREACH, excess=3,100, cov=38.00%)
    # t=21: 1,950 loss (prior window {1..20} now includes 5,000 -> prior eq VaR=2,000 -> COVERED!)
    # t=22: -1,000 loss (+1,000 gain -> COVERED, cov=100%)
    # t=23: 4,000 loss (Shock #2 -> prior eq VaR=2,000 BREACH, excess=2,000, cov=50%;
    #                   prior EWMA(0.94) VaR=5,000 because t=20 weight is 7.47% > 5% -> EWMA COVERED!)
    # t=24: 1,500 loss (prior window {4..23} has {5000, 4000, 2000} -> prior eq VaR=4,000 -> COVERED)
    eval_5 = [5_000.0, 1_950.0, -1_000.0, 4_000.0, 1_500.0]
    panel, holdings = _build_single_asset_panel_from_losses(initial_20 + eval_5)

    bt = run_historical_var_backtest(
        panel,
        holdings,
        estimation_window=20,
        confidence_level=0.95,
        ewma_lambda=0.94,
        top_shock_count=5,
    )

    assert bt.is_available is True
    assert bt.total_observations == 25
    assert bt.evaluation_days == 5
    assert bt.equal_stats is not None
    assert bt.ewma_stats is not None

    # Equal-weight aggregate stats: 2 breaches (t=20 and t=23) out of 5 days -> 60% empirical coverage
    eq = bt.equal_stats
    assert eq.exceedance_count == 2
    assert eq.expected_exceedances == pytest.approx(0.25, abs=1e-12)
    assert eq.empirical_exceedance_rate == pytest.approx(0.40, abs=1e-12)
    assert eq.empirical_coverage_rate == pytest.approx(0.60, abs=1e-12)
    assert eq.max_uncovered_excess_jpy == pytest.approx(3_100.0, abs=1e-9)
    assert eq.mean_uncovered_excess_on_breach_jpy == pytest.approx((3_100.0 + 2_000.0) / 2.0, abs=1e-9)

    # EWMA(0.94) aggregate stats: only 1 breach (t=20); t=23 is covered because EWMA VaR jumped to 5,000!
    ew = bt.ewma_stats
    assert ew.exceedance_count == 1
    assert ew.empirical_coverage_rate == pytest.approx(0.80, abs=1e-12)
    assert ew.max_uncovered_excess_jpy == pytest.approx(3_000.0, abs=1e-9)  # on t=20, EWMA VaR is 2,000!

    # Verify worst shock days sorted descending: [5000 (t=20), 4000 (t=23), 1950 (t=21), 1500 (t=24), -1000 (t=22)]
    assert len(bt.worst_shock_days) == 5
    r1, r2, r3, r4, r5 = bt.worst_shock_days

    # Rank 1: t=20 (5,000 loss)
    assert r1.rank == 1
    assert r1.actual_loss_jpy == pytest.approx(5_000.0, abs=1e-9)
    assert r1.prior_var_jpy == pytest.approx(1_900.0, abs=1e-9)
    assert r1.prior_es_jpy == pytest.approx(2_000.0, abs=1e-9)
    assert r1.is_exceedance is True
    assert r1.is_ewma_exceedance is True
    assert r1.uncovered_excess_loss_jpy == pytest.approx(3_100.0, abs=1e-9)
    assert r1.var_coverage_ratio == pytest.approx(0.38, abs=1e-12)
    assert r1.loss_to_var_multiple == pytest.approx(5_000.0 / 1_900.0, rel=1e-12)

    # Rank 2: t=23 (4,000 loss) — Equal VaR breaches (2,000), EWMA VaR covers (5,000)!
    assert r2.rank == 2
    assert r2.actual_loss_jpy == pytest.approx(4_000.0, abs=1e-9)
    assert r2.prior_var_jpy == pytest.approx(2_000.0, abs=1e-9)
    assert r2.prior_es_jpy == pytest.approx(5_000.0, abs=1e-9)
    assert r2.prior_ewma_var_jpy == pytest.approx(5_000.0, abs=1e-9)
    assert r2.is_exceedance is True
    assert r2.is_ewma_exceedance is False
    assert r2.uncovered_excess_loss_jpy == pytest.approx(2_000.0, abs=1e-9)
    assert r2.var_coverage_ratio == pytest.approx(0.50, abs=1e-12)

    # Rank 3: t=21 (1,950 loss) — strictly covered because t=20 crash raised prior_var from 1,900 to 2,000
    assert r3.actual_loss_jpy == pytest.approx(1_950.0, abs=1e-9)
    assert r3.prior_var_jpy == pytest.approx(2_000.0, abs=1e-9)
    assert r3.is_exceedance is False
    assert r3.uncovered_excess_loss_jpy == pytest.approx(0.0, abs=1e-12)
    assert r3.var_coverage_ratio == pytest.approx(1.0, abs=1e-12)

    # Rank 4: t=24 (1,500 loss) — prior_var jumped to 4,000
    assert r4.actual_loss_jpy == pytest.approx(1_500.0, abs=1e-9)
    assert r4.prior_var_jpy == pytest.approx(4_000.0, abs=1e-9)
    assert r4.is_exceedance is False

    # Rank 5: t=22 (-1,000 loss = gain)
    assert r5.actual_loss_jpy == pytest.approx(-1_000.0, abs=1e-9)
    assert r5.is_exceedance is False
    assert r5.var_coverage_ratio == pytest.approx(1.0, abs=1e-12)


def test_backtest_matches_independent_pandas_shifted_rolling_on_demo_portfolio() -> None:
    """Independent pure-pandas rolling(...).shift(1) cross-check on full US+JP+FX demo portfolio."""
    demo = get_demo_portfolio()
    price_map, fx_hist = generate_demo_price_history()
    panel = build_jpy_return_panel(
        demo["holdings"],
        price_map,
        usdjpy_spot=demo["usdjpy"],
        usdjpy_history=fx_hist,
    )

    window = 60
    alpha = 0.95
    bt = run_historical_var_backtest(
        panel,
        demo["holdings"],
        estimation_window=window,
        confidence_level=alpha,
        top_shock_count=10,
    )
    assert bt.is_available is True

    # Independent pure-pandas out-of-sample VaR calculation:
    # order-statistic index = ceil(0.95 * 60) - 1 = 57 - 1 = 56 (0-based)
    loss_s = panel.portfolio_loss_jpy
    rank_0based = int(math.ceil(alpha * window)) - 1
    indep_prior_var = (
        loss_s.rolling(window=window, min_periods=window)
        .apply(lambda arr: float(np.sort(arr)[rank_0based]), raw=True)
        .shift(1)
        .dropna()
    )
    eval_losses = loss_s.loc[indep_prior_var.index]
    indep_breaches = eval_losses > (indep_prior_var + 1e-12)
    indep_excess = (eval_losses - indep_prior_var).clip(lower=0.0)

    assert bt.evaluation_days == len(indep_prior_var)
    assert bt.eval_start_date == indep_prior_var.index[0].strftime("%Y-%m-%d")
    assert bt.eval_end_date == indep_prior_var.index[-1].strftime("%Y-%m-%d")
    assert bt.equal_stats is not None
    assert bt.equal_stats.exceedance_count == int(indep_breaches.sum())
    assert bt.equal_stats.max_uncovered_excess_jpy == pytest.approx(
        float(indep_excess.max()), abs=1e-9
    )

    # Verify every shock row matches independent pandas prior VaR AND exact local + FX/cross PnL sum
    for row in bt.worst_shock_days:
        ts = pd.Timestamp(row.date)
        assert row.actual_loss_jpy == pytest.approx(float(eval_losses.loc[ts]), abs=1e-9)
        assert row.prior_var_jpy == pytest.approx(float(indep_prior_var.loc[ts]), abs=1e-9)
        assert row.is_exceedance is bool(indep_breaches.loc[ts])
        assert row.uncovered_excess_loss_jpy == pytest.approx(
            float(indep_excess.loc[ts]), abs=1e-9
        )
        # Signed PnL identity: -(local_equity_pnl + fx_and_cross_pnl) == actual_loss_jpy
        reconstructed_loss = -(row.local_equity_pnl_jpy + row.fx_and_cross_pnl_jpy)
        assert reconstructed_loss == pytest.approx(row.actual_loss_jpy, abs=1e-9)


def test_kupiec_pof_test_exact_closed_form_identities() -> None:
    """Verify Kupiec (1995) LR_uc and chi2(1) p-value against analytical formulas."""
    # 1. Exact expected breaches: x = 10 out of T = 200 at 95% (p = 0.05) -> LR_uc = 0, p_value = 1.0
    lr_exact, p_exact = compute_kupiec_pof_test(200, 10, 0.95)
    assert lr_exact == pytest.approx(0.0, abs=1e-14)
    assert p_exact == pytest.approx(1.0, abs=1e-14)

    # 2. Zero breaches: x = 0 out of T = 100 at 95% -> LR_uc = -2 * 100 * ln(0.95) = 10.2586588775...
    lr_zero, p_zero = compute_kupiec_pof_test(100, 0, 0.95)
    expected_lr_zero = -200.0 * math.log(0.95)
    expected_p_zero = math.erfc(math.sqrt(expected_lr_zero / 2.0))
    assert lr_zero == pytest.approx(expected_lr_zero, rel=1e-13)
    assert p_zero == pytest.approx(expected_p_zero, rel=1e-13)
    assert p_zero < 0.005  # rejected at 5% (0 breaches in 100 days is overly conservative)

    # 3. Excess breaches: x = 18 out of T = 200 at 95% (9.0% vs 5.0%)
    lr_high, p_high = compute_kupiec_pof_test(200, 18, 0.95)
    expected_lr_high = -2.0 * (
        (182.0 * math.log(0.95) + 18.0 * math.log(0.05))
        - (182.0 * math.log(182.0 / 200.0) + 18.0 * math.log(18.0 / 200.0))
    )
    assert lr_high == pytest.approx(expected_lr_high, rel=1e-13)
    assert lr_high > 3.8414588  # chi2(1) 95% critical value
    assert p_high < 0.05

    # 4. All breaches boundary: x = T = 20 at 95% -> LR_uc = -2 * 20 * ln(0.05), finite and valid
    lr_all, p_all = compute_kupiec_pof_test(20, 20, 0.95)
    assert lr_all == pytest.approx(-40.0 * math.log(0.05), rel=1e-13)
    assert 0.0 <= p_all < 1e-15


def test_backtest_short_sample_returns_clean_unavailable_report() -> None:
    """When observations <= estimation_window, backtest gracefully reports is_available=False."""
    panel, holdings = _build_single_asset_panel_from_losses([100.0] * 15)
    bt = run_historical_var_backtest(panel, holdings, estimation_window=15)
    assert bt.is_available is False
    assert bt.evaluation_days == 0
    assert bt.equal_stats is None
    assert bt.ewma_stats is None
    assert bt.unavailable_reason is not None and "16 日以上必要" in bt.unavailable_reason

    as_dict = var_backtest_to_dict(bt)
    assert as_dict["is_available"] is False
    assert as_dict["equal_stats"] is None


def test_http_server_and_html_expose_backtest_verification_screen() -> None:
    """Verify loopback HTTP endpoints `/`, `/api/initial`, and `POST /api/calculate` expose backtest."""
    server = create_server(host="127.0.0.1", port=0)
    host, port = server.server_address[:2]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base_url = f"http://{host}:{port}"

    try:
        # 1. HTML contains backtest section & controls
        with urllib.request.urlopen(f"{base_url}/", timeout=5) as resp:
            html = resp.read().decode("utf-8")
        assert 'id="backtestSection"' in html
        assert 'id="backtestWindowSelect"' in html
        assert 'id="backtestShockTable"' in html

        # 2. /api/initial includes default 60-day backtest report
        with urllib.request.urlopen(f"{base_url}/api/initial", timeout=5) as resp:
            initial = json.loads(resp.read().decode("utf-8"))
        assert "backtest" in initial
        bt_init = initial["backtest"]
        assert bt_init["is_available"] is True
        assert bt_init["estimation_window"] == 60
        assert len(bt_init["worst_shock_days"]) == 5

        # 3. POST /api/calculate respects custom backtest_window=20
        calc_req: dict[str, Any] = {
            "data_mode": DataMode.DEMO.value,
            "valuation_as_of": initial["initial_result"]["valuation_as_of"],
            "usdjpy": initial["initial_result"]["usdjpy"],
            "backtest_window": 20,
            "shocks": {
                "us_equity_shock": -0.10,
                "jp_equity_shock": 0.0,
                "fx_shock": -0.05,
                "label": "米株-10%＋ドル円-5%",
            },
            "holdings": [
                {
                    "symbol": h["symbol"],
                    "name": h["name"],
                    "asset_class": h["asset_class"],
                    "market_value_native": h["market_value_native"],
                }
                for h in initial["initial_result"]["holdings"]
            ],
        }
        req_obj = urllib.request.Request(
            f"{base_url}/api/calculate",
            data=json.dumps(calc_req).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req_obj, timeout=5) as resp:
            calc_out = json.loads(resp.read().decode("utf-8"))

        # Stage 1 verification example (-87,000 JPY) remains untouched
        assert calc_out["summary"]["total_pnl_jpy"] == pytest.approx(-87_000.0, abs=1e-9)
        assert calc_out["backtest"]["is_available"] is True
        assert calc_out["backtest"]["estimation_window"] == 20
        assert calc_out["backtest"]["evaluation_days"] == (
            bt_init["total_observations"] - 20
        )

        # 4. Invalid backtest_window (<10) returns HTTP 400
        calc_req["backtest_window"] = 3
        bad_req = urllib.request.Request(
            f"{base_url}/api/calculate",
            data=json.dumps(calc_req).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with pytest.raises(urllib.error.HTTPError) as exc_info:
            urllib.request.urlopen(bad_req, timeout=5)
        assert exc_info.value.code == 400
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=3)
