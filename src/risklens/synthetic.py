"""Deterministic synthetic daily market series for offline verification.

This module intentionally separates data generation from metric computation.
No network requests, no external APIs, and no real portfolio holdings are used.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class SyntheticMarketDataset:
    """Synthetic daily price series reflecting a JP/US JPY-denominated equity domain."""

    jp_equity_jpy: pd.Series
    us_equity_usd: pd.Series
    usdjpy: pd.Series
    us_equity_jpy: pd.Series
    benchmark_jpy: pd.Series


def generate_synthetic_market(
    periods: int = 260,
    start: str = "2025-01-06",
    seed: int = 20261226,
) -> SyntheticMarketDataset:
    """Generate correlated synthetic daily price series on business days.

    Series model realistic JP equity (JPY), US equity (USD), USD/JPY FX,
    JPY-converted US equity, and a JPY equity benchmark without any real data.
    """
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(start=start, periods=periods)

    # Correlated daily log-return drivers: [global_eq, jp_idio, us_idio, fx]
    # Covariance structure induces realistic beta/correlation across JP, US, and FX.
    mean_daily = np.array([0.0003, 0.0001, 0.0002, 0.00005])
    cov_daily = np.array(
        [
            [0.0100**2, 0.0, 0.0, 0.25 * 0.0100 * 0.0065],
            [0.0, 0.0085**2, 0.0, 0.0],
            [0.0, 0.0, 0.0090**2, 0.0],
            [0.25 * 0.0100 * 0.0065, 0.0, 0.0, 0.0065**2],
        ]
    )
    shocks = rng.multivariate_normal(mean_daily, cov_daily, size=periods)
    global_eq = shocks[:, 0]
    jp_idio = shocks[:, 1]
    us_idio = shocks[:, 2]
    fx_ret = shocks[:, 3]

    bench_log_ret = global_eq
    jp_log_ret = 0.85 * global_eq + 0.20 * fx_ret + jp_idio
    us_usd_log_ret = 1.15 * global_eq + us_idio

    def _to_prices(log_returns: np.ndarray, initial: float, name: str) -> pd.Series:
        # First observation equals initial price; subsequent prices compound log returns.
        cum = np.concatenate([[0.0], np.cumsum(log_returns[1:])])
        return pd.Series(initial * np.exp(cum), index=dates, name=name, dtype="float64")

    benchmark_jpy = _to_prices(bench_log_ret, 2500.0, "benchmark_jpy")
    jp_equity_jpy = _to_prices(jp_log_ret, 3000.0, "jp_equity_jpy")
    us_equity_usd = _to_prices(us_usd_log_ret, 200.0, "us_equity_usd")
    usdjpy = _to_prices(fx_ret, 150.0, "usdjpy")
    us_equity_jpy = (us_equity_usd * usdjpy).rename("us_equity_jpy")

    return SyntheticMarketDataset(
        jp_equity_jpy=jp_equity_jpy,
        us_equity_usd=us_equity_usd,
        usdjpy=usdjpy,
        us_equity_jpy=us_equity_jpy,
        benchmark_jpy=benchmark_jpy,
    )


def inject_synchronized_missing(
    dataset: SyntheticMarketDataset,
    missing_positions: tuple[int, ...] = (15, 48, 92, 140, 205),
) -> SyntheticMarketDataset:
    """Return a copy where identical dates are set to NaN across all series."""

    def _mask(s: pd.Series) -> pd.Series:
        out = s.copy()
        out.iloc[list(missing_positions)] = np.nan
        return out

    return SyntheticMarketDataset(
        jp_equity_jpy=_mask(dataset.jp_equity_jpy),
        us_equity_usd=_mask(dataset.us_equity_usd),
        usdjpy=_mask(dataset.usdjpy),
        us_equity_jpy=_mask(dataset.us_equity_jpy),
        benchmark_jpy=_mask(dataset.benchmark_jpy),
    )


def inject_asymmetric_jp_us_holidays(
    dataset: SyntheticMarketDataset,
    jp_holiday_positions: tuple[int, ...] = (10, 35, 78, 125, 180),
    us_holiday_positions: tuple[int, ...] = (12, 50, 95, 155, 210),
) -> SyntheticMarketDataset:
    """Simulate realistic JP vs US holiday calendar mismatches.

    - `jp_equity_jpy` is NaN on JP holidays.
    - `us_equity_usd`, `us_equity_jpy`, and `benchmark_jpy` are NaN on US holidays.
    """
    jp = dataset.jp_equity_jpy.copy()
    jp.iloc[list(jp_holiday_positions)] = np.nan

    us_usd = dataset.us_equity_usd.copy()
    us_usd.iloc[list(us_holiday_positions)] = np.nan

    us_jpy = dataset.us_equity_jpy.copy()
    us_jpy.iloc[list(us_holiday_positions)] = np.nan

    bench = dataset.benchmark_jpy.copy()
    bench.iloc[list(us_holiday_positions)] = np.nan

    return SyntheticMarketDataset(
        jp_equity_jpy=jp,
        us_equity_usd=us_usd,
        usdjpy=dataset.usdjpy.copy(),
        us_equity_jpy=us_jpy,
        benchmark_jpy=bench,
    )
