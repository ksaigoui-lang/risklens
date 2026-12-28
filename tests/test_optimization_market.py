"""Tests for Task 1: real-market price connection in optimization_app (2-8 tickers, demo/market separation)."""
from __future__ import annotations

import json
import threading
import urllib.error
import urllib.request
from http.server import HTTPServer

import numpy as np
import pandas as pd
import pytest

from risklens import (
    AssetClass,
    HoldingInput,
    build_jpy_return_panel,
    compute_historical_var_es,
)
from risklens.optimization_app import (
    BASE,
    Optimization,
    infer_asset_class,
    parse_tickers,
    report,
)
from risklens.prices import FX, PriceError


class _StubMarketSource:
    """Deterministic offline PriceSource with realistic asymmetric JP/US holidays."""

    def __init__(self, *, fail_ticker: str | None = None, n_days: int = 320, seed: int = 20261228):
        self.fail_ticker = fail_ticker
        self.calls: list[str] = []
        rng = np.random.default_rng(seed)
        dates = pd.bdate_range("2025-09-01", periods=n_days)
        self._series: dict[str, pd.Series] = {}

        # FX series (USD/JPY around 155)
        fx_rets = rng.normal(0.0001, 0.0055, size=n_days)
        fx_vals = 155.0 * np.cumprod(1.0 + fx_rets)
        self._series[FX] = pd.Series(fx_vals, index=dates, dtype=float)

        # Generate up to 8 distinct tickers (US + JP) with asymmetric holiday gaps
        tickers = ("AAPL", "MSFT", "NVDA", "GOOGL", "7203.T", "6758.T", "8306.T", "9984.T")
        for idx, sym in enumerate(tickers):
            mu = 0.0002 + 0.00008 * idx
            sigma = 0.011 + 0.002 * (idx % 4)
            rets = rng.normal(mu, sigma, size=n_days)
            vals = (100.0 + 30.0 * idx) * np.cumprod(1.0 + rets)
            ser = pd.Series(vals, index=dates, dtype=float)
            # Inject asymmetric holidays (US vs JP) without filling
            if sym.endswith(".T"):
                hol = [i for i in (10, 45, 110, 180) if i < n_days]
            else:
                hol = [i for i in (15, 65, 140, 210) if i < n_days]
            if hol:
                ser.iloc[hol] = np.nan
            self._series[sym] = ser

    def close(self, ticker: str, start: str, end: str) -> pd.Series:
        self.calls.append(ticker)
        if self.fail_ticker == ticker:
            raise TimeoutError(f"simulated fetch failure for {ticker}")
        if ticker not in self._series:
            raise KeyError(f"unknown ticker {ticker}")
        return self._series[ticker].copy()


def test_parse_tickers_enforces_2_to_8_bounds_and_rejects_invalid() -> None:
    assert parse_tickers("aapl, msft, 7203.t, 6758.t") == ("AAPL", "MSFT", "7203.T", "6758.T")
    assert len(parse_tickers("AAPL MSFT")) == 2
    assert len(parse_tickers("AAPL,MSFT,NVDA,GOOGL,7203.T,6758.T,8306.T,9984.T")) == 8

    for bad in ("", "AAPL", "AAPL,AAPL", "AAPL,USDJPY=X", "AAPL,MSFT,NVDA,GOOGL,AMZN,META,7203.T,6758.T,8306.T"):
        with pytest.raises(ValueError):
            parse_tickers(bad)

    assert infer_asset_class("7203.T") == AssetClass.JP_EQUITY
    assert infer_asset_class("AAPL") == AssetClass.US_EQUITY


def test_market_mode_four_tickers_matches_validate_real_prices_equal_var_exactly() -> None:
    """Verification check: equal-weight 95% VaR on AAPL/MSFT/7203.T/6758.T matches standalone pipeline."""
    source = _StubMarketSource(n_days=310)
    tickers = ("AAPL", "MSFT", "7203.T", "6758.T")
    start, end = "2025-09-01", "2027-01-01"

    data = report(250, mode="market", tickers=tickers, source=source, start=start, end=end)
    assert data["mode"] == "market"
    assert data["include_current"] is False
    assert data["assets"] == list(tickers)
    assert data["n_observations"] == 250
    assert data["dropped_missing_days"] == 8  # 4 JP holidays + 4 US holidays
    # Prices fetched only once per ticker + FX (not re-fetched per allocation plan!)
    assert len(source.calls) == 5

    # Independent reference calculation matching scripts/validate_real_prices.py
    px = {t: source._series[t] for t in tickers}
    fx = source._series[FX]
    common = pd.concat([*px.values(), fx], axis=1, sort=True).dropna().tail(251)
    spot = float(common.iloc[-1, -1])
    holdings = [
        HoldingInput(
            sym,
            sym,
            AssetClass.US_EQUITY if not sym.endswith(".T") else AssetClass.JP_EQUITY,
            (BASE / 4.0) / spot if not sym.endswith(".T") else (BASE / 4.0),
        )
        for sym in tickers
    ]
    ref_panel = build_jpy_return_panel(
        holdings, px, usdjpy_spot=spot, usdjpy_history=fx, window_days=250, is_synthetic_history=False
    )
    ref_95 = compute_historical_var_es(
        ref_panel.portfolio_loss_jpy, base_value_jpy=BASE, confidence_level=0.95
    )

    assert data["equal"]["var"] == round(ref_95.var_jpy)
    assert data["equal"]["es"] == round(ref_95.es_jpy)
    assert data["start"] == ref_panel.start_date
    assert data["end"] == ref_panel.end_date

    # Check all 4 comparison allocations exist and satisfy long-only constraints
    for key in ("minimum", "sharpe", "parity", "equal"):
        p = data[key]
        assert len(p["weights"]) == 4
        assert min(p["weights"]) >= -1e-9
        assert sum(p["weights"]) == pytest.approx(1.0, abs=1e-7)
        assert sum(p["contributions"]) == pytest.approx(1.0, abs=1e-6)
        assert p["es"] >= p["var"]
    assert data["parity"]["contributions"] == pytest.approx([0.25] * 4, abs=1e-4)


@pytest.mark.parametrize(
    "tickers",
    [
        ("7203.T", "6758.T"),  # 2 JP-only tickers (no FX needed!)
        ("AAPL", "MSFT", "NVDA", "GOOGL", "7203.T", "6758.T", "8306.T", "9984.T"),  # 8 tickers
    ],
)
def test_market_mode_supports_2_jp_only_and_8_mixed_tickers(tickers: tuple[str, ...]) -> None:
    source = _StubMarketSource(n_days=260)
    data = report(125, mode="market", tickers=tickers, source=source, start="2025-09-01", end="2027-01-01")
    assert data["assets"] == list(tickers)
    if all(t.endswith(".T") for t in tickers):
        assert FX not in source.calls
        assert data["usdjpy_spot"] is None
    else:
        assert FX in source.calls
        assert data["usdjpy_spot"] > 0
    for key in ("minimum", "sharpe", "parity", "equal"):
        assert len(data[key]["weights"]) == len(tickers)
        assert sum(data[key]["weights"]) == pytest.approx(1.0, abs=1e-7)


def test_market_mode_failure_raises_without_zero_fill() -> None:
    # 1. Provider failure propagates PriceError with ticker & reason
    failing_fx = _StubMarketSource(fail_ticker=FX, n_days=300)
    with pytest.raises(PriceError, match="USDJPY=X.*simulated fetch failure"):
        report(250, mode="market", tickers=("AAPL", "7203.T"), source=failing_fx, start="2025-09-01", end="2027-01-01")

    # 2. Insufficient common observations raises PriceError (never 0-fills)
    short_source = _StubMarketSource(n_days=120)
    with pytest.raises(PriceError, match="不足"):
        report(125, mode="market", tickers=("AAPL", "7203.T"), source=short_source, start="2025-09-01", end="2027-01-01")


def test_http_optimization_server_demo_market_and_error_responses() -> None:
    class _TestOptHandler(Optimization):
        source = _StubMarketSource(n_days=320)

    server = HTTPServer(("127.0.0.1", 0), _TestOptHandler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{port}"
    try:
        # 1. HTML contains mode switcher & ticker input
        with urllib.request.urlopen(f"{base}/", timeout=5) as resp:
            html = resp.read().decode("utf-8")
        assert 'id="mode"' in html
        assert 'id="tickers"' in html
        assert 'id="errorBox"' in html

        # 2. Market mode endpoint works for 4 tickers
        with urllib.request.urlopen(
            f"{base}/analysis?mode=market&days=125&tickers=AAPL,MSFT,7203.T,6758.T",
            timeout=5,
        ) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        assert body["mode"] == "market"
        assert body["assets"] == ["AAPL", "MSFT", "7203.T", "6758.T"]

        # 3. Invalid ticker count (1 ticker) returns HTTP 400 JSON error
        with pytest.raises(urllib.error.HTTPError) as exc_info:
            urllib.request.urlopen(f"{base}/analysis?mode=market&days=125&tickers=AAPL", timeout=5)
        assert exc_info.value.code == 400
        err = json.loads(exc_info.value.read().decode("utf-8"))
        assert "2〜8" in err["error"]
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=3)
