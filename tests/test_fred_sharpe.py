"""Tests for Task 3: FRED short-term Treasury rate (DGS3MO), dual Sharpe ratio, and 0% fallback."""
from __future__ import annotations

import json
import math
import threading
import urllib.request
from http.server import HTTPServer
from io import BytesIO

import numpy as np
import pandas as pd
import pytest

from risklens import fred
from risklens.allocation import moments
from risklens.fred import compute_sharpe_ratio, fred_series, latest_risk_free_rate
from risklens.frontier import point
from risklens.optimization_app import Optimization, report
from risklens.prices import PriceError


def test_hand_calculated_sharpe_ratio_with_known_returns_and_rate() -> None:
    """Exact hand-calculation verification example for 0% vs FRED market risk-free rate."""
    # 1. Exact closed-form check: R_p = 12%, sigma_p = 16%, R_f = 4%
    #    Sharpe(0%) = 0.12 / 0.16 = 0.75; Sharpe(4%) = (0.12 - 0.04) / 0.16 = 0.50
    assert compute_sharpe_ratio(0.12, 0.16, 0.0) == pytest.approx(0.75, abs=1e-14)
    assert compute_sharpe_ratio(0.12, 0.16, 0.04) == pytest.approx(0.50, abs=1e-14)
    assert compute_sharpe_ratio(0.12, 0.0, 0.04) is None

    # 2. Known daily return DataFrame (orthogonal assets A, B):
    #    daily mean = 0.0005 => annual mean = 0.0005 * 252 = 0.1260 (12.60%)
    #    equal-weight portfolio daily returns = [0.0105, 0.0005, 0.0005, -0.0095]
    #    sample daily var (ddof=1) = (0.0001 + 0 + 0 + 0.0001) / 3 = 0.0002 / 3
    #    annual vol = sqrt((0.0002 / 3) * 252) = sqrt(0.0168)
    #    With FRED DGS3MO = 4.20% (0.042):
    #      Sharpe(0%)    = 0.126 / sqrt(0.0168)
    #      Sharpe(4.20%) = (0.126 - 0.042) / sqrt(0.0168) = 0.084 / sqrt(0.0168) = (2/3) * Sharpe(0%)
    returns = pd.DataFrame(
        {
            "A": [0.0105, 0.0105, -0.0095, -0.0095],
            "B": [0.0105, -0.0095, 0.0105, -0.0095],
        },
        index=pd.bdate_range("2026-01-01", periods=4),
    )
    mu, cov = moments(returns)
    eq = point(mu, cov, [0.5, 0.5])
    expected_vol = math.sqrt(0.0168)
    assert eq["return"] == pytest.approx(0.126, abs=1e-14)
    assert eq["volatility"] == pytest.approx(expected_vol, abs=1e-14)

    s0 = compute_sharpe_ratio(eq["return"], eq["volatility"], 0.0)
    s_rf = compute_sharpe_ratio(eq["return"], eq["volatility"], 0.042)
    assert s0 == pytest.approx(0.126 / expected_vol, abs=1e-12)
    assert s_rf == pytest.approx(0.084 / expected_vol, abs=1e-12)
    assert s_rf == pytest.approx((2.0 / 3.0) * s0, abs=1e-12)


def test_fred_dgs3mo_parsing_and_fallback_to_zero_on_error(monkeypatch) -> None:
    """Verify DGS3MO parsing (ignoring FRED '.' holidays) and explicit 0% fallback on outage."""
    csv_bytes = b"observation_date,DGS3MO\n2026-12-18,4.42\n2026-12-21,.\n2026-12-22,4.45\n"
    monkeypatch.setattr(fred, "urlopen", lambda url, timeout: BytesIO(csv_bytes))

    series = fred_series("DGS3MO", "2026-12-01", "2026-12-25")
    assert series.isna().tolist() == [False, True, False]
    assert series.iloc[-1] == pytest.approx(4.45)

    snap = latest_risk_free_rate("DGS3MO", start="2026-12-01", end="2026-12-25")
    assert snap.is_fallback is False
    assert snap.rate_percent == pytest.approx(4.45)
    assert snap.rate_decimal == pytest.approx(0.0445)
    assert snap.observation_date == "2026-12-22"

    # Simulated FRED failure -> graceful 0% fallback with explicit reason
    def _boom(code, start, end):
        raise PriceError(f"FRED {code}: timed out")

    fb = latest_risk_free_rate("DGS3MO", start="2026-12-01", end="2026-12-25", fetcher=_boom)
    assert fb.is_fallback is True
    assert fb.rate_decimal == 0.0
    assert fb.rate_percent == 0.0
    assert fb.fallback_reason is not None and "timed out" in fb.fallback_reason


def test_report_computes_dual_sharpe_matching_independent_formula() -> None:
    """Verify report(..., rf_source='fred') exposes both rf=0% and FRED rate Sharpe accurately."""
    stub_series = pd.Series(
        [4.40, 4.45],
        index=pd.to_datetime(["2026-12-21", "2026-12-22"]),
        name="DGS3MO",
    )
    data = report(250, mode="demo", rf_source="fred", rf_fetcher=lambda c, s, e: stub_series)
    assert data["risk_free"]["is_fallback"] is False
    assert data["risk_free"]["rate_decimal"] == pytest.approx(0.0445)

    for key in ("minimum", "sharpe", "parity", "equal", "current"):
        p = data[key]
        assert p["sharpe_rf0"] == pytest.approx(p["return"] / p["volatility"], abs=1e-12)
        assert p["sharpe_rf_market"] == pytest.approx(
            (p["return"] - 0.0445) / p["volatility"], abs=1e-12
        )
        # Positive risk-free rate strictly lowers Sharpe for positive volatility
        assert p["sharpe_rf_market"] < p["sharpe_rf0"]


def test_http_optimization_fred_success_and_fallback() -> None:
    """Verify loopback /analysis?rf=fred returns dual Sharpe and gracefully falls back to 0%."""
    stub_series = pd.Series([4.25], index=pd.to_datetime(["2026-12-22"]), name="DGS3MO")

    class _OkRfHandler(Optimization):
        rf_fetcher = staticmethod(lambda c, s, e: stub_series)

    server = HTTPServer(("127.0.0.1", 0), _OkRfHandler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/", timeout=5) as resp:
            html = resp.read().decode("utf-8")
        assert 'id="rfFallbackBox"' in html
        assert "シャープ (0%)" in html

        with urllib.request.urlopen(
            f"http://127.0.0.1:{port}/analysis?mode=demo&days=250&rf=fred", timeout=5
        ) as resp:
            ok_body = json.loads(resp.read().decode("utf-8"))
        assert ok_body["risk_free"]["is_fallback"] is False
        assert ok_body["risk_free"]["rate_percent"] == pytest.approx(4.25)
        assert ok_body["equal"]["sharpe_rf_market"] == pytest.approx(
            (ok_body["equal"]["return"] - 0.0425) / ok_body["equal"]["volatility"], abs=1e-12
        )
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=3)

    # Now test FRED outage fallback over HTTP (must still return 200 with is_fallback=True & rf=0)
    def _fail_rf(c, s, e):
        raise PriceError("FRED offline")

    class _FailRfHandler(Optimization):
        rf_fetcher = staticmethod(_fail_rf)

    server2 = HTTPServer(("127.0.0.1", 0), _FailRfHandler)
    port2 = server2.server_address[1]
    thread2 = threading.Thread(target=server2.serve_forever, daemon=True)
    thread2.start()
    try:
        with urllib.request.urlopen(
            f"http://127.0.0.1:{port2}/analysis?mode=demo&days=250&rf=fred", timeout=5
        ) as resp:
            fb_body = json.loads(resp.read().decode("utf-8"))
        assert fb_body["risk_free"]["is_fallback"] is True
        assert fb_body["risk_free"]["rate_decimal"] == 0.0
        assert "FRED offline" in fb_body["risk_free"]["fallback_reason"]
        assert fb_body["equal"]["sharpe_rf_market"] == pytest.approx(
            fb_body["equal"]["sharpe_rf0"], abs=1e-12
        )
    finally:
        server2.shutdown()
        server2.server_close()
        thread2.join(timeout=3)
