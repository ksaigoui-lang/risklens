"""Tests for Overview Equity Curve (full 250D series, Max DD shading, S&P 500 / Nikkei 225 overlays) and index strip."""
from __future__ import annotations

import json
import threading
import urllib.request

import numpy as np
import pandas as pd
import pytest

from risklens.dashboard_server import build_dashboard_payload, create_dashboard_server
from risklens.prices import PriceError


class _StubBenchmarkSource:
    def __init__(self, *, fail_symbols: set[str] | None = None) -> None:
        self.fail_symbols = fail_symbols or set()

    def close(self, ticker: str, start: str, end: str) -> pd.Series:
        if ticker in self.fail_symbols:
            raise PriceError(f"simulated failure for {ticker}")
        dates = pd.bdate_range(end="2026-12-30", periods=320)
        seed = 101 if ticker == "^GSPC" else 202
        rng = np.random.default_rng(seed)
        base = 5800.0 if ticker == "^GSPC" else 39000.0
        vals = base * np.exp(np.cumsum(rng.normal(0.0004, 0.009, len(dates))))
        return pd.Series(vals, index=dates, name=ticker)


def test_demo_equity_curve_has_full_daily_series_reuses_max_dd_and_normalizes_benchmarks() -> None:
    """Equity Curveが全営業日(間引きなし)で開始=100正規化され、既存Max DDとS&P500/日経225比較を含むこと。"""
    dash = build_dashboard_payload(mode="demo", benchmark_source=_StubBenchmarkSource())
    eq = dash["equity_curve"]
    mdd_ref = dash["max_drawdown"]

    # 1. Full daily resolution (not downsampled to 24 points)
    n_obs = dash["series_meta"]["n_observations"]
    assert n_obs >= 200
    assert len(eq["dates"]) == n_obs
    assert len(eq["portfolio"]) == n_obs
    assert eq["portfolio"][0] == pytest.approx(100.0, abs=1e-9)

    # 2. Strictly reuses existing max_drawdown calculation (rate, peak_date, trough_date)
    eq_mdd = eq["max_drawdown"]
    assert eq_mdd["rate"] == pytest.approx(mdd_ref["full_period_mdd_rate"], abs=1e-12)
    assert eq_mdd["peak_date"] == mdd_ref["full_peak_date"]
    assert eq_mdd["trough_date"] == mdd_ref["full_trough_date"]
    assert eq_mdd["peak_idx"] is not None
    assert eq_mdd["trough_idx"] is not None
    assert eq_mdd["trough_idx"] > eq_mdd["peak_idx"]
    assert eq["dates"][eq_mdd["peak_idx"]] == mdd_ref["full_peak_date"]
    assert eq["dates"][eq_mdd["trough_idx"]] == mdd_ref["full_trough_date"]

    # 3. Both S&P 500 and Nikkei 225 normalized to start=100 with matching length
    benches = eq["benchmarks"]
    assert set(benches.keys()) == {"sp500", "nikkei"}
    for key in ("sp500", "nikkei"):
        vals = benches[key]["values"]
        assert len(vals) == n_obs
        assert vals[0] == pytest.approx(100.0, abs=1e-9)


def test_equity_curve_degrades_gracefully_when_benchmarks_fail() -> None:
    """ベンチマーク取得が失敗しても壊れずポートフォリオ線とMax DDが返ること。"""
    failing = _StubBenchmarkSource(fail_symbols={"^GSPC", "^N225"})
    dash = build_dashboard_payload(mode="demo", benchmark_source=failing)
    eq = dash["equity_curve"]
    assert len(eq["portfolio"]) == dash["series_meta"]["n_observations"]
    assert eq["portfolio"][0] == pytest.approx(100.0, abs=1e-9)
    assert eq["benchmarks"] == {}
    assert eq["max_drawdown"]["trough_date"] == dash["max_drawdown"]["full_trough_date"]


def test_overview_html_and_api_wire_equity_curve_max_dd_benchmarks_and_index_strip_colors() -> None:
    """Overview HTMLと/api/dashboardにEquity Curve・Max DD・凡例・指数ライン色分け・30D期間表示が反映され、謎の黄点がないこと。"""
    server = create_dashboard_server(
        host="127.0.0.1",
        port=0,
        index_source=_StubBenchmarkSource(),
        holdings_store_path=None,
    )
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{port}"
    try:
        with urllib.request.urlopen(f"{base}/api/dashboard?mode=demo", timeout=5) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        assert len(body["equity_curve"]["portfolio"]) >= 200
        assert set(body["equity_curve"]["benchmarks"].keys()) == {"sp500", "nikkei"}

        with urllib.request.urlopen(f"{base}/", timeout=5) as resp:
            html = resp.read().decode("utf-8")
        for marker in (
            'id="equityMddLabel"',
            'id="equityLegend"',
            "Equity Curve (Start = 100)",
            "S&P 500",
            "Nikkei 225",
            "Max DD ",
            "buildIndexSparkSvg(item.sparkline, item.change_pct)",
            "periodLabel",
            "#ef4444",
            "#2ec976",
        ):
            assert marker in html
        # Unexplained yellow dot removed
        assert "#d9f94e" not in html
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=3)
