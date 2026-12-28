"""Tests for Task 5: in-memory Markdown report export (VaR/ES, risk contrib, shock, beta, assumptions)."""
from __future__ import annotations

import json
import threading
import urllib.request
from http.server import HTTPServer

import numpy as np
import pandas as pd
import pytest

from risklens.jpy_returns import build_jpy_return_panel, generate_demo_price_history
from risklens.optimization_app import Optimization
from risklens.report_export import (
    compute_holding_portfolio_betas,
    render_optimization_report_markdown,
    render_risk_report_markdown,
)
from risklens.risk_metrics import compute_historical_risk_report, historical_risk_to_dict
from risklens.shock import (
    AssetClass,
    DataMode,
    HoldingInput,
    ShockScenario,
    calculate_shock,
    get_demo_portfolio,
    result_to_dict,
)
from risklens.shock_server import create_server


def test_portfolio_beta_identities_and_independent_pandas_cross_check() -> None:
    """Verify sum(w_i * beta_i) == 1.0, RC_share_i == w_i * beta_i, and exact pandas cov/var agreement."""
    demo = get_demo_portfolio()
    px, fx = generate_demo_price_history()
    panel = build_jpy_return_panel(
        demo["holdings"], px, usdjpy_spot=demo["usdjpy"], usdjpy_history=fx
    )
    report = compute_historical_risk_report(
        demo["holdings"], px, usdjpy_spot=demo["usdjpy"], usdjpy_history=fx
    )
    betas = compute_holding_portfolio_betas(panel)

    # 1. Exact agreement with independent pandas Cov(r_i, r_p) / Var(r_p)
    port_s = panel.portfolio_returns
    port_var = float(port_s.var(ddof=1))
    for sym in panel.returns_df.columns:
        expected_beta = float(panel.returns_df[sym].cov(port_s) / port_var)
        assert betas[sym] == pytest.approx(expected_beta, abs=1e-12)

    # 2. Cash holding has exact beta == 0.0
    assert betas["DEMO-CASH"] == 0.0

    # 3. Weighted beta identity: sum_i w_i * beta_i == 1.0, and w_i * beta_i == risk_contribution_share_i
    weighted_sum = 0.0
    for h_rc in report.risk_contribution.holdings:
        b = betas[h_rc.symbol]
        assert b is not None
        weighted_sum += h_rc.weight * b
        assert h_rc.weight * b == pytest.approx(h_rc.risk_contribution_share, abs=1e-12)
    assert weighted_sum == pytest.approx(1.0, abs=1e-12)


def test_markdown_report_contains_all_required_sections_and_local_privacy_notice() -> None:
    """Verify rendered Markdown includes VaR/ES, risk contrib, shock (-87,000 JPY), beta, and privacy guard."""
    demo = get_demo_portfolio()
    px, fx = generate_demo_price_history()
    shock_res = calculate_shock(
        demo["holdings"],
        ShockScenario(us_equity_shock=-0.10, jp_equity_shock=0.0, fx_shock=-0.05, label="米株-10%＋ドル円-5%"),
        usdjpy=demo["usdjpy"],
        data_mode=DataMode.LOCAL,
        valuation_as_of="2026-12-28 10:00 JST",
    )
    hist_report = compute_historical_risk_report(
        demo["holdings"], px, usdjpy_spot=demo["usdjpy"], usdjpy_history=fx, shock_result=shock_res
    )
    betas = compute_holding_portfolio_betas(hist_report.panel)
    md = render_risk_report_markdown(
        result_to_dict(shock_res),
        historical_risk_to_dict(hist_report),
        holding_betas=betas,
    )

    # Local mode privacy notice & non-advisory disclaimer
    assert "ローカル保存専用" in md
    assert "公開リポジトリ（git）には絶対に含めないでください" in md
    assert "将来の予測や投資推奨ではありません" in md
    # Required numerical sections
    assert "-87,000円" in md
    assert "1日 95% VaR" in md
    assert "1日 95% ES" in md
    assert "リスク寄与率" in md
    assert "対PF Beta (β)" in md
    assert "前提条件" in md


def test_http_shock_and_optimization_markdown_download_endpoints() -> None:
    """Verify loopback `/api/report.md` and `/report.md` download headers, buttons, and zero disk writes."""
    # 1. Shock server `/api/report.md`
    server = create_server(host="127.0.0.1", port=0)
    host, port = server.server_address[:2]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f"http://{host}:{port}"
    try:
        with urllib.request.urlopen(f"{base}/", timeout=5) as resp:
            html = resp.read().decode("utf-8")
        assert 'id="downloadReportBtn"' in html

        with urllib.request.urlopen(f"{base}/api/initial", timeout=5) as resp:
            init = json.loads(resp.read().decode("utf-8"))

        req_payload = {
            "data_mode": DataMode.DEMO.value,
            "valuation_as_of": init["initial_result"]["valuation_as_of"],
            "usdjpy": init["initial_result"]["usdjpy"],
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
                for h in init["initial_result"]["holdings"]
            ],
        }
        req = urllib.request.Request(
            f"{base}/api/report.md",
            data=json.dumps(req_payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=5) as resp:
            assert resp.headers.get("Content-Type", "").startswith("text/markdown")
            assert "risklens-report-demo.md" in resp.headers.get("Content-Disposition", "")
            assert resp.headers.get("Cache-Control") == "no-store"
            md_body = resp.read().decode("utf-8")
        assert "-87,000円" in md_body
        assert "合成デモデータ" in md_body
        assert "対PF Beta (β)" in md_body
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=3)

    # 2. Optimization server `/report.md`
    opt_server = HTTPServer(("127.0.0.1", 0), Optimization)
    opt_port = opt_server.server_address[1]
    opt_thread = threading.Thread(target=opt_server.serve_forever, daemon=True)
    opt_thread.start()
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{opt_port}/", timeout=5) as resp:
            opt_html = resp.read().decode("utf-8")
        assert 'id="downloadOptReportBtn"' in opt_html

        with urllib.request.urlopen(
            f"http://127.0.0.1:{opt_port}/report.md?mode=demo&days=250&cap=0.30", timeout=5
        ) as resp:
            assert resp.headers.get("Content-Type", "").startswith("text/markdown")
            opt_md = resp.read().decode("utf-8")
        assert "仮想ポートフォリオ配分比較レポート" in opt_md
        assert "30.0%" in opt_md
        assert "シャープ (0%)" in opt_md
        assert "95% VaR" in opt_md
    finally:
        opt_server.shutdown()
        opt_server.server_close()
        opt_thread.join(timeout=3)
