"""Tests for Task 4: Unified design system (Mercury/Linear/Stripe), tabular-nums, and 390px mobile rules."""

from __future__ import annotations

import threading
import urllib.request

import pytest

from risklens.dashboard_server import create_dashboard_server


@pytest.fixture(scope="module")
def design_server_url():
    server = create_dashboard_server(
        host="127.0.0.1",
        port=0,
        holdings_store_path=None,
        rf_fetcher=lambda c, s, e: (_ for _ in ()).throw(ValueError("offline test")),
    )
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{port}"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=3)


def _get(url: str) -> tuple[int, str, str]:
    with urllib.request.urlopen(url, timeout=5) as resp:
        return resp.status, resp.headers.get("Content-Type", ""), resp.read().decode("utf-8")


def test_theme_css_enforces_palette_tabular_nums_fact_assumption_and_44px_mobile(
    design_server_url: str,
) -> None:
    """共有 theme.css が25項目デザイン基準（角丸階層・4/8/12/16/24/32/48間隔・グラデ排除・等幅数字・44px）を満たすこと。"""
    st, ct, css = _get(f"{design_server_url}/theme.css")
    assert st == 200
    assert "text/css" in ct

    for token in (
        "--rl-bg: #faf9fd",
        "--rl-muted: #5f5c73",
        "--rl-accent: #6d5ce7",
        "--rl-assump-border: #d97706",
        "1.5px dashed var(--rl-assump-border)",
        "--rl-radius-card: 16px",
        "--rl-radius-panel: 10px",
        "--rl-radius-control: 8px",
        "--rl-radius-tag: 6px",
        "--rl-sp-1: 4px",
        "--rl-sp-6: 24px",
        "--rl-sp-8: 32px",
        "--rl-sp-12: 48px",
        "--rl-font-num:",
        "font-variant-numeric: tabular-nums lining-nums",
        "font-weight: 500",
        "font-weight: 600",
        "letter-spacing: -0.02em",
        ".num-unit",
        "text-align: right",
        "min-height: 44px",
        "overflow-x: hidden",
        "@media (max-width: 600px)",
    ):
        assert token in css

    assert "linear-gradient" not in css
    assert "backdrop-filter" not in css


def test_dashboard_home_and_shell_satisfy_25_rule_craft_invariants(
    design_server_url: str,
) -> None:
    """ダッシュボードとシェルがAI感排除（絵文字/グラデ/ぼかし無し・8pxグリッド・5段階文字・1影・1アクセント・シナリオピル）を満たすこと。"""
    _, _, html = _get(f"{design_server_url}/")
    for marker in (
        "--font-num:",
        "--fs-xs: 12px;",
        "--fs-sm: 14px;",
        "--fs-md: 18px;",
        "--fs-lg: 24px;",
        "--fs-xl: 36px;",
        "--sp-1: 8px;",
        "--sp-2: 16px;",
        "--sp-3: 24px;",
        "--sp-4: 32px;",
        "--sp-6: 48px;",
        "--radius-card: 16px;",
        "--radius-panel: 10px;",
        "--radius-control: 8px;",
        "--radius-tag: 6px;",
        "total-hero-card",
        "kpi-row-3",
        'id="cardMainChart"',
        'data-scenario="baseline"',
        'data-scenario="us_down10"',
        'data-scenario="fx_down5"',
        "Base",
        "US -10%",
        "FX -5%",
        "tabular-nums lining-nums",
        "num-unit",
        "1.5px dashed var(--assump-border)",
        'id="valProfileDailyVol"',
        'id="valProfileMdd"',
        'id="totalSparkline"',
    ):
        assert marker in html

    assert "border-radius: 999px" not in html
    assert "linear-gradient" not in html
    assert "backdrop-filter" not in html
    assert "MODE_ICONS" not in html
    assert "⚠" not in html
    assert "⚡" not in html

    _, _, shell_js = _get(f"{design_server_url}/shell.js")
    assert "linear-gradient" not in shell_js
    assert "backdrop-filter" not in shell_js
    assert "border-radius:999px" not in shell_js
    assert "MODE_ICONS" not in shell_js
    assert "ICONS.brand" not in shell_js
    assert '<a href="/" class="rl-brand">RiskLens</a>' in shell_js
    assert '<a href="/" class="rl-mobile-title">RiskLens</a>' in shell_js
    assert 'width="14"' not in shell_js

    _, _, shock_html = _get(f"{design_server_url}/shock")
    assert "⚠" not in shock_html
    assert "⚡" not in shock_html


def test_all_six_pages_load_unified_theme_and_shell_with_zero_external_frameworks(
    design_server_url: str,
) -> None:
    """全6画面が theme.css・shell.js・viewport meta・tabular-nums を備え外部重いフレームワーク非依存であること。"""
    for route in ("/", "/shock", "/charts", "/portfolio", "/optimization", "/compare"):
        st, ct, html = _get(f"{design_server_url}{route}")
        assert st == 200
        assert "text/html" in ct
        assert 'href="/theme.css"' in html
        assert 'src="/shell.js"' in html
        assert 'name="viewport"' in html
        assert "tabular-nums" in html
        # Zero external CDN / heavy JS frameworks
        assert "cdn.jsdelivr.net" not in html
        assert "unpkg.com" not in html
        assert "react" not in html.lower()
        assert "bootstrap" not in html.lower()


def test_compare_and_portfolio_tables_are_wrapped_against_mobile_overflow(
    design_server_url: str,
) -> None:
    """モバイル390pxでの横スクロール防止のため、比較・ポートフォリオ・最適化の表が .table-wrap で保護されていること。"""
    _, _, cmp_html = _get(f"{design_server_url}/compare")
    assert '<div class="table-wrap"><table id="heat"></table></div>' in cmp_html
    assert '<div class="table-wrap"><table id="stats"></table></div>' in cmp_html

    _, _, pf_html = _get(f"{design_server_url}/portfolio")
    assert '<div class="table-wrap"><table>' in pf_html

    _, _, opt_html = _get(f"{design_server_url}/optimization")
    assert '<div class="table-wrap"><table id="weights"></table></div>' in opt_html
    assert '<div class="table-wrap"><table id="risk"></table></div>' in opt_html
    assert '<div class="table-wrap"><table id="contributions"></table></div>' in opt_html
