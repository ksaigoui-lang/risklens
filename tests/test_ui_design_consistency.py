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
    """共有 theme.css が淡い紫1色アクセント・等幅右揃え・実線/破線アンバー・44pxタップ・390px対応を含むこと。"""
    st, ct, css = _get(f"{design_server_url}/theme.css")
    assert st == 200
    assert "text/css" in ct

    for token in (
        "--rl-bg: #faf9fd",
        "--rl-accent: #6d5ce7",
        "--rl-assump-border: #d97706",
        "1.5px dashed var(--rl-assump-border)",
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


def test_dashboard_home_uses_mercury_hierarchy_and_moomoo_numeral_tokens(
    design_server_url: str,
) -> None:
    """ダッシュボードホームが Mercury 総額主役階層（2.85rem）と moomoo 風中太500-600・詰め字間・等幅数字を備えること。"""
    _, _, html = _get(f"{design_server_url}/")
    for marker in (
        "--font-num:",
        "font-size: 2.85rem;",
        "font-weight: 600;",
        "letter-spacing: -0.04em;",
        "tabular-nums lining-nums",
        "num-unit",
        "1.5px dashed var(--assump-border)",
    ):
        assert marker in html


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
