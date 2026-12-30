"""Tests for Task 2: Unified Linear-style sidebar shell, single-port routing, and zero broken links."""

from __future__ import annotations

import json
import re
import threading
import urllib.error
import urllib.request
from typing import Any

import pytest

from risklens.dashboard_server import create_dashboard_server
from risklens.shock import DataMode


@pytest.fixture(scope="module")
def unified_server_url():
    server = create_dashboard_server(
        host="127.0.0.1",
        port=0,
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


def _fetch_text(url: str) -> tuple[int, str, str]:
    with urllib.request.urlopen(url, timeout=5) as resp:
        ctype = resp.headers.get("Content-Type", "")
        return resp.status, ctype, resp.read().decode("utf-8")


def test_all_unified_pages_and_sidebar_navigation_links_resolve(unified_server_url: str) -> None:
    """サイドバーの「概要・ショック・チャート・仮想PF・最適化・比較」全ページが単一ポートで200応答しリンク切れゼロ。"""
    pages = {
        "/": ("RiskLens | Overview", 'content="dashboard"'),
        "/shock": ("ショック試算", 'content="shock"'),
        "/charts": ("個別銘柄の推移", 'content="charts"'),
        "/portfolio": ("仮想ポートフォリオ", 'content="portfolio"'),
        "/optimization": ("仮想ポートフォリオの配分比較", 'content="optimization"'),
        "/compare": ("銘柄比較と相関", 'content="compare"'),
    }

    # Verify shell.js contains all 5 main nav items + portfolio sub-item (English UI chrome)
    status, ctype, shell_js = _fetch_text(f"{unified_server_url}/shell.js")
    assert status == 200
    assert "javascript" in ctype
    for nav_href, nav_label in (
        ("/", "Overview"),
        ("/shock", "Shock"),
        ("/charts", "Charts"),
        ("/portfolio", "Portfolio"),
        ("/optimization", "Optimization"),
        ("/compare", "Compare"),
    ):
        assert f'href: "{nav_href}"' in shell_js
        assert f'label: "{nav_label}"' in shell_js

    discovered_internal_links: set[str] = set()
    href_re = re.compile(r'href="(/[^"#?]*)(?:[#?][^"]*)?"')
    src_re = re.compile(r'src="(/[^"#?]*)"')

    for route, (title_marker, nav_meta_marker) in pages.items():
        st, ct, html = _fetch_text(f"{unified_server_url}{route}")
        assert st == 200
        assert "text/html" in ct
        assert title_marker in html
        assert nav_meta_marker in html
        assert '<script src="/shell.js" defer></script>' in html

        for match in href_re.findall(html):
            discovered_internal_links.add(match)
        for match in src_re.findall(html):
            discovered_internal_links.add(match)

    # Confirm compare page includes diversification & rolling pairs panels
    _, _, cmp_html = _fetch_text(f"{unified_server_url}/compare")
    assert "銘柄数と年率ボラティリティ" in cmp_html
    assert "ローリング相関（60日）" in cmp_html

    # Confirm charts <-> portfolio links are wired cleanly on unified port
    _, _, charts_html = _fetch_text(f"{unified_server_url}/charts")
    assert 'href="/portfolio"' in charts_html
    _, _, pf_html = _fetch_text(f"{unified_server_url}/portfolio")
    assert 'href="/charts"' in pf_html

    # Every single internal href / script src discovered across all pages must return HTTP 200
    assert discovered_internal_links
    for link in sorted(discovered_internal_links):
        st, _, _ = _fetch_text(f"{unified_server_url}{link}")
        assert st == 200, f"Broken internal link: {link}"


def test_single_port_serves_all_backend_apis_without_collision(unified_server_url: str) -> None:
    """単一ポート上で概要・ショック・チャート・仮想PF・最適化・比較の全APIが正常応答すること。"""
    # 1. Dashboard API
    st, _, body = _fetch_text(f"{unified_server_url}/api/dashboard?mode=demo")
    assert st == 200
    assert json.loads(body)["portfolio"]["total_base_value_jpy"] == pytest.approx(1_200_000.0)

    # 2. Shock GET /api/initial + POST /api/calculate + POST /api/report.md
    st, _, init_body = _fetch_text(f"{unified_server_url}/api/initial")
    assert st == 200
    init_data = json.loads(init_body)
    assert init_data["initial_result"]["is_demo"] is True

    calc_payload: dict[str, Any] = {
        "data_mode": DataMode.DEMO.value,
        "valuation_as_of": init_data["initial_result"]["valuation_as_of"],
        "usdjpy": init_data["initial_result"]["usdjpy"],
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
            for h in init_data["initial_result"]["holdings"]
        ],
    }
    req = urllib.request.Request(
        f"{unified_server_url}/api/calculate",
        data=json.dumps(calc_payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=5) as resp:
        assert resp.status == 200
        calc_res = json.loads(resp.read().decode("utf-8"))
    assert calc_res["summary"]["total_pnl_jpy"] == pytest.approx(-87_000.0)

    md_req = urllib.request.Request(
        f"{unified_server_url}/api/report.md",
        data=json.dumps(calc_payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(md_req, timeout=5) as resp:
        assert resp.status == 200
        assert "text/markdown" in resp.headers.get("Content-Type", "")
        assert "-87,000円" in resp.read().decode("utf-8")

    # 3. Charts /history & Portfolio /basket
    st, _, hist_body = _fetch_text(f"{unified_server_url}/history?ticker=DEMO")
    assert st == 200
    assert len(json.loads(hist_body)) == 256

    st, _, basket_body = _fetch_text(f"{unified_server_url}/basket?mode=demo")
    assert st == 200
    assert len(json.loads(basket_body)["rows"]) == 251

    # 4. Optimization /analysis & /report.md
    st, _, opt_body = _fetch_text(f"{unified_server_url}/analysis?mode=demo&days=250&rf=none")
    assert st == 200
    assert len(json.loads(opt_body)["frontier"]) == 41

    st, ct, opt_md = _fetch_text(f"{unified_server_url}/report.md?mode=demo&days=250&rf=none")
    assert st == 200
    assert "text/markdown" in ct
    assert "仮想ポートフォリオ配分比較レポート" in opt_md

    # 5. Comparison /compare?mode=demo (JSON, distinct from GET /compare HTML page)
    st, ct, cmp_body = _fetch_text(f"{unified_server_url}/compare?mode=demo")
    assert st == 200
    assert "application/json" in ct
    cmp_data = json.loads(cmp_body)
    assert len(cmp_data["paths"]) == 8
    assert "curve" in cmp_data
    assert "pairs" in cmp_data


def test_unified_server_rejects_path_traversal(unified_server_url: str) -> None:
    """許可リスト外の静的ファイル・パストラバーサルは 404 で拒否されること。"""
    for bad_path in ("/../prices.py", "/dashboard_server.py", "/unknown-page"):
        with pytest.raises(urllib.error.HTTPError) as exc_info:
            urllib.request.urlopen(f"{unified_server_url}{bad_path}", timeout=5)
        assert exc_info.value.code == 404
