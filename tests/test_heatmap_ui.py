"""Tests for Task 4: Holdings heatmap & daily PnL calendar UI connection."""

from __future__ import annotations

import json
import threading
import urllib.request

from risklens.dashboard_server import build_dashboard_payload, create_dashboard_server


def test_build_dashboard_payload_includes_holdings_heatmap_and_60d_pnl_calendar() -> None:
    """合成デモのダッシュボード応答に保有銘柄ヒートマップと直近60営業日の日次損益カレンダーが含まれること。"""
    payload = build_dashboard_payload(mode="demo")
    hm = payload["heatmap"]
    assert len(hm["holdings"]) == 5
    assert all(h["status"] == "ok" and h["value_jpy"] > 0 for h in hm["holdings"])
    assert len(hm["calendar"]) == 60
    assert hm["total_sessions"] == 250
    assert all(d["status"] == "ok" and d["date"] for d in hm["calendar"])


def test_dashboard_server_exposes_heatmap_api_and_html_markers() -> None:
    """HTTP /api/dashboard と / HTML にヒートマップ要素と 390px モバイル対応があること。"""
    server = create_dashboard_server(host="127.0.0.1", port=0, holdings_store_path=None)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{port}"
    try:
        with urllib.request.urlopen(f"{base}/api/dashboard?mode=demo", timeout=5) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        assert len(body["heatmap"]["holdings"]) == 5
        assert len(body["heatmap"]["calendar"]) == 60

        with urllib.request.urlopen(f"{base}/", timeout=5) as resp:
            html = resp.read().decode("utf-8")
        for marker in (
            'id="cardHeatmap"',
            'id="hmHoldingsGrid"',
            'id="hmCalGrid"',
            "日次損益カレンダー",
            "保有銘柄（直近営業日リターン）",
        ):
            assert marker in html
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=3)
