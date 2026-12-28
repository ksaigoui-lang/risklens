"""Tests for Task 3: Gitignored local holdings persistence, restart restoration, delete, and repo safety."""

from __future__ import annotations

import json
import subprocess
import threading
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import pytest

from risklens.dashboard_server import create_dashboard_server
from risklens.holdings_store import (
    DEFAULT_HOLDINGS_STORE_PATH,
    delete_saved_holdings,
    load_saved_holdings_bundle,
    save_local_holdings,
)
from risklens.local_loader import DEFAULT_REPO_ROOT, UnprotectedLocalDataPathError


def _http_json(url: str, *, method: str = "GET", payload: Any = None) -> tuple[int, dict[str, Any]]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=5) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as err:
        return err.code, json.loads(err.read().decode("utf-8"))


def _start_server(store_path: Path):
    server = create_dashboard_server(host="127.0.0.1", port=0, holdings_store_path=store_path)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, thread, f"http://127.0.0.1:{port}"


def _stop_server(server, thread) -> None:
    server.shutdown()
    server.server_close()
    thread.join(timeout=3)


def test_save_restart_restore_and_delete_roundtrip(tmp_path: Path) -> None:
    """保有（ティッカー・金額）を保存 → サーバ再起動で自動復元 → 削除ボタンAPIで完全削除され合成デモ復帰。"""
    store_path = tmp_path / "holdings.local.json"

    # 1. Start fresh server: no saved file -> demo mode
    srv1, th1, base1 = _start_server(store_path)
    try:
        st, info = _http_json(f"{base1}/api/holdings")
        assert st == 200
        assert info["has_saved_holdings"] is False

        st, dash_init = _http_json(f"{base1}/api/dashboard?mode=auto")
        assert st == 200
        assert dash_init["view_mode"] == "demo"

        # Save local holdings (US $4,000 @ 150 = 600,000 JPY + JP 400,000 JPY = 1,000,000 JPY)
        st, saved = _http_json(
            f"{base1}/api/holdings",
            method="POST",
            payload={
                "usdjpy": 150.0,
                "valuation_as_of": "2026-12-28 15:30 JST",
                "holdings": [
                    {"symbol": "AAPL", "asset_class": "us_equity", "market_value_native": 4000},
                    {"symbol": "7203.T", "asset_class": "jp_equity", "market_value_native": 400000},
                ],
            },
        )
        assert st == 200
        assert saved["has_saved_holdings"] is True
        assert store_path.exists()
        assert saved["dashboard"]["view_mode"] == "local"
        assert saved["dashboard"]["mode_badge"] == "実保有"
        assert saved["dashboard"]["portfolio"]["total_base_value_jpy"] == pytest.approx(1_000_000.0)
        assert saved["dashboard"]["shock_preset"]["summary"]["total_pnl_jpy"] == pytest.approx(-87_000.0)
    finally:
        _stop_server(srv1, th1)

    # 2. Restart a brand-new server pointing to the same store file -> automatically restored!
    srv2, th2, base2 = _start_server(store_path)
    try:
        st, info2 = _http_json(f"{base2}/api/holdings")
        assert st == 200
        assert info2["has_saved_holdings"] is True
        assert [h["symbol"] for h in info2["holdings"]] == ["AAPL", "7203.T"]
        assert info2["usdjpy"] == pytest.approx(150.0)

        st, dash_restored = _http_json(f"{base2}/api/dashboard?mode=auto")
        assert st == 200
        assert dash_restored["view_mode"] == "local"
        assert dash_restored["is_real_holdings"] is True
        assert dash_restored["portfolio"]["total_base_value_jpy"] == pytest.approx(1_000_000.0)
        assert dash_restored["shock_preset"]["summary"]["total_pnl_jpy"] == pytest.approx(-87_000.0)

        # /api/initial on shock screen also sees the restored local holdings
        st, shock_init = _http_json(f"{base2}/api/initial")
        assert st == 200
        assert shock_init["has_local_bundle"] is True
        assert shock_init["initial_result"]["is_demo"] is False

        # Delete saved holdings via DELETE /api/holdings
        st, del_res = _http_json(f"{base2}/api/holdings", method="DELETE")
        assert st == 200
        assert del_res["deleted"] is True
        assert del_res["has_saved_holdings"] is False
        assert not store_path.exists()

        # Immediate fallback to demo on mode=auto
        st, dash_after_del = _http_json(f"{base2}/api/dashboard?mode=auto")
        assert st == 200
        assert dash_after_del["view_mode"] == "demo"
    finally:
        _stop_server(srv2, th2)

    # 3. Third restart confirms deleted holdings stay gone (clean demo startup)
    srv3, th3, base3 = _start_server(store_path)
    try:
        st, dash3 = _http_json(f"{base3}/api/dashboard?mode=auto")
        assert st == 200
        assert dash3["view_mode"] == "demo"
        assert dash3["has_local_holdings"] is False
    finally:
        _stop_server(srv3, th3)


def test_saved_holdings_file_is_gitignored_and_never_enters_repo() -> None:
    """保存ファイルが .gitignore 対象であり、保存しても git status に一切現れないこと・非除外パスは拒否されること。"""
    # 1. Default store path itself must be ignored by git
    chk = subprocess.run(
        ["git", "check-ignore", "-q", str(DEFAULT_HOLDINGS_STORE_PATH)],
        cwd=str(DEFAULT_REPO_ROOT),
        check=False,
    )
    assert chk.returncode == 0, f"{DEFAULT_HOLDINGS_STORE_PATH} must be ignored by .gitignore"

    # 2. Saving into local_data/*.local.json inside repo must NEVER show up in `git status --porcelain`
    probe_path = DEFAULT_REPO_ROOT / "local_data" / "_pytest_probe_holdings.local.json"
    local_dir_existed = probe_path.parent.exists()
    try:
        save_local_holdings(
            {
                "usdjpy": 150.0,
                "holdings": [
                    {"symbol": "7203.T", "asset_class": "jp_equity", "market_value_native": 500000},
                ],
            },
            probe_path,
        )
        assert probe_path.exists()

        chk_probe = subprocess.run(
            ["git", "check-ignore", "-q", str(probe_path)],
            cwd=str(DEFAULT_REPO_ROOT),
            check=False,
        )
        assert chk_probe.returncode == 0

        git_status = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=all"],
            cwd=str(DEFAULT_REPO_ROOT),
            capture_output=True,
            text=True,
            check=True,
        )
        assert "_pytest_probe_holdings.local.json" not in git_status.stdout
        assert "local_data/" not in git_status.stdout

        # Also verify reload & delete work on repo-local gitignored path
        restored = load_saved_holdings_bundle(probe_path)
        assert restored is not None
        assert restored.holdings_snapshot.holdings[0].symbol == "7203.T"
        assert delete_saved_holdings(probe_path) is True
        assert not probe_path.exists()
    finally:
        if probe_path.exists():
            probe_path.unlink()
        if not local_dir_existed and probe_path.parent.exists():
            try:
                probe_path.parent.rmdir()
            except OSError:
                pass

    # 3. Attempting to save to a tracked/unprotected repo path is explicitly refused
    for unsafe_path in (
        DEFAULT_REPO_ROOT / "holdings.json",
        DEFAULT_REPO_ROOT / "src" / "risklens" / "holdings.json",
        DEFAULT_REPO_ROOT / "docs" / "my_portfolio.json",
    ):
        with pytest.raises(UnprotectedLocalDataPathError):
            save_local_holdings(
                {"holdings": [{"symbol": "7203.T", "asset_class": "jp_equity", "market_value_native": 100000}]},
                unsafe_path,
            )
        assert not unsafe_path.exists()


def test_holdings_store_rejects_demo_mixing_and_invalid_inputs(tmp_path: Path) -> None:
    """DEMOコード混入・USD/JPY欠損・負の金額は HTTP 400 で拒否しファイルを作成しないこと。"""
    store_path = tmp_path / "holdings.local.json"
    srv, th, base = _start_server(store_path)
    try:
        # Demo symbol rejected
        st, err = _http_json(
            f"{base}/api/holdings",
            method="POST",
            payload={
                "usdjpy": 150.0,
                "holdings": [{"symbol": "DEMO-US-A", "asset_class": "us_equity", "market_value_native": 1000}],
            },
        )
        assert st == 400
        assert err["error_code"] == "demo_mode_mixing"
        assert not store_path.exists()

        # Missing USD/JPY with US equity rejected (no zero-fill)
        st, err = _http_json(
            f"{base}/api/holdings",
            method="POST",
            payload={
                "usdjpy": None,
                "holdings": [{"symbol": "AAPL", "asset_class": "us_equity", "market_value_native": 1000}],
            },
        )
        assert st == 400
        assert err["error_code"] == "missing_fx_rate"
        assert not store_path.exists()

        # Negative amount rejected
        st, err = _http_json(
            f"{base}/api/holdings",
            method="POST",
            payload={
                "holdings": [{"symbol": "7203.T", "asset_class": "jp_equity", "market_value_native": -100}],
            },
        )
        assert st == 400
        assert not store_path.exists()

        # Dashboard HTML exposes save and delete controls
        with urllib.request.urlopen(f"{base}/", timeout=5) as resp:
            html = resp.read().decode("utf-8")
        assert 'id="saveHoldingsBtn"' in html
        assert 'id="deleteHoldingsBtn"' in html
        assert "local_data/holdings.local.json" in html
    finally:
        _stop_server(srv, th)
