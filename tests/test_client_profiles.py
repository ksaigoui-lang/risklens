"""Tests for Task 1: per-customer profile storage outside repo, switching, report name toggle, and disclaimers."""
from __future__ import annotations

import json
import os
import stat
import threading
import urllib.request
from pathlib import Path

import pytest

from risklens.client_profiles import (
    PAST_DATA_DISCLAIMER,
    ClientProfile,
    ClientProfileStore,
    FundMappingEntry,
    InvalidProfileDataError,
    ProfileNotFoundError,
    ProfileStorageSecurityError,
    build_synthetic_demo_profiles,
    ensure_outside_git_repo,
)
from risklens.dashboard_server import create_dashboard_server
from risklens.fund_proxy import Benchmark, fund_risk
from risklens.jpy_returns import generate_demo_price_history
from risklens.prices import FX
from risklens.report_export import (
    render_optimization_report_markdown,
    render_risk_report_markdown,
)
from risklens.risk_metrics import compute_historical_risk_report, historical_risk_to_dict
from risklens.shock import (
    DataMode,
    ShockScenario,
    calculate_shock,
    get_demo_portfolio,
    result_to_dict,
)
from risklens.shock_server import create_server

REPO_ROOT = Path(__file__).resolve().parents[1]
SBI_FIXTURE_CSV = REPO_ROOT / "tests" / "fixtures" / "brokers" / "sbi-utf-8.csv"
RAKUTEN_FIXTURE_CSV = REPO_ROOT / "tests" / "fixtures" / "brokers" / "rakuten-utf-8.csv"


def test_synthetic_customers_a_and_b_isolated_storage_and_switching(tmp_path: Path) -> None:
    """合成顧客A・Bの保有JSON・投信マッピング・メモが別ファイルで分離保存され、切替が正しく動作すること。"""
    store = ClientProfileStore(tmp_path / "clients")
    client_a, client_b = build_synthetic_demo_profiles()

    dir_a = store.save_profile(client_a)
    dir_b = store.save_profile(client_b)

    # Separate files exist per customer
    for pdir in (dir_a, dir_b):
        assert (pdir / "profile.json").is_file()
        assert (pdir / "holdings.local.json").is_file()
        assert (pdir / "fund_mappings.json").is_file()
        assert (pdir / "memo.txt").is_file()
        assert stat.S_IMODE(os.stat(pdir).st_mode) == 0o700
        assert stat.S_IMODE(os.stat(pdir / "holdings.local.json").st_mode) == 0o600
        assert stat.S_IMODE(os.stat(pdir / "fund_mappings.json").st_mode) == 0o600
        assert stat.S_IMODE(os.stat(pdir / "memo.txt").st_mode) == 0o600

    # List profiles shows both customers
    listed = store.list_profiles()
    assert [row["profile_id"] for row in listed] == ["synthetic-client-a", "synthetic-client-b"]

    # Switch to A -> verify A's holdings, fund mappings, and memo
    active_a = store.set_active_profile("synthetic-client-a")
    assert store.get_active_profile_id() == "synthetic-client-a"
    assert active_a.display_name == "合成顧客A（架空）"
    assert [h.symbol for h in active_a.to_holding_inputs()] == [
        "DEMO-US-TECH",
        "DEMO-JP-CORE",
        "DEMO-CASH",
    ]
    benchmarks_a = active_a.to_fund_benchmarks()
    assert benchmarks_a == {
        "合成S&P500インデックスファンド": Benchmark(benchmark="^GSPC", currency="USD", fx_hedged=False)
    }
    assert "合成顧客Aメモ" in active_a.memo

    # Switch to B -> verify B is completely isolated from A
    active_b = store.set_active_profile("synthetic-client-b")
    assert store.get_active_profile_id() == "synthetic-client-b"
    loaded_active = store.get_active_profile()
    assert loaded_active is not None
    assert loaded_active.display_name == "合成顧客B（架空）"
    assert [h.symbol for h in loaded_active.to_holding_inputs()] == [
        "DEMO-US-IDX",
        "DEMO-JP-DIV",
        "DEMO-CASH",
    ]
    benchmarks_b = loaded_active.to_fund_benchmarks()
    assert set(benchmarks_b.keys()) == {
        "合成日経225連動ファンド",
        "合成為替ヘッジ付き米国債ファンド",
    }
    assert benchmarks_b["合成為替ヘッジ付き米国債ファンド"].fx_hedged is True
    assert "合成顧客Bメモ" in loaded_active.memo
    assert "合成顧客Aメモ" not in loaded_active.memo

    # Delete active profile clears active pointer
    assert store.delete_profile("synthetic-client-b") is True
    assert store.get_active_profile_id() is None
    assert store.get_active_profile() is None
    assert [row["profile_id"] for row in store.list_profiles()] == ["synthetic-client-a"]


def test_refuses_saving_profiles_inside_git_repository_and_via_symlinks(tmp_path: Path) -> None:
    """リポジトリ内（直下・local_data・サブディレクトリ・親辿り・シンボリックリンク経由）への保存を拒否すること。"""
    with pytest.raises(ProfileStorageSecurityError, match="リポジトリ内"):
        ClientProfileStore(REPO_ROOT / "clients")

    with pytest.raises(ProfileStorageSecurityError, match="リポジトリ内"):
        ClientProfileStore(REPO_ROOT / "local_data" / "clients")

    with pytest.raises(ProfileStorageSecurityError, match="リポジトリ内"):
        ensure_outside_git_repo(REPO_ROOT / "src" / ".." / "clients")

    # Symlink outside repo pointing into repo must be rejected
    symlink_into_repo = tmp_path / "repo-link"
    symlink_into_repo.symlink_to(REPO_ROOT)
    with pytest.raises(ProfileStorageSecurityError):
        ClientProfileStore(symlink_into_repo)
    with pytest.raises(ProfileStorageSecurityError, match="リポジトリ内"):
        ClientProfileStore(symlink_into_repo / "clients")

    # Fake standalone git worktree in tmp_path must also be rejected
    fake_repo = tmp_path / "fake-git-repo"
    (fake_repo / ".git").mkdir(parents=True)
    with pytest.raises(ProfileStorageSecurityError, match="リポジトリ内"):
        ClientProfileStore(fake_repo / "clients")


def test_refuses_invalid_profile_ids_and_missing_profiles(tmp_path: Path) -> None:
    """パストラバーサルや不正文字を含む profile_id と未登録IDを拒否すること。"""
    store = ClientProfileStore(tmp_path / "clients")
    for bad_id in ("", "../escape", "a/b", "client space", ".hidden"):
        with pytest.raises(InvalidProfileDataError):
            ClientProfile(
                profile_id=bad_id,
                display_name="不正テスト",
                holdings_data={"holdings": []},
            )

    with pytest.raises(ProfileNotFoundError):
        store.load_profile("does-not-exist")

    with pytest.raises(ProfileNotFoundError):
        store.set_active_profile("does-not-exist")


def test_import_broker_csv_into_customer_profile(tmp_path: Path) -> None:
    """証券CSV（fixture）を取り込んで顧客プロファイルにCSV変換済みJSON・投信マッピング・メモを保存できること。"""
    store = ClientProfileStore(tmp_path / "clients")
    profile = store.import_broker_csv(
        "synthetic-sbi-client",
        SBI_FIXTURE_CSV,
        display_name="合成SBI顧客（架空）",
        broker="sbi",
        usdjpy=150.0,
        fund_mappings={
            "合成全世界株式ファンド": FundMappingEntry(
                fund_name="合成全世界株式ファンド",
                benchmark="ACWI",
                currency="USD",
                fx_hedged=False,
            )
        },
        memo="合成SBI CSV取り込み確認メモ",
        is_synthetic=True,
    )
    reloaded = store.load_profile(profile.profile_id)
    assert reloaded.holdings_data["broker"] == "sbi"
    assert len(reloaded.holdings_data["holdings"]) >= 1
    holding_inputs = reloaded.to_holding_inputs()
    assert len(holding_inputs) >= 1
    assert "合成全世界株式ファンド" in reloaded.to_fund_benchmarks()
    assert reloaded.memo == "合成SBI CSV取り込み確認メモ"


def test_customer_profiles_integrate_with_fund_proxy_and_independent_updates(tmp_path: Path) -> None:
    """顧客A(SBI CSV)・顧客B(楽天 CSV)を自動判別で取り込み、メモ・投信マッピング個別更新と fund_risk 連携が分離動作すること。"""
    import pandas as pd

    store = ClientProfileStore(tmp_path / "clients")
    store.import_broker_csv(
        "synthetic-a",
        SBI_FIXTURE_CSV,
        display_name="合成顧客A（架空）",
        broker="auto",
        usdjpy=150.0,
        is_synthetic=True,
    )
    store.import_broker_csv(
        "synthetic-b",
        RAKUTEN_FIXTURE_CSV,
        display_name="合成顧客B（架空）",
        broker="auto",
        usdjpy=150.0,
        is_synthetic=True,
    )

    # Update fund mappings and memos independently per customer
    store.update_fund_mappings(
        "synthetic-a",
        {"合成ファンド甲": {"benchmark": "^GSPC", "currency": "USD", "fx_hedged": False}},
    )
    store.update_memo("synthetic-a", "顧客A：合成ファンド甲をS&P500で近似")

    store.update_fund_mappings(
        "synthetic-b",
        {"合成ファンド甲": {"benchmark": "^N225", "currency": "JPY", "fx_hedged": False}},
    )
    store.update_memo("synthetic-b", "顧客B：合成ファンド甲を日経225で近似")

    class _OfflineSource:
        def close(self, ticker: str, start: str, end: str) -> pd.Series:
            idx = pd.bdate_range(start, periods=5, freq="B")
            table = {
                "5803.T": [100.0, 101.0, 99.0, 100.0, 102.0],
                "123A.T": [50.0, 50.5, 49.5, 50.0, 51.0],
                "ZZQA": [200.0, 196.0, 198.0, 202.0, 200.0],
                "ZZQB": [80.0, 79.0, 81.0, 80.0, 82.0],
                "^GSPC": [5000.0, 4900.0, 4950.0, 5050.0, 5000.0],
                "^N225": [38000.0, 38380.0, 37900.0, 38100.0, 38500.0],
                FX: [150.0, 148.5, 149.0, 150.5, 150.0],
            }
            return pd.Series(table[ticker], index=idx, dtype="float64")

    src = _OfflineSource()

    active_a = store.set_active_profile("synthetic-a")
    risk_a = fund_risk(
        active_a.to_holding_inputs(),
        active_a.to_fund_benchmarks(),
        "2025-01-06",
        "2025-01-13",
        source=src,
        usdjpy_spot=150.0,
        is_synthetic_history=True,
    )
    assert len(risk_a.approximations) == 1
    assert risk_a.approximations[0].benchmark == "^GSPC"
    assert risk_a.approximations[0].currency == "USD"
    assert len(risk_a.excluded_funds) == 1  # 合成ファンド乙 is unmapped -> excluded

    active_b = store.set_active_profile("synthetic-b")
    risk_b = fund_risk(
        active_b.to_holding_inputs(),
        active_b.to_fund_benchmarks(),
        "2025-01-06",
        "2025-01-13",
        source=src,
        usdjpy_spot=150.0,
        is_synthetic_history=True,
    )
    assert len(risk_b.approximations) == 1
    assert risk_b.approximations[0].benchmark == "^N225"
    assert risk_b.approximations[0].currency == "JPY"
    assert active_b.memo == "顧客B：合成ファンド甲を日経225で近似"


def test_report_export_toggles_customer_name_and_includes_past_data_disclaimer() -> None:
    """レポート出力で顧客名入り/なしを切り替えられ、過去データ免責文言が常に含まれること。"""
    demo = get_demo_portfolio()
    px, fx = generate_demo_price_history()
    shock_res = calculate_shock(
        demo["holdings"],
        ShockScenario(us_equity_shock=-0.10, jp_equity_shock=0.0, fx_shock=-0.05, label="米株-10%＋ドル円-5%"),
        usdjpy=demo["usdjpy"],
        data_mode=DataMode.DEMO,
        valuation_as_of="2026-12-28 10:00 JST",
    )
    hist_report = compute_historical_risk_report(
        demo["holdings"], px, usdjpy_spot=demo["usdjpy"], usdjpy_history=fx, shock_result=shock_res
    )
    shock_dict = result_to_dict(shock_res)
    hist_dict = historical_risk_to_dict(hist_report)

    # 1. Default / include_customer_name=False -> customer name MUST NOT appear
    md_without = render_risk_report_markdown(
        shock_dict,
        hist_dict,
        customer_name="合成顧客A（架空）",
        include_customer_name=False,
    )
    assert "合成顧客A（架空）" not in md_without
    assert "対象顧客" not in md_without
    assert PAST_DATA_DISCLAIMER in md_without

    # 2. include_customer_name=True -> customer name & memo appear
    md_with = render_risk_report_markdown(
        shock_dict,
        hist_dict,
        customer_name="合成顧客A（架空）",
        include_customer_name=True,
        client_memo="合成メモテスト",
    )
    assert "合成顧客A（架空）" in md_with
    assert "**対象顧客**: 合成顧客A（架空）" in md_with
    assert "**顧客メモ**: 合成メモテスト" in md_with
    assert PAST_DATA_DISCLAIMER in md_with

    # 3. Optimization report also supports toggle + disclaimer
    sample_opt = {
        "mode_label": "合成デモ",
        "source_label": "合成系列",
        "start": "2025-01-01",
        "end": "2025-12-31",
        "n_observations": 250,
        "dropped_missing_days": 0,
        "asset_labels": ["A", "B"],
        "assumptions": {"annualization_factor": 252, "base_jpy": 1_000_000, "constraints": "合計100%"},
        "risk_free": {"is_fallback": True, "rate_percent": 0.0, "source_label": "0.00%"},
        "minimum": {"weights": [0.5, 0.5], "return": 0.05, "volatility": 0.12, "sharpe_rf0": 0.4, "sharpe_rf_market": 0.4, "var": 10000, "es": 12000},
        "sharpe": {"weights": [0.5, 0.5], "return": 0.05, "volatility": 0.12, "sharpe_rf0": 0.4, "sharpe_rf_market": 0.4, "var": 10000, "es": 12000},
        "parity": {"weights": [0.5, 0.5], "return": 0.05, "volatility": 0.12, "sharpe_rf0": 0.4, "sharpe_rf_market": 0.4, "var": 10000, "es": 12000},
        "equal": {"weights": [0.5, 0.5], "return": 0.05, "volatility": 0.12, "sharpe_rf0": 0.4, "sharpe_rf_market": 0.4, "var": 10000, "es": 12000},
    }
    opt_without = render_optimization_report_markdown(
        sample_opt, customer_name="合成顧客B（架空）", include_customer_name=False
    )
    opt_with = render_optimization_report_markdown(
        sample_opt, customer_name="合成顧客B（架空）", include_customer_name=True
    )
    assert "合成顧客B（架空）" not in opt_without
    assert "合成顧客B（架空）" in opt_with
    assert PAST_DATA_DISCLAIMER in opt_without
    assert PAST_DATA_DISCLAIMER in opt_with


def test_http_ui_and_report_endpoint_include_disclaimer_and_customer_name_toggle() -> None:
    """画面（dashboard / shock / shell.js）と `/api/report.md` の双方に免責文言と顧客名切替があること。"""
    server = create_dashboard_server(
        host="127.0.0.1",
        port=0,
        holdings_store_path=None,
        rf_fetcher=lambda c, s, e: (_ for _ in ()).throw(ValueError("offline test")),
    )
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{port}"
    try:
        with urllib.request.urlopen(f"{base}/", timeout=5) as resp:
            dash_html = resp.read().decode("utf-8")
        with urllib.request.urlopen(f"{base}/shock", timeout=5) as resp:
            shock_html = resp.read().decode("utf-8")
        with urllib.request.urlopen(f"{base}/shell.js", timeout=5) as resp:
            shell_js = resp.read().decode("utf-8")

        assert "過去データに基づく分析であり、将来の成果を保証するものではありません" in dash_html
        assert "過去データに基づく分析であり、将来の成果を保証するものではありません" in shock_html
        assert "過去データに基づく分析であり、将来の成果を保証しません" in shell_js

        with urllib.request.urlopen(f"{base}/api/initial", timeout=5) as resp:
            init = json.loads(resp.read().decode("utf-8"))

        base_payload = {
            "data_mode": DataMode.DEMO.value,
            "valuation_as_of": init["initial_result"]["valuation_as_of"],
            "usdjpy": init["initial_result"]["usdjpy"],
            "shocks": {"us_equity_shock": -0.10, "jp_equity_shock": 0.0, "fx_shock": -0.05},
            "holdings": [
                {
                    "symbol": h["symbol"],
                    "name": h["name"],
                    "asset_class": h["asset_class"],
                    "market_value_native": h["market_value_native"],
                }
                for h in init["initial_result"]["holdings"]
            ],
            "customer_name": "合成顧客A（架空）",
        }

        # With include_customer_name=False
        req_off = urllib.request.Request(
            f"{base}/api/report.md",
            data=json.dumps({**base_payload, "include_customer_name": False}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req_off, timeout=5) as resp:
            md_off = resp.read().decode("utf-8")
        assert "合成顧客A（架空）" not in md_off
        assert PAST_DATA_DISCLAIMER in md_off

        # With include_customer_name=True
        req_on = urllib.request.Request(
            f"{base}/api/report.md",
            data=json.dumps({**base_payload, "include_customer_name": True}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req_on, timeout=5) as resp:
            md_on = resp.read().decode("utf-8")
        assert "合成顧客A（架空）" in md_on
        assert PAST_DATA_DISCLAIMER in md_on
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=3)

    # Also verify standalone shock_server `/api/report.md` honors include_customer_name
    s_server = create_server(host="127.0.0.1", port=0)
    s_port = s_server.server_address[1]
    s_thread = threading.Thread(target=s_server.serve_forever, daemon=True)
    s_thread.start()
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{s_port}/api/initial", timeout=5) as resp:
            s_init = json.loads(resp.read().decode("utf-8"))
        req = urllib.request.Request(
            f"http://127.0.0.1:{s_port}/api/report.md",
            data=json.dumps(
                {
                    "data_mode": DataMode.DEMO.value,
                    "valuation_as_of": s_init["initial_result"]["valuation_as_of"],
                    "usdjpy": s_init["initial_result"]["usdjpy"],
                    "shocks": {"us_equity_shock": 0.0, "jp_equity_shock": 0.0, "fx_shock": 0.0},
                    "holdings": [
                        {
                            "symbol": h["symbol"],
                            "name": h["name"],
                            "asset_class": h["asset_class"],
                            "market_value_native": h["market_value_native"],
                        }
                        for h in s_init["initial_result"]["holdings"]
                    ],
                    "customer_name": "合成顧客B（架空）",
                    "include_customer_name": True,
                }
            ).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=5) as resp:
            s_md = resp.read().decode("utf-8")
        assert "合成顧客B（架空）" in s_md
        assert PAST_DATA_DISCLAIMER in s_md
    finally:
        s_server.shutdown()
        s_server.server_close()
        s_thread.join(timeout=3)
