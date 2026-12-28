"""Tests for Task 2 local CSV/JSON loader, repo protection, mode isolation, and data validation."""

from __future__ import annotations

import json
import threading
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from risklens.jpy_returns import build_jpy_return_panel
from risklens.local_loader import (
    CurrencyUnitMismatchError,
    DateAlignmentError,
    DemoModeMixingError,
    LocalHoldingsSnapshot,
    MissingOrInvalidPriceError,
    UnprotectedLocalDataPathError,
    load_local_holdings,
    load_local_portfolio_bundle,
    load_local_price_history,
    verify_local_data_path_safety,
)
from risklens.risk_metrics import compute_historical_risk_report
from risklens.shock import (
    AssetClass,
    DataMode,
    InvalidHoldingError,
    MissingFxRateError,
    ShockScenario,
    calculate_shock,
)
from risklens.shock_server import create_server


# ---------------------------------------------------------------------------
# 1. Repository protection & Demo vs Local mode separation
# ---------------------------------------------------------------------------


def test_repo_path_protection_blocks_unignored_in_repo_files(tmp_path: Path) -> None:
    """公開repo直下などの非除外パスからの実データ読込を拒否し、repo外または除外対象のみ許可する"""
    fake_repo = tmp_path / "repo"
    fake_repo.mkdir()
    outside_dir = tmp_path / "outside_private"
    outside_dir.mkdir()

    csv_body = "symbol,name,asset_class,currency,market_value_native\nCASH1,現金,jpy_cash,JPY,100000\n"

    # 1. Unprotected in-repo paths MUST raise UnprotectedLocalDataPathError
    bad_root_file = fake_repo / "real_holdings.csv"
    bad_root_file.write_text(csv_body, encoding="utf-8")
    with pytest.raises(UnprotectedLocalDataPathError):
        verify_local_data_path_safety(bad_root_file, repo_root=fake_repo)
    with pytest.raises(UnprotectedLocalDataPathError):
        load_local_holdings(bad_root_file, repo_root=fake_repo)

    bad_src_dir = fake_repo / "src"
    bad_src_dir.mkdir()
    bad_src_file = bad_src_dir / "holdings.json"
    bad_src_file.write_text('{"holdings": []}', encoding="utf-8")
    with pytest.raises(UnprotectedLocalDataPathError):
        verify_local_data_path_safety(bad_src_file, repo_root=fake_repo)

    # 2. Protected gitignored paths inside repo ARE allowed
    local_data_dir = fake_repo / "local_data"
    local_data_dir.mkdir()
    ok_local_dir_file = local_data_dir / "holdings.csv"
    ok_local_dir_file.write_text(csv_body, encoding="utf-8")
    snap1 = load_local_holdings(ok_local_dir_file, repo_root=fake_repo)
    assert snap1.data_mode == DataMode.LOCAL

    ok_suffix_file = fake_repo / "portfolio.local.csv"
    ok_suffix_file.write_text(csv_body, encoding="utf-8")
    snap2 = load_local_holdings(ok_suffix_file, repo_root=fake_repo)
    assert snap2.data_mode == DataMode.LOCAL

    # 3. Outside-repo path IS allowed
    outside_file = outside_dir / "holdings.csv"
    outside_file.write_text(csv_body, encoding="utf-8")
    snap3 = load_local_holdings(outside_file, repo_root=fake_repo)
    assert snap3.data_mode == DataMode.LOCAL


def test_demo_mode_mixing_rejected_in_holdings_and_prices(tmp_path: Path) -> None:
    """ローカルファイルに data_mode='demo' や DEMO-* 銘柄を混ぜることを厳格に拒否する"""
    bad_json = tmp_path / "demo_claim.json"
    bad_json.write_text(
        json.dumps(
            {
                "data_mode": "demo",
                "holdings": [
                    {"symbol": "ETF1", "asset_class": "jp_equity", "currency": "JPY", "market_value_native": 100000}
                ],
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(DemoModeMixingError):
        load_local_holdings(bad_json)

    bad_sym_csv = tmp_path / "demo_sym.csv"
    bad_sym_csv.write_text(
        "symbol,name,asset_class,currency,market_value_native\nDEMO-US-A,架空,us_equity,USD,1000\n",
        encoding="utf-8",
    )
    with pytest.raises(DemoModeMixingError):
        load_local_holdings(bad_sym_csv)

    bad_px_csv = tmp_path / "demo_px.csv"
    bad_px_csv.write_text(
        "date,DEMO-JP-A\n2026-01-05,1000\n2026-01-06,1010\n",
        encoding="utf-8",
    )
    with pytest.raises(DemoModeMixingError):
        load_local_price_history(bad_px_csv)


# ---------------------------------------------------------------------------
# 2. Holdings CSV/JSON loading & exact verification example (-87,000 JPY)
# ---------------------------------------------------------------------------


def test_holdings_csv_quantity_times_price_matches_87000_verification(tmp_path: Path) -> None:
    """検算例: 数量×単価 CSV (米株 20株×$200=$4,000, 国内株 400株×1,000円=400,000円, USD/JPY=150)
    => 米株-10%・国内株0%・ドル円-5% で -60,000 / -30,000 / +3,000 / 合計 -87,000円
    """
    holdings_csv = tmp_path / "holdings.csv"
    # Include UTF-8 BOM and comma formatting to test realistic broker/spreadsheet CSV exports
    holdings_csv.write_text(
        "\ufeff# Local fictional test portfolio\n"
        "symbol,name,asset_class,currency,unit,quantity,unit_price_native\n"
        'US_ETF,米国株インデックス,us_equity,USD,USD,20,"$200.00"\n'
        'JP_ETF,国内株インデックス,jp_equity,JPY,円,400,"1,000"\n',
        encoding="utf-8",
    )

    snap: LocalHoldingsSnapshot = load_local_holdings(holdings_csv, usdjpy_override=150.0)
    assert snap.data_mode == DataMode.LOCAL
    assert snap.usdjpy == pytest.approx(150.0)
    assert len(snap.holdings) == 2

    res = calculate_shock(
        snap.holdings,
        ShockScenario(us_equity_shock=-0.10, jp_equity_shock=0.0, fx_shock=-0.05),
        usdjpy=snap.usdjpy,
        data_mode=snap.data_mode,
    )
    assert res.is_demo is False
    assert res.total_base_value_jpy == pytest.approx(1_000_000.0)
    assert res.total_local_equity_pnl_jpy == pytest.approx(-60_000.0)
    assert res.total_fx_pnl_jpy == pytest.approx(-30_000.0)
    assert res.total_cross_term_pnl_jpy == pytest.approx(3_000.0)
    assert res.total_pnl_jpy == pytest.approx(-87_000.0)


# ---------------------------------------------------------------------------
# 3. Currency & Unit Scale Validation (通貨単位の検証)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "csv_row,expected_err",
    [
        # Missing currency column value
        ("US1,米株,us_equity,,USD,1000", CurrencyUnitMismatchError),
        # US equity mistakenly given in JPY (would cause 150x FX double conversion!)
        ("US1,米株,us_equity,JPY,JPY,600000", CurrencyUnitMismatchError),
        # JP equity mistakenly given in USD
        ("JP1,国内株,jp_equity,USD,USD,2000", CurrencyUnitMismatchError),
        # Non-canonical scaled units: 万円 / 千円 / cents
        ("JP1,国内株,jp_equity,JPY,万円,40", CurrencyUnitMismatchError),
        ("JP1,国内株,jp_equity,千円,,400", CurrencyUnitMismatchError),
        ("US1,米株,us_equity,USD,cents,400000", CurrencyUnitMismatchError),
        # Currency symbol prefix mismatch (¥ on USD row, $ on JPY row, 万円 suffix in value)
        ("US1,米株,us_equity,USD,USD,¥4000", CurrencyUnitMismatchError),
        ("JP1,国内株,jp_equity,JPY,JPY,$4000", CurrencyUnitMismatchError),
        ("JP1,国内株,jp_equity,JPY,JPY,40万円", CurrencyUnitMismatchError),
    ],
)
def test_holdings_currency_and_unit_scale_mismatches_rejected(
    tmp_path: Path, csv_row: str, expected_err: type[Exception]
) -> None:
    p = tmp_path / "bad_currency.csv"
    p.write_text(
        "symbol,name,asset_class,currency,unit,market_value_native\n" + csv_row + "\n",
        encoding="utf-8",
    )
    with pytest.raises(expected_err):
        load_local_holdings(p)


def test_holdings_inconsistent_qty_price_vs_market_value_and_inverted_fx_rejected(
    tmp_path: Path,
) -> None:
    # 10 shares * $200 = $2,000, but market_value_native says 300,000 (likely JPY value entered in USD column!)
    p_mismatch = tmp_path / "qty_mv_mismatch.csv"
    p_mismatch.write_text(
        "symbol,name,asset_class,currency,quantity,unit_price_native,market_value_native\n"
        "US1,米株,us_equity,USD,10,200,300000\n",
        encoding="utf-8",
    )
    with pytest.raises(CurrencyUnitMismatchError):
        load_local_holdings(p_mismatch)

    # Inverted FX rate: 1 / 150 = 0.00667 USD per JPY instead of 150 JPY per USD
    p_inv_fx = tmp_path / "inv_fx.json"
    p_inv_fx.write_text(
        json.dumps(
            {
                "usdjpy": 0.00667,
                "holdings": [
                    {"symbol": "US1", "asset_class": "us_equity", "currency": "USD", "market_value_native": 1000}
                ],
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(CurrencyUnitMismatchError):
        load_local_holdings(p_inv_fx)


# ---------------------------------------------------------------------------
# 4. Missing Values & Date Alignment Validation (欠損・日付ズレの検証)
# ---------------------------------------------------------------------------


def test_holdings_and_prices_reject_missing_zero_fill_and_duplicates(tmp_path: Path) -> None:
    # Blank valuation in holdings CSV -> InvalidHoldingError (never filled with 0)
    h_blank = tmp_path / "blank_mv.csv"
    h_blank.write_text(
        "symbol,name,asset_class,currency,market_value_native\nJP1,国内株,jp_equity,JPY,\n",
        encoding="utf-8",
    )
    with pytest.raises(InvalidHoldingError):
        load_local_holdings(h_blank)

    # Duplicate ticker in holdings CSV -> InvalidHoldingError
    h_dup = tmp_path / "dup_sym.csv"
    h_dup.write_text(
        "symbol,name,asset_class,currency,market_value_native\n"
        "JP1,国内株1,jp_equity,JPY,100000\n"
        "JP1,国内株2,jp_equity,JPY,200000\n",
        encoding="utf-8",
    )
    with pytest.raises(InvalidHoldingError, match="重複"):
        load_local_holdings(h_dup)

    # Zero-filled missing quote (0.0) in price CSV -> MissingOrInvalidPriceError
    px_zero = tmp_path / "zero_quote.csv"
    px_zero.write_text(
        "date,JP1\n2026-01-05,1000\n2026-01-06,0\n2026-01-07,1010\n",
        encoding="utf-8",
    )
    with pytest.raises(MissingOrInvalidPriceError, match="0 以下"):
        load_local_price_history(px_zero)

    # Duplicate date in price CSV -> DateAlignmentError
    px_dup_date = tmp_path / "dup_date.csv"
    px_dup_date.write_text(
        "date,JP1\n2026-01-05,1000\n2026-01-05,1005\n2026-01-06,1010\n",
        encoding="utf-8",
    )
    with pytest.raises(DateAlignmentError, match="重複"):
        load_local_price_history(px_dup_date)


def test_price_history_date_mismatch_stale_lag_and_currency_conflict(tmp_path: Path) -> None:
    holdings_file = tmp_path / "h.json"
    holdings_file.write_text(
        json.dumps(
            {
                "usdjpy": 150.0,
                "holdings": [
                    {"symbol": "US_ETF", "name": "米株", "asset_class": "us_equity", "currency": "USD", "market_value_native": 2000},
                    {"symbol": "JP_ETF", "name": "日本株", "asset_class": "jp_equity", "currency": "JPY", "market_value_native": 300000},
                ],
            }
        ),
        encoding="utf-8",
    )
    snap = load_local_holdings(holdings_file)

    # 1. Stale FX series lagging equities by 14 days (> max_end_date_lag_days=7) -> DateAlignmentError
    stale_px = tmp_path / "stale_fx.csv"
    stale_px.write_text(
        "date,US_ETF,JP_ETF,USDJPY\n"
        "2026-01-05,100,1000,150.0\n"
        "2026-01-06,101,1010,150.5\n"
        "2026-01-20,105,1030,\n",
        encoding="utf-8",
    )
    with pytest.raises(DateAlignmentError, match="最終日ズレ"):
        load_local_price_history(stale_px, required_holdings=snap.holdings, max_end_date_lag_days=7)

    # 2. Disjoint non-overlapping dates (common_aligned_days == 1 < min_common_days=2) -> DateAlignmentError
    disjoint_px = tmp_path / "disjoint.csv"
    disjoint_px.write_text(
        "date,US_ETF,JP_ETF,USDJPY\n"
        "2026-01-05,100,1000,150.0\n"
        "2026-01-06,101,,150.2\n"
        "2026-01-07,,1015,150.4\n",
        encoding="utf-8",
    )
    with pytest.raises(DateAlignmentError, match="共通非欠損日"):
        load_local_price_history(disjoint_px, required_holdings=snap.holdings, min_common_days=2)

    # 3. Tidy long CSV declaring wrong currency (JPY for US_ETF) -> CurrencyUnitMismatchError
    wrong_cur_long = tmp_path / "wrong_cur_long.csv"
    wrong_cur_long.write_text(
        "date,symbol,close,currency\n"
        "2026-01-05,US_ETF,15000,JPY\n"
        "2026-01-06,US_ETF,15100,JPY\n"
        "2026-01-05,JP_ETF,1000,JPY\n"
        "2026-01-06,JP_ETF,1010,JPY\n"
        "2026-01-05,USDJPY,150.0,JPY\n"
        "2026-01-06,USDJPY,150.5,JPY\n",
        encoding="utf-8",
    )
    with pytest.raises(CurrencyUnitMismatchError):
        load_local_price_history(wrong_cur_long, required_holdings=snap.holdings)

    # 4. Missing USDJPY column when US_EQUITY is held -> MissingFxRateError
    no_fx_px = tmp_path / "no_fx.csv"
    no_fx_px.write_text(
        "date,US_ETF,JP_ETF\n2026-01-05,100,1000\n2026-01-06,101,1010\n",
        encoding="utf-8",
    )
    with pytest.raises(MissingFxRateError):
        load_local_price_history(no_fx_px, required_holdings=snap.holdings)


# ---------------------------------------------------------------------------
# 5. End-to-end local bundle + independent pandas VaR/ES & server isolation check
# ---------------------------------------------------------------------------


def test_end_to_end_local_bundle_matches_independent_pandas_and_server_isolates_modes(
    tmp_path: Path,
) -> None:
    """ローカルCSV/JSON取込 -> 共通日アライン円建てVaR/ES が独立pandas計算と一致し、サーバ上でデモと分離される"""
    dates = pd.bdate_range("2026-01-05", periods=45)
    rng = np.random.default_rng(202612)
    us_vals = 200.0 * np.exp(np.cumsum(rng.normal(0.0003, 0.012, 45)))
    jp_vals = 2500.0 * np.exp(np.cumsum(rng.normal(0.0002, 0.010, 45)))
    fx_vals = 150.0 * np.exp(np.cumsum(rng.normal(0.0, 0.006, 45)))

    # Inject 2 asymmetric holidays (1 JP holiday, 1 US holiday)
    jp_vals_na = jp_vals.copy()
    us_vals_na = us_vals.copy()
    jp_vals_na[10] = np.nan
    us_vals_na[22] = np.nan

    # Write holdings JSON (omitting usdjpy so loader derives spot from latest USDJPY price!)
    holdings_json = tmp_path / "portfolio.local.json"
    holdings_json.write_text(
        json.dumps(
            {
                "holdings": [
                    {"symbol": "SPY_TEST", "name": "米国株テスト", "asset_class": "us_equity", "currency": "USD", "market_value_native": 2000.0},
                    {"symbol": "TOPIX_TEST", "name": "日本株テスト", "asset_class": "jp_equity", "currency": "JPY", "market_value_native": 300000.0},
                    {"symbol": "CASH_JPY", "name": "円預金", "asset_class": "jpy_cash", "currency": "JPY", "market_value_native": 100000.0},
                ]
            }
        ),
        encoding="utf-8",
    )

    # Write wide price CSV with currency header comment
    lines = ["# currency: SPY_TEST=USD, TOPIX_TEST=JPY", "date,SPY_TEST,TOPIX_TEST,USDJPY"]
    for dt_i, u_v, j_v, f_v in zip(dates, us_vals_na, jp_vals_na, fx_vals):
        u_str = "" if np.isnan(u_v) else f"{u_v:.8f}"
        j_str = "" if np.isnan(j_v) else f"{j_v:.8f}"
        lines.append(f"{dt_i.strftime('%Y-%m-%d')},{u_str},{j_str},{f_v:.8f}")
    prices_csv = tmp_path / "prices.local.csv"
    prices_csv.write_text("\n".join(lines) + "\n", encoding="utf-8")

    bundle = load_local_portfolio_bundle(holdings_json, prices_csv, min_common_days=30)
    assert bundle.holdings_snapshot.data_mode == DataMode.LOCAL
    assert bundle.price_bundle is not None
    assert bundle.price_bundle.raw_union_days == 45
    assert bundle.price_bundle.dropped_asymmetric_days == 2
    assert bundle.price_bundle.common_aligned_days == 43
    assert bundle.effective_usdjpy == pytest.approx(float(fx_vals[-1]), rel=1e-7)

    # Independent direct pandas calculation of JPY returns and 95% Historical VaR
    df_raw = pd.DataFrame(
        {"us": us_vals_na, "jp": jp_vals_na, "fx": fx_vals}, index=dates
    ).dropna()
    r_us_local = df_raw["us"] / df_raw["us"].shift(1) - 1.0
    r_fx = df_raw["fx"] / df_raw["fx"].shift(1) - 1.0
    r_us_jpy = ((1.0 + r_us_local) * (1.0 + r_fx) - 1.0).dropna()
    r_jp_jpy = (df_raw["jp"] / df_raw["jp"].shift(1) - 1.0).dropna()

    spot_fx = bundle.effective_usdjpy
    assert spot_fx is not None
    v_us = 2000.0 * spot_fx
    v_jp = 300000.0
    v_cash = 100000.0
    v_total = v_us + v_jp + v_cash
    indep_port_losses = -(v_us * r_us_jpy + v_jp * r_jp_jpy).to_numpy()
    indep_sorted = np.sort(indep_port_losses)
    # n = 42 returns => ceil(0.95 * 42) = ceil(39.9) = 40 (1-based) => index 39
    expected_var95 = float(indep_sorted[39])

    panel = build_jpy_return_panel(
        bundle.holdings_snapshot.holdings,
        bundle.price_bundle.price_series_by_symbol,
        usdjpy_spot=spot_fx,
        usdjpy_history=bundle.price_bundle.usdjpy_history,
    )
    report = compute_historical_risk_report(
        bundle.holdings_snapshot.holdings,
        bundle.price_bundle.price_series_by_symbol,
        usdjpy_spot=spot_fx,
        usdjpy_history=bundle.price_bundle.usdjpy_history,
        is_synthetic_history=False,
    )
    assert panel.n_observations == 42
    assert report.var_es_95.var_jpy == pytest.approx(expected_var95, rel=1e-7)

    # Verify HTTP server mode isolation with mounted local_bundle
    server = create_server(host="127.0.0.1", port=0, local_bundle=bundle)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        base_url = f"http://127.0.0.1:{port}"
        with urllib.request.urlopen(f"{base_url}/api/initial") as resp:
            init_data = json.loads(resp.read().decode("utf-8"))
        assert init_data["has_local_bundle"] is True
        assert init_data["initial_result"]["is_demo"] is False
        assert init_data["initial_result"]["summary"]["total_base_value_jpy"] == pytest.approx(v_total, rel=1e-7)
        assert init_data["historical_risk"]["series_meta"]["is_synthetic_history"] is False
        assert init_data["historical_risk"]["series_meta"]["n_observations"] == 42
        assert init_data["historical_risk"]["var_es_95"]["var_jpy"] == pytest.approx(expected_var95, rel=1e-7)

        # Demo fallback remains 100% synthetic and unpolluted by local data
        demo_fb = init_data["demo_fallback"]
        assert demo_fb["initial_result"]["is_demo"] is True
        assert demo_fb["initial_result"]["summary"]["total_base_value_jpy"] == pytest.approx(1_200_000.0)
        assert demo_fb["historical_risk"]["series_meta"]["is_synthetic_history"] is True
        assert demo_fb["historical_risk"]["series_meta"]["n_observations"] == 250

        # Explicit POST in demo mode NEVER touches local price bundle
        def _post(payload: dict[str, Any]) -> dict[str, Any]:
            req = urllib.request.Request(
                f"{base_url}/api/calculate",
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req) as r:
                return json.loads(r.read().decode("utf-8"))

        demo_post = _post(
            {
                "data_mode": "demo",
                "usdjpy": 150.0,
                "shocks": {"us_equity_shock": -0.10, "jp_equity_shock": 0.0, "fx_shock": -0.05},
                "holdings": demo_fb["initial_result"]["holdings"],
            }
        )
        assert demo_post["is_demo"] is True
        assert demo_post["summary"]["total_pnl_jpy"] == pytest.approx(-87_000.0)
        assert demo_post["historical_risk"]["series_meta"]["is_synthetic_history"] is True
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)
