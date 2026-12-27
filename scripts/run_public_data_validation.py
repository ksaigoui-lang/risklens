#!/usr/bin/env python3
"""Fetch public daily market data (Yahoo Finance) and compare JPY VaR/ES against synthetic demo.

All cached vendor payloads and generated CSV/JSON bundles are written exclusively under
`.gitignore`-protected `local_data/public_market_cache/`. Only hypothetical equal-weight
and demo-matched allocations on a 1,200,000 JPY fictional notional are evaluated.

Usage:
    PYTHONPATH=src .venv/bin/python scripts/run_public_data_validation.py
"""

from __future__ import annotations

import json
import sys
import urllib.parse
import urllib.request
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from risklens.local_loader import load_local_portfolio_bundle  # noqa: E402
from risklens.public_validation import (  # noqa: E402
    DistributionSummary,
    ParsedPublicSeries,
    build_hypothetical_equal_weight_holdings,
    detect_suspected_split_scale_glitches,
    parse_yahoo_chart_payload,
    summarize_portfolio_distribution,
    summarize_synthetic_demo_baseline,
    verify_report_with_independent_pandas,
)

CACHE_DIR = REPO_ROOT / "local_data" / "public_market_cache"
# Clean public benchmarks/equities without TSE ETF split-settlement glitches:
# US: SPY (S&P 500 ETF), QQQ (Nasdaq-100 ETF)
# JP: N225 (^N225 Nikkei 225 Index), 7203.T (Toyota Motor), 8306.T (MUFG)
# FX: JPY=X (USD/JPY)
SYMBOL_QUERY_MAP: dict[str, str] = {
    "SPY": "SPY",
    "QQQ": "QQQ",
    "N225": "^N225",
    "7203.T": "7203.T",
    "8306.T": "8306.T",
    "USDJPY": "JPY=X",
}
GLITCH_DIAGNOSTIC_SYMBOLS: tuple[str, ...] = ("1306.T", "1321.T")


def fetch_or_load_yahoo_series(
    alias: str,
    yahoo_ticker: str,
    *,
    range_str: str = "3y",
    refresh: bool = False,
) -> ParsedPublicSeries:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    safe_name = yahoo_ticker.replace("^", "IDX_").replace("=", "_").replace(".", "_")
    cache_file = CACHE_DIR / f"yahoo_{safe_name}_{range_str}.local.json"

    if cache_file.exists() and not refresh:
        payload = json.loads(cache_file.read_text(encoding="utf-8"))
    else:
        encoded_ticker = urllib.parse.quote(yahoo_ticker, safe="")
        url = (
            f"https://query1.finance.yahoo.com/v8/finance/chart/{encoded_ticker}"
            f"?interval=1d&range={range_str}"
        )
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=20) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        cache_file.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")

    return parse_yahoo_chart_payload(payload, symbol_override=alias, prefer_adjclose=True)


def main() -> int:
    parsed_map = {
        alias: fetch_or_load_yahoo_series(alias, y_sym, range_str="3y")
        for alias, y_sym in SYMBOL_QUERY_MAP.items()
    }

    # Verify zero split-scale glitches in the selected validation universe
    for alias, parsed in parsed_map.items():
        glitches = detect_suspected_split_scale_glitches(parsed.series, symbol=alias)
        if glitches:
            raise RuntimeError(f"Unexpected split/scale glitch in {alias}: {glitches}")

    # Also check diagnostic TSE ETFs to report Yahoo Finance's 2-day split-settlement anomaly
    etf_glitch_notes: list[str] = []
    for etf_sym in GLITCH_DIAGNOSTIC_SYMBOLS:
        etf_parsed = fetch_or_load_yahoo_series(etf_sym, etf_sym, range_str="3y")
        glitches = detect_suspected_split_scale_glitches(etf_parsed.series, symbol=etf_sym)
        if glitches:
            dates_str = ", ".join(f"{g.date} ({g.prev_price:.2f}->{g.curr_price:.2f})" for g in glitches)
            etf_glitch_notes.append(f"{etf_sym}: {dates_str}")

    fx_series = parsed_map["USDJPY"].series.rename("USDJPY")
    usdjpy_spot = float(fx_series.dropna().iloc[-1])
    price_map = {
        sym: parsed_map[sym].series
        for sym in ("SPY", "QQQ", "N225", "7203.T", "8306.T")
    }

    # Round-trip through Task 2 local_loader in gitignored local_data/
    wide_df = pd.concat(
        {**price_map, "USDJPY": fx_series}, axis=1, join="outer", sort=True
    )
    prices_csv = CACHE_DIR / "public_clean_prices.local.csv"
    with prices_csv.open("w", encoding="utf-8") as fh:
        fh.write("# currency: SPY=USD, QQQ=USD, N225=JPY, 7203.T=JPY, 8306.T=JPY\n")
        wide_df.index.name = "date"
        wide_df.to_csv(fh, date_format="%Y-%m-%d")

    # Portfolio 1: 4-asset Equal-Weight JP/US Equity (25% SPY, 25% QQQ, 25% N225, 25% 7203.T = 1,200,000 JPY)
    eq_holdings = build_hypothetical_equal_weight_holdings(
        [("SPY", "SPDR S&P 500 ETF"), ("QQQ", "Invesco QQQ ETF")],
        [("N225", "日経平均株価指数"), ("7203.T", "トヨタ自動車")],
        usdjpy_spot=usdjpy_spot,
        total_notional_jpy=1_200_000.0,
        jpy_cash_share=0.0,
    )
    holdings_json = CACHE_DIR / "hypothetical_equal_weight_clean.local.json"
    holdings_json.write_text(
        json.dumps(
            {
                "usdjpy": usdjpy_spot,
                "valuation_as_of": "公開市場データ仮定均等ウェイト（各30万円・計120万円）",
                "holdings": [
                    {
                        "symbol": h.symbol,
                        "name": h.name,
                        "asset_class": h.asset_class.value,
                        "currency": h.native_currency,
                        "market_value_native": h.market_value_native,
                    }
                    for h in eq_holdings
                ],
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    loaded_bundle = load_local_portfolio_bundle(holdings_json, prices_csv, min_common_days=200)
    assert loaded_bundle.price_bundle is not None

    # Portfolio 2: Asset-class weights matched to Stage 2 synthetic demo
    # (US 600k = 375k SPY + 225k QQQ, JP 400k = 250k N225 + 150k 8306.T, Cash 200k = 1,200,000 JPY)
    jp_400k = build_hypothetical_equal_weight_holdings(
        [],
        [("N225", "日経平均株価指数"), ("8306.T", "三菱UFJFG")],
        usdjpy_spot=usdjpy_spot,
        total_notional_jpy=400_000.0,
    )
    cash_200k = build_hypothetical_equal_weight_holdings(
        [("SPY", "SPY")],
        [],
        usdjpy_spot=usdjpy_spot,
        total_notional_jpy=1_200_000.0,
        jpy_cash_share=200_000.0 / 1_200_000.0,
    )[-1]
    demo_matched_holdings = (
        eq_holdings[0],  # SPY: 300k JPY equiv (25%)
        eq_holdings[1],  # QQQ: 300k JPY equiv (25%)
        jp_400k[0],      # N225: 200k JPY (16.67%)
        jp_400k[1],      # 8306.T: 200k JPY (16.67%)
        cash_200k,       # Cash: 200k JPY (16.67%)
    )

    demo_rep, demo_sum = summarize_synthetic_demo_baseline()
    pub_matched_rep, pub_matched_sum = summarize_portfolio_distribution(
        "公開実データ・デモ同一資産配分（直近250日・120万円）",
        demo_matched_holdings,
        price_map,
        usdjpy_spot=usdjpy_spot,
        usdjpy_history=fx_series,
        window_days=250,
        is_synthetic=False,
    )
    pub_eq250_rep, pub_eq250_sum = summarize_portfolio_distribution(
        "公開実データ・4資産均等25%（直近250日・120万円）",
        loaded_bundle.holdings_snapshot.holdings,
        loaded_bundle.price_bundle.price_series_by_symbol,
        usdjpy_spot=usdjpy_spot,
        usdjpy_history=loaded_bundle.price_bundle.usdjpy_history,
        window_days=250,
        is_synthetic=False,
    )
    pub_eq3y_rep, pub_eq3y_sum = summarize_portfolio_distribution(
        "公開実データ・4資産均等25%（約3年全期間・2024年8月急落含む・120万円）",
        loaded_bundle.holdings_snapshot.holdings,
        loaded_bundle.price_bundle.price_series_by_symbol,
        usdjpy_spot=usdjpy_spot,
        usdjpy_history=loaded_bundle.price_bundle.usdjpy_history,
        window_days=None,
        is_synthetic=False,
    )

    checks = [
        ("pub_matched_250", verify_report_with_independent_pandas(demo_matched_holdings, price_map, usdjpy_spot=usdjpy_spot, usdjpy_history=fx_series, report=pub_matched_rep)),
        ("pub_eq_250", verify_report_with_independent_pandas(loaded_bundle.holdings_snapshot.holdings, loaded_bundle.price_bundle.price_series_by_symbol, usdjpy_spot=usdjpy_spot, usdjpy_history=loaded_bundle.price_bundle.usdjpy_history, report=pub_eq250_rep)),
        ("pub_eq_3y", verify_report_with_independent_pandas(loaded_bundle.holdings_snapshot.holdings, loaded_bundle.price_bundle.price_series_by_symbol, usdjpy_spot=usdjpy_spot, usdjpy_history=loaded_bundle.price_bundle.usdjpy_history, report=pub_eq3y_rep)),
    ]

    print(f"Latest USD/JPY spot from JPY=X: {usdjpy_spot:.4f}")
    print(
        f"Full 3y loader calendar: union={loaded_bundle.price_bundle.raw_union_days}d, "
        f"common={loaded_bundle.price_bundle.common_aligned_days}d, "
        f"dropped_asymmetric={loaded_bundle.price_bundle.dropped_asymmetric_days}d "
        f"({loaded_bundle.price_bundle.dropped_asymmetric_days / loaded_bundle.price_bundle.raw_union_days * 100:.2f}%)"
    )
    if etf_glitch_notes:
        print("Detected Yahoo Finance TSE ETF split-settlement glitches (excluded from baseline):")
        for note in etf_glitch_notes:
            print(f"  - {note}")
    print()

    summaries: list[DistributionSummary] = [
        demo_sum,
        pub_matched_sum,
        pub_eq250_sum,
        pub_eq3y_sum,
    ]
    for s in summaries:
        w = s.worst_day
        print(f"=== {s.label} ===")
        print(f"  Period: {s.start_date} .. {s.end_date} (N={s.n_observations}, raw={s.raw_calendar_days}, dropped={s.dropped_missing_days} [{s.dropped_ratio*100:.2f}%])")
        print(f"  Ann Vol: {s.annualized_vol*100:.2f}% | Skew: {s.skewness:+.3f} | Excess Kurtosis: {s.excess_kurtosis:+.3f} | MDD: {s.max_drawdown_rate*100:.2f}%")
        print(f"  95% VaR: {s.var_95_jpy:,.1f} JPY ({s.var_95_rate*100:.2f}%) | 95% ES: {s.es_95_jpy:,.1f} JPY ({s.es_95_rate*100:.2f}%) | ES95/VaR95={s.es95_to_var95_ratio:.3f}")
        print(f"  99% VaR: {s.var_99_jpy:,.1f} JPY ({s.var_99_rate*100:.2f}%) | 99% ES: {s.es_99_jpy:,.1f} JPY ({s.es_99_rate*100:.2f}%) | VaR99/VaR95={s.var99_to_var95_ratio:.3f}")
        print(f"  Sensitivity 95% VaR -> EWMA(0.94): {s.ewma_var_95_jpy:,.1f} JPY | FX-Hedged: {s.fx_hedged_var_95_jpy:,.1f} JPY")
        print(
            f"  Worst Day: {w.date} loss={w.portfolio_loss_jpy:,.1f} JPY ({w.portfolio_return_jpy*100:+.2f}%) "
            f"[local_eq={w.local_equity_contrib_jpy:+,.1f}, fx={w.fx_contrib_jpy:+,.1f}, cross={w.cross_term_contrib_jpy:+,.1f}, r_fx={(w.usdjpy_return or 0)*100:+.2f}%]"
        )
        print(f"  3-Factor Rolling R^2 (60d latest): {s.multifactor_latest_r2}")
        print()

    print("--- Risk Contributions (pub_eq_250) ---")
    for h_rc in pub_eq250_rep.risk_contribution.holdings:
        print(f"  {h_rc.symbol:8s} weight={h_rc.weight*100:.1f}% risk_share={(h_rc.risk_contribution_share or 0)*100:.2f}% comp_vol_1d={h_rc.component_vol_daily_jpy:,.1f} JPY")

    print("\n--- Risk Contributions (pub_eq_3y) ---")
    for h_rc in pub_eq3y_rep.risk_contribution.holdings:
        print(f"  {h_rc.symbol:8s} weight={h_rc.weight*100:.1f}% risk_share={(h_rc.risk_contribution_share or 0)*100:.2f}% comp_vol_1d={h_rc.component_vol_daily_jpy:,.1f} JPY")

    print("\n--- Independent Pandas Cross-Checks ---")
    all_ok = True
    for name, chk in checks:
        print(
            f"  {name}: passed={chk.passed} max_ret_diff={chk.max_return_abs_diff:.3e} "
            f"var95_diff={chk.var_95_abs_diff_jpy:.3e} es95_diff={chk.es_95_abs_diff_jpy:.3e} "
            f"var99_diff={chk.var_99_abs_diff_jpy:.3e} es99_diff={chk.es_99_abs_diff_jpy:.3e} "
            f"vol_diff={chk.vol_annualized_abs_diff:.3e}"
        )
        all_ok = all_ok and chk.passed

    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
