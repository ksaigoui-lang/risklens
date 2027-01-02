"""Unified local-only dashboard HTTP server for RiskLens (loopback only).

Design constraints:
- Strictly binds to loopback (`127.0.0.1` / `localhost` / `::1`) and validates Host headers.
- Reuses existing calculation modules without altering any financial calculation logic.
- Synthetic demo (`demo`), public real prices (`market`, virtual 1,000,000 JPY), and local
  user holdings (`local`) are strictly separated and explicitly badged.
- Zero `gs_quant` imports.
"""

from __future__ import annotations

from datetime import date, timedelta
import json
import threading
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence
from urllib.parse import parse_qs, urlsplit

import pandas as pd

from risklens.chart_data import chart_json
from risklens.chart_server import Demo as DemoChartSource, period as chart_period
from risklens.comparison import compare
from risklens.comparison_data import INDICES, comparison_json, demo_levels, market_json
from risklens.compound_stress import (
    calculate_compound_stress,
    compound_result_to_dict,
    parse_compound_stress_subrequest,
)
from risklens.fund_proxy import Benchmark as FundBenchmark, _key as _fund_proxy_key
from risklens.heatmap_data import holdings_heatmap, pnl_calendar
from risklens.holdings_store import (
    DEFAULT_HOLDINGS_STORE_PATH,
    bundle_to_saved_holdings_dict,
    delete_saved_holdings,
    ensure_gitignored_store_path,
    load_saved_holdings_bundle,
    save_local_holdings,
)
from risklens.jpy_returns import resolve_synthetic_history_for_holdings
from risklens.local_loader import LocalPortfolioBundle
from risklens.optimization_app import (
    BASE as MARKET_VIRTUAL_BASE_JPY,
    DEFAULT_MARKET_TICKERS,
    default_market_source,
    infer_asset_class,
    market_period,
    parse_tickers,
    report as optimization_report,
)
from risklens.portfolio_chart import portfolio_data
from risklens.prices import PriceError, PriceSource, YahooSource, load_prices
from risklens.report_export import (
    compute_holding_portfolio_betas,
    render_optimization_report_markdown,
    render_risk_report_markdown,
)
from risklens.risk_metrics import compute_historical_risk_report, historical_risk_to_dict
from risklens.rolling_comparison import RollingComparison
from risklens.stretch import stretch as compute_stretch
from risklens.ticker_resolver import (
    AmbiguousTickerError,
    TickerSearchProvider,
    resolve_ticker,
)
from risklens.valuation import ValuationSource, YahooMetrics, valuation as compute_valuation
from risklens.shock import (
    AssetClass,
    DataMode,
    HoldingInput,
    SHOCK_PRESETS,
    ShockCalculationError,
    ShockScenario,
    calculate_shock,
    get_demo_portfolio,
    parse_calculation_request,
    result_to_dict,
)
from risklens.shock_server import (
    _build_historical_and_backtest_dicts,
    _parse_backtest_window,
    build_initial_payload,
)

ALLOWED_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})
WEB_DIR = Path(__file__).resolve().parent / "web"
DASHBOARD_HTML_PATH = WEB_DIR / "dashboard.html"
STATIC_ASSET_ALLOWLIST: dict[str, tuple[str, str]] = {
    "/plot.js": ("plot.js", "text/javascript; charset=utf-8"),
    "/shell.js": ("shell.js", "text/javascript; charset=utf-8"),
    "/theme.css": ("theme.css", "text/css; charset=utf-8"),
}
MAX_REQUEST_BYTES = 1_048_576
DEFAULT_SHOCK_PRESET_ID = "us_down10_fx_down5"
MARKET_WINDOW_DAYS = 250
MARKET_INDEX_STRIP_SPECS: tuple[tuple[str, str, str, str], ...] = (
    ("sp500", "^GSPC", "S&P 500", "pt"),
    ("nasdaq", "^IXIC", "NASDAQ", "pt"),
    ("nikkei", "^N225", "日経平均", "円"),
    ("topix", "^TOPX", "TOPIX", "pt"),
)
MARKET_INDEX_SPARKLINE_DAYS = 30
MARKET_INDEX_CACHE_TTL_SEC = 900.0


def _inject_unified_shell(html: str, nav_key: str) -> str:
    """Attach unified theme stylesheet, nav metadata, and sidebar shell script."""
    nav_meta = f'<meta name="rl-nav" content="{nav_key}"><link rel="stylesheet" href="/theme.css">'
    shell_tag = '<script src="/shell.js" defer></script>'
    out = html
    if "</head>" in out:
        out = out.replace("</head>", f"  {nav_meta}\n</head>", 1)
    elif "</style>" in out:
        out = out.replace("</style>", f"</style>{nav_meta}", 1)
    elif "<meta charset=" in out:
        out = out.replace("<meta charset=", f"{nav_meta}<meta charset=", 1)

    if "<body " in out and "data-rl-nav=" not in out:
        out = out.replace("<body ", f'<body data-rl-nav="{nav_key}" ', 1)
    elif "<body>" in out:
        out = out.replace("<body>", f'<body data-rl-nav="{nav_key}">', 1)

    if "</body>" in out:
        out = out.replace("</body>", f"  {shell_tag}\n</body>", 1)
    elif "</html>" in out:
        out = out.replace("</html>", f"{shell_tag}</html>", 1)
    else:
        out = out + shell_tag
    return out


def render_unified_page(page_key: str) -> str:
    """Render one of the unified dashboard pages with sidebar navigation injected."""
    if page_key == "dashboard":
        html = (WEB_DIR / "dashboard.html").read_text(encoding="utf-8")
        return _inject_unified_shell(html, "dashboard")
    if page_key == "shock":
        html = (WEB_DIR / "shock.html").read_text(encoding="utf-8")
        return _inject_unified_shell(html, "shock")
    if page_key == "charts":
        html = (WEB_DIR / "charts.html").read_text(encoding="utf-8")
        html = html.replace("<!--portfolio-->", '<a href="/portfolio">仮想ポートフォリオ →</a>')
        return _inject_unified_shell(html, "charts")
    if page_key == "portfolio":
        html = (WEB_DIR / "portfolio.html").read_text(encoding="utf-8")
        html = html.replace('<a href="/">← RiskLens　個別銘柄</a>', '<a href="/charts">← RiskLens　個別銘柄</a>')
        return _inject_unified_shell(html, "portfolio")
    if page_key == "optimization":
        html = (WEB_DIR / "optimization.html").read_text(encoding="utf-8")
        return _inject_unified_shell(html, "optimization")
    if page_key == "compare":
        html = (WEB_DIR / "compare.html").read_text(encoding="utf-8")
        panels = "".join((WEB_DIR / name).read_text(encoding="utf-8") for name in RollingComparison.panels)
        html = html.replace("<!--panels-->", panels)
        return _inject_unified_shell(html, "compare")
    raise ValueError(f"Unknown page key: {page_key!r}")


def _get_default_shock_scenario() -> ShockScenario:
    preset = next(p for p in SHOCK_PRESETS if p.preset_id == DEFAULT_SHOCK_PRESET_ID)
    return ShockScenario(
        us_equity_shock=preset.us_equity_shock,
        jp_equity_shock=preset.jp_equity_shock,
        fx_shock=preset.fx_shock,
        label=preset.label,
    )


def _compute_asset_class_summary(shock_dict: dict[str, Any]) -> list[dict[str, Any]]:
    total = float(shock_dict["summary"]["total_base_value_jpy"])
    buckets = {
        AssetClass.US_EQUITY.value: {"asset_class": AssetClass.US_EQUITY.value, "label": "米国株", "value_jpy": 0.0},
        AssetClass.JP_EQUITY.value: {"asset_class": AssetClass.JP_EQUITY.value, "label": "国内株", "value_jpy": 0.0},
        AssetClass.JPY_CASH.value: {"asset_class": AssetClass.JPY_CASH.value, "label": "円現金", "value_jpy": 0.0},
    }
    for h in shock_dict["holdings"]:
        ac = h["asset_class"]
        if ac in buckets:
            buckets[ac]["value_jpy"] += float(h["base_value_jpy"])
    out: list[dict[str, Any]] = []
    for key in (AssetClass.US_EQUITY.value, AssetClass.JP_EQUITY.value, AssetClass.JPY_CASH.value):
        row = buckets[key]
        val = row["value_jpy"]
        out.append(
            {
                "asset_class": key,
                "label": row["label"],
                "value_jpy": val,
                "share": (val / total) if total > 0.0 else 0.0,
            }
        )
    return out


def _compute_demo_benchmark_beta() -> dict[str, Any]:
    """Compute NASDAQ (^IXIC) and Nikkei 225 (^N225) beta on comparison_data.demo_levels()."""
    levels = demo_levels()
    returns = levels.pct_change(fill_method=None).iloc[1:]
    assets = returns.drop(columns=INDICES)
    portfolio_eq = assets.mean(axis=1)
    cmp_input = pd.DataFrame(
        {"PORTFOLIO": portfolio_eq, "REF_A": assets.iloc[:, 0]},
        index=returns.index,
    )
    cmp_res = compare(cmp_input, returns[INDICES])
    betas = cmp_res["metrics"]["PORTFOLIO"]["beta"]
    return {
        "is_available": True,
        "basis": "compare_demo_equal_weight",
        "basis_label": "比較デモ8銘柄（等ウェイト・合成指数）基準",
        "nasdaq_symbol": "^IXIC",
        "nasdaq_label": "NASDAQ総合",
        "nasdaq_beta": float(betas["^IXIC"]),
        "nikkei_symbol": "^N225",
        "nikkei_label": "日経225",
        "nikkei_beta": float(betas["^N225"]),
        "n_observations": int(len(returns)),
        "note": (
            "合成デモ保有の価格系列には外部指数が含まれないため、"
            "比較画面と同一の合成デモ指数（^IXIC / ^N225・等ウェイト基準）を表示しています。"
        ),
    }


def _compute_market_benchmark_beta(
    portfolio_returns: pd.Series,
    first_asset_returns: pd.Series,
    bench_prices: dict[str, pd.Series],
    fx_series: pd.Series,
) -> dict[str, Any]:
    """Compute portfolio beta against JPY-converted ^IXIC and JPY ^N225 via comparison.compare."""
    ixic_jpy = (bench_prices["^IXIC"] * fx_series).rename("^IXIC")
    n225_jpy = bench_prices["^N225"].rename("^N225")
    bench_levels = pd.concat([ixic_jpy, n225_jpy], axis=1, sort=True).dropna()
    bench_returns = bench_levels.pct_change(fill_method=None).iloc[1:]

    joined = pd.concat(
        [
            portfolio_returns.rename("PORTFOLIO"),
            first_asset_returns.rename("REF_ASSET"),
            bench_returns[["^IXIC", "^N225"]],
        ],
        axis=1,
        sort=True,
    ).dropna()

    if len(joined) < 2:
        return {
            "is_available": False,
            "basis": "market_insufficient_overlap",
            "basis_label": "共通営業日不足のため算出不可",
            "nasdaq_symbol": "^IXIC",
            "nasdaq_label": "NASDAQ総合",
            "nasdaq_beta": None,
            "nikkei_symbol": "^N225",
            "nikkei_label": "日経225",
            "nikkei_beta": None,
            "n_observations": int(len(joined)),
            "note": "ポートフォリオと指数（^IXIC / ^N225）の共通営業日が不足しています。",
        }

    cmp_res = compare(joined[["PORTFOLIO", "REF_ASSET"]], joined[["^IXIC", "^N225"]])
    betas = cmp_res["metrics"]["PORTFOLIO"]["beta"]
    return {
        "is_available": True,
        "basis": "market_portfolio_jpy",
        "basis_label": "仮想ポートフォリオ対各指数（円換算・共通営業日）",
        "nasdaq_symbol": "^IXIC",
        "nasdaq_label": "NASDAQ総合",
        "nasdaq_beta": float(betas["^IXIC"]),
        "nikkei_symbol": "^N225",
        "nikkei_label": "日経225",
        "nikkei_beta": float(betas["^N225"]),
        "n_observations": int(len(joined)),
        "note": (
            "NASDAQ総合（^IXIC）はUSD/JPYで円換算、日経225（^N225）は円建てのまま、"
            "共通営業日の日次単純リターンから Cov(r_p, r_b) / Var(r_b) で算出。"
        ),
    }


def _can_satisfy_from_local_prices(
    holdings: Sequence[HoldingInput],
    local_bundle: Optional[LocalPortfolioBundle],
) -> bool:
    if local_bundle is None or local_bundle.price_bundle is None:
        return False
    pb = local_bundle.price_bundle
    has_us = any(h.asset_class == AssetClass.US_EQUITY for h in holdings)
    if has_us and pb.usdjpy_history is None:
        return False
    for h in holdings:
        if h.asset_class == AssetClass.JPY_CASH:
            continue
        if h.symbol not in pb.price_series_by_symbol:
            return False
    return True


def _format_top_risk_contributors(hist_dict: dict[str, Any], limit: int = 5) -> list[dict[str, Any]]:
    holdings = list(hist_dict["risk_contribution"]["holdings"])
    holdings.sort(
        key=lambda item: (
            item["risk_rank"] if item["risk_rank"] is not None else 9999,
            -(item["weight"] or 0.0),
        )
    )
    return holdings[:limit]


def _build_scenario_cards(
    holdings: Sequence[HoldingInput],
    usdjpy: Optional[float],
    data_mode: DataMode,
    as_of: str,
) -> dict[str, dict[str, Any]]:
    """Compute baseline / US -10% / FX -5% scenario views using existing `calculate_shock`."""
    specs = (
        ("baseline", "通常", 0.0, 0.0, 0.0, False),
        ("us_down10", "米株-10%", -0.10, 0.0, 0.0, True),
        ("fx_down5", "円高-5%", 0.0, 0.0, -0.05, True),
    )
    out: dict[str, dict[str, Any]] = {}
    for key, label, us_s, jp_s, fx_s, is_assumption in specs:
        res = calculate_shock(
            holdings=holdings,
            scenario=ShockScenario(
                us_equity_shock=us_s,
                jp_equity_shock=jp_s,
                fx_shock=fx_s,
                label=label,
            ),
            usdjpy=usdjpy,
            data_mode=data_mode,
            valuation_as_of=as_of,
        )
        d = result_to_dict(res)
        out[key] = {
            "id": key,
            "label": label,
            "is_assumption": is_assumption,
            "summary": d["summary"],
            "holdings": [
                {
                    "symbol": h["symbol"],
                    "name": h["name"],
                    "asset_class": h["asset_class"],
                    "base_value_jpy": h["base_value_jpy"],
                    "post_shock_value_jpy": h["post_shock_value_jpy"],
                    "total_pnl_jpy": h["total_pnl_jpy"],
                    "total_return_jpy": h["total_return_jpy"],
                }
                for h in d["holdings"]
            ],
        }
    return out


EQUITY_BENCHMARK_SPECS: tuple[tuple[str, str, str], ...] = (
    ("sp500", "^GSPC", "S&P 500"),
    ("nikkei", "^N225", "Nikkei 225"),
)


def _align_benchmark_to_index(
    series: pd.Series,
    target_index: pd.Index,
) -> Optional[list[float]]:
    """Normalize a benchmark close series to 100.0 at start, aligned to `target_index`."""
    valid = series.dropna().astype(float)
    valid = valid[valid > 0.0]
    n = len(target_index)
    if len(valid) < 2 or n < 2:
        return None

    # Check calendar overlap between benchmark dates and portfolio dates
    idx = pd.DatetimeIndex(target_index)
    overlap = len(valid.index.intersection(idx))
    if overlap >= min(30, max(2, n // 2)):
        aligned = valid.reindex(idx, method="ffill").bfill()
    else:
        # Synthetic demo dates may not overlap real calendar dates; align latest N sessions
        tail = valid.tail(n)
        if len(tail) < 2:
            return None
        if len(tail) < n:
            pad_len = n - len(tail)
            vals = [float(tail.iloc[0])] * pad_len + [float(v) for v in tail.tolist()]
            base = vals[0]
            return [round(v / base * 100.0, 2) for v in vals]
        aligned = tail

    first = float(aligned.iloc[0])
    if first <= 0.0 or not pd.notna(first):
        return None
    norm = (aligned / first) * 100.0
    return [round(float(v), 2) for v in norm.tolist()]


def _build_equity_curve_payload(
    portfolio_returns: pd.Series,
    max_drawdown: Mapping[str, Any],
    *,
    benchmark_source: Optional[PriceSource] = None,
    preloaded_benchmarks: Optional[Mapping[str, pd.Series]] = None,
) -> dict[str, Any]:
    """Build full-resolution normalized (start=100) equity curve + existing Max DD + benchmark overlays.

    Strictly reuses `max_drawdown` from `risk_metrics.compute_max_drawdown_summary` (no new DD logic).
    Benchmark fetch failures degrade gracefully to portfolio-only.
    """
    clean = portfolio_returns.dropna()
    if len(clean) < 2:
        return {
            "dates": [],
            "portfolio": [],
            "benchmarks": {},
            "max_drawdown": {
                "rate": max_drawdown.get("full_period_mdd_rate"),
                "peak_date": max_drawdown.get("full_peak_date"),
                "trough_date": max_drawdown.get("full_trough_date"),
                "peak_idx": None,
                "trough_idx": None,
            },
            "n_observations": int(len(clean)),
        }

    wealth = (1.0 + clean).cumprod()
    start_w = float(wealth.iloc[0])
    if start_w <= 0.0:
        port_norm = [100.0] * len(clean)
    else:
        port_norm = [round(float(v) / start_w * 100.0, 2) for v in wealth.tolist()]

    dates = [pd.Timestamp(d).strftime("%Y-%m-%d") for d in clean.index]
    date_to_idx = {d: i for i, d in enumerate(dates)}

    peak_date = max_drawdown.get("full_peak_date")
    trough_date = max_drawdown.get("full_trough_date")
    peak_idx = date_to_idx.get(peak_date) if isinstance(peak_date, str) else None
    trough_idx = date_to_idx.get(trough_date) if isinstance(trough_date, str) else None

    benchmarks_out: dict[str, dict[str, Any]] = {}
    preloaded = preloaded_benchmarks or {}
    today = date.today()
    # Fetch a 400-calendar-day window ending tomorrow so >= 250 trading sessions are available
    fetch_end = (today + timedelta(days=1)).isoformat()
    fetch_start = (today - timedelta(days=430)).isoformat()

    for key, symbol, label in EQUITY_BENCHMARK_SPECS:
        try:
            raw_series: Optional[pd.Series] = None
            if symbol in preloaded and preloaded[symbol] is not None:
                raw_series = preloaded[symbol]
            elif benchmark_source is not None:
                loaded, _ = load_prices(
                    benchmark_source, [symbol], fetch_start, fetch_end, include_fx=False
                )
                raw_series = loaded.get(symbol)
            if raw_series is None:
                continue
            aligned_vals = _align_benchmark_to_index(raw_series, clean.index)
            if aligned_vals and len(aligned_vals) == len(port_norm):
                benchmarks_out[key] = {
                    "symbol": symbol,
                    "label": label,
                    "values": aligned_vals,
                }
        except Exception:
            # Graceful degradation: omit unavailable benchmark without breaking the chart
            continue

    return {
        "dates": dates,
        "portfolio": port_norm,
        "benchmarks": benchmarks_out,
        "max_drawdown": {
            "rate": max_drawdown.get("full_period_mdd_rate"),
            "peak_date": peak_date,
            "trough_date": trough_date,
            "peak_idx": peak_idx,
            "trough_idx": trough_idx,
        },
        "n_observations": int(len(clean)),
    }


def _build_wealth_sparkline(
    portfolio_returns: pd.Series,
    base_jpy: float,
    points: int = 24,
) -> list[float]:
    """Sample cumulative historical wealth trajectory ending at current `base_jpy`."""
    clean = portfolio_returns.dropna()
    if len(clean) == 0 or base_jpy <= 0.0:
        return [round(float(base_jpy), 2)] * points
    wealth = (1.0 + clean).cumprod()
    end_val = float(wealth.iloc[-1])
    if end_val <= 0.0:
        return [round(float(base_jpy), 2)] * points
    scaled = (wealth / end_val) * float(base_jpy)
    n = len(scaled)
    if n <= points:
        return [round(float(v), 2) for v in scaled.tolist()]
    idxs = [int(round(i * (n - 1) / (points - 1))) for i in range(points)]
    return [round(float(scaled.iloc[idx]), 2) for idx in idxs]


def _build_heatmap_payload(panel: Any) -> dict[str, Any]:
    """Build holdings heatmap and recent 60-session daily PnL calendar via `heatmap_data`."""
    cal = pnl_calendar(panel)
    return {
        "holdings": holdings_heatmap(panel),
        "calendar": cal[-60:],
        "total_sessions": len(cal),
    }


def _summarize_fund_proxies(
    holdings: Sequence[HoldingInput],
    fund_mapping: Optional[dict[str, str | FundBenchmark]] = None,
) -> dict[str, Any]:
    """Classify `FUND-CASH-*` holdings into mapped (`指数近似`) and unmapped (separated + warning)."""
    rules: dict[str, FundBenchmark] = {}
    if fund_mapping:
        for name, cfg in fund_mapping.items():
            k = _fund_proxy_key(name)
            if not k or k == "投信相当額":
                continue
            rules[k] = FundBenchmark(cfg) if isinstance(cfg, str) else cfg

    approximations: list[dict[str, Any]] = []
    unmapped_funds: list[dict[str, Any]] = []
    warnings: list[str] = []

    for h in holdings:
        if h.asset_class == AssetClass.JPY_CASH and h.symbol.startswith("FUND-CASH-"):
            rule = rules.get(_fund_proxy_key(h.name))
            if rule is None:
                msg = "連動指数未設定。評価額・リスク集計から除外されています"
                unmapped_funds.append(
                    {
                        "symbol": h.symbol,
                        "name": h.name,
                        "value_jpy": float(h.market_value_native),
                        "warning": msg,
                    }
                )
                warnings.append(f"{h.symbol}: {msg}")
            else:
                approximations.append(
                    {
                        "symbol": h.symbol,
                        "name": h.name,
                        "benchmark": rule.benchmark,
                        "currency": rule.currency,
                        "fx_hedged": rule.fx_hedged,
                        "value_jpy": float(h.market_value_native),
                        "badge": "指数近似",
                        "is_approximation": True,
                    }
                )
                warnings.append(f"{h.symbol}: {rule.benchmark} の終値で近似（基準価額ではありません）")

    return {
        "has_funds": bool(approximations or unmapped_funds),
        "approximations": approximations,
        "unmapped_funds": unmapped_funds,
        "warnings": warnings,
    }


def build_dashboard_payload(
    *,
    mode: str = "demo",
    tickers: Optional[str | Sequence[str]] = None,
    source: Optional[PriceSource] = None,
    benchmark_source: Optional[PriceSource] = None,
    local_bundle: Optional[LocalPortfolioBundle] = None,
    fund_mapping: Optional[dict[str, str | FundBenchmark]] = None,
    start: Optional[str] = None,
    end: Optional[str] = None,
) -> dict[str, Any]:
    """Build unified Dashboard Home JSON payload using existing calculation engines only.

    Modes:
    - `demo`: Synthetic demo portfolio (exact match with `shock_server.build_initial_payload`
      for VaR/ES/risk contribution and `calculate_shock` preset US -10% / FX -5%).
    - `market`: Virtual 1,000,000 JPY equal-weight portfolio evaluated on real public prices
      (`tickers` + `^IXIC` + `^N225` + `USDJPY=X`), explicitly marked as virtual (no real holdings).
    - `local`: User-provided local holdings (`LocalPortfolioBundle`), strictly offline.
    """
    normalized_mode = (mode or "demo").strip().lower()
    if normalized_mode not in ("demo", "market", "local"):
        raise ValueError(f"mode は 'demo' / 'market' / 'local' のいずれかを指定してください: {mode!r}")

    preset_scenario = _get_default_shock_scenario()

    if normalized_mode == "demo":
        demo = get_demo_portfolio()
        holdings = demo["holdings"]
        usdjpy = demo["usdjpy"]
        as_of = demo["valuation_as_of"]

        shock_res = calculate_shock(
            holdings=holdings,
            scenario=preset_scenario,
            usdjpy=usdjpy,
            data_mode=DataMode.DEMO,
            valuation_as_of=as_of,
        )
        price_map, fx_history, source_label, proxy_warnings = resolve_synthetic_history_for_holdings(
            holdings, DataMode.DEMO
        )
        hist_report = compute_historical_risk_report(
            holdings,
            price_map,
            usdjpy_spot=usdjpy,
            usdjpy_history=fx_history,
            shock_result=shock_res,
            history_source_label=source_label,
            is_synthetic_history=True,
            extra_warnings=proxy_warnings,
        )
        hist_dict = historical_risk_to_dict(hist_report)
        betas = compute_holding_portfolio_betas(hist_report.panel)
        for item in hist_dict["risk_contribution"]["holdings"]:
            item["portfolio_beta"] = betas.get(item["symbol"])

        shock_dict = result_to_dict(shock_res)
        benchmark_beta = _compute_demo_benchmark_beta()
        scenarios = _build_scenario_cards(holdings, usdjpy, DataMode.DEMO, as_of)
        sparkline = _build_wealth_sparkline(
            hist_report.panel.portfolio_returns,
            float(shock_dict["summary"]["total_base_value_jpy"]),
        )
        equity_curve = _build_equity_curve_payload(
            hist_report.panel.portfolio_returns,
            hist_dict["max_drawdown"],
            benchmark_source=benchmark_source,
        )

        return {
            "view_mode": "demo",
            "mode_badge": "合成デモ",
            "mode_description": "架空ポートフォリオ（実保有ではありません）",
            "is_demo": True,
            "is_real_holdings": False,
            "has_local_holdings": local_bundle is not None,
            "tickers": [h.symbol for h in holdings],
            "market_tickers_default": list(DEFAULT_MARKET_TICKERS),
            "valuation_as_of": shock_dict["valuation_as_of"],
            "usdjpy": shock_dict["usdjpy"],
            "portfolio": {
                "total_base_value_jpy": shock_dict["summary"]["total_base_value_jpy"],
                "holding_count": len(shock_dict["holdings"]),
                "asset_classes": _compute_asset_class_summary(shock_dict),
                "holdings": shock_dict["holdings"],
            },
            "sparkline": sparkline,
            "equity_curve": equity_curve,
            "scenarios": scenarios,
            "var_es_95": hist_dict["var_es_95"],
            "var_es_99": hist_dict["var_es_99"],
            "max_drawdown": hist_dict["max_drawdown"],
            "risk_contribution": {
                **hist_dict["risk_contribution"],
                "top_holdings": _format_top_risk_contributors(hist_dict, limit=5),
            },
            "benchmark_beta": benchmark_beta,
            "shock_preset": {
                "preset_id": DEFAULT_SHOCK_PRESET_ID,
                "scenario": shock_dict["scenario"],
                "summary": shock_dict["summary"],
                "holdings": shock_dict["holdings"],
            },
            "series_meta": hist_dict["series_meta"],
            "fund_proxy": _summarize_fund_proxies(holdings, fund_mapping),
            "heatmap": _build_heatmap_payload(hist_report.panel),
            "assumptions": shock_dict["assumptions"],
            "excluded_factors": shock_dict["excluded_factors"],
        }

    if normalized_mode == "market":
        ordered_tickers = parse_tickers(tickers)
        price_source = source if source is not None else default_market_source()
        req_start, req_end = (start, end) if (start and end) else market_period(MARKET_WINDOW_DAYS)
        req_symbols = list(ordered_tickers) + [idx for idx in INDICES if idx not in ordered_tickers]
        prices, fx = load_prices(price_source, req_symbols, req_start, req_end, include_fx=True)
        if fx is None:
            raise PriceError("USD/JPY 終値が取得できないため実価格モードを算出できません（0埋め禁止）。")

        asset_series = {t: prices[t] for t in ordered_tickers}
        bench_series = {idx: prices[idx] for idx in INDICES}
        common_cols = [asset_series[t] for t in ordered_tickers] + [bench_series[idx] for idx in INDICES] + [fx]
        common = pd.concat(common_cols, axis=1, sort=True).dropna()
        if len(common) < 21:
            raise PriceError(
                f"実価格・指数の共通営業日が不足しています（最低21日必要に対し {len(common)} 日。"
                "欠損日の0埋めは行いません）。"
            )
        common_tail = common.tail(MARKET_WINDOW_DAYS + 1)
        tail_start = common_tail.index[0]
        tail_end = common_tail.index[-1]

        # Preserve original series sliced to the [tail_start, tail_end] span so
        # build_jpy_return_panel performs exact alignment & dropped-day accounting.
        sliced_prices = {
            t: asset_series[t].loc[(asset_series[t].index >= tail_start) & (asset_series[t].index <= tail_end)]
            for t in ordered_tickers
        }
        sliced_fx = fx.loc[(fx.index >= tail_start) & (fx.index <= tail_end)]
        spot = float(common_tail.iloc[-1, -1])
        end_date_str = pd.Timestamp(tail_end).strftime("%Y-%m-%d")

        n_assets = len(ordered_tickers)
        equal_weight = 1.0 / float(n_assets)
        holdings_list: list[HoldingInput] = []
        for sym in ordered_tickers:
            kind = infer_asset_class(sym)
            native_val = (
                MARKET_VIRTUAL_BASE_JPY * equal_weight / spot
                if kind == AssetClass.US_EQUITY
                else MARKET_VIRTUAL_BASE_JPY * equal_weight
            )
            holdings_list.append(HoldingInput(sym, sym, kind, native_val))

        as_of_label = f"{end_date_str} 終値（実価格・仮想100万円）"
        shock_res = calculate_shock(
            holdings=holdings_list,
            scenario=preset_scenario,
            usdjpy=spot,
            data_mode=DataMode.LOCAL,
            valuation_as_of=as_of_label,
        )
        source_label = f"実価格（{type(price_source).__name__}・共通営業日アライン・0埋めなし）"
        hist_report = compute_historical_risk_report(
            holdings_list,
            sliced_prices,
            usdjpy_spot=spot,
            usdjpy_history=sliced_fx,
            shock_result=shock_res,
            history_source_label=source_label,
            is_synthetic_history=False,
            extra_warnings=(
                "実価格モードは指定銘柄に仮想元本100万円（等ウェイト）を当てた試算であり、実保有ではありません。",
            ),
        )
        hist_dict = historical_risk_to_dict(hist_report)
        betas = compute_holding_portfolio_betas(hist_report.panel)
        for item in hist_dict["risk_contribution"]["holdings"]:
            item["portfolio_beta"] = betas.get(item["symbol"])

        shock_dict = result_to_dict(shock_res)
        first_col = hist_report.panel.returns_df.iloc[:, 0]
        benchmark_beta = _compute_market_benchmark_beta(
            hist_report.panel.portfolio_returns,
            first_col,
            bench_series,
            fx,
        )
        scenarios = _build_scenario_cards(holdings_list, spot, DataMode.LOCAL, as_of_label)
        sparkline = _build_wealth_sparkline(
            hist_report.panel.portfolio_returns,
            float(shock_dict["summary"]["total_base_value_jpy"]),
        )
        equity_curve = _build_equity_curve_payload(
            hist_report.panel.portfolio_returns,
            hist_dict["max_drawdown"],
            benchmark_source=benchmark_source if benchmark_source is not None else price_source,
            preloaded_benchmarks=bench_series,
        )

        return {
            "view_mode": "market",
            "mode_badge": "実価格",
            "mode_description": "公開市場の過去終値による仮想100万円試算（実保有ではありません）",
            "is_demo": False,
            "is_real_holdings": False,
            "has_local_holdings": local_bundle is not None,
            "tickers": list(ordered_tickers),
            "market_tickers_default": list(DEFAULT_MARKET_TICKERS),
            "valuation_as_of": as_of_label,
            "usdjpy": spot,
            "portfolio": {
                "total_base_value_jpy": shock_dict["summary"]["total_base_value_jpy"],
                "holding_count": len(shock_dict["holdings"]),
                "asset_classes": _compute_asset_class_summary(shock_dict),
                "holdings": shock_dict["holdings"],
            },
            "sparkline": sparkline,
            "equity_curve": equity_curve,
            "scenarios": scenarios,
            "var_es_95": hist_dict["var_es_95"],
            "var_es_99": hist_dict["var_es_99"],
            "max_drawdown": hist_dict["max_drawdown"],
            "risk_contribution": {
                **hist_dict["risk_contribution"],
                "top_holdings": _format_top_risk_contributors(hist_dict, limit=5),
            },
            "benchmark_beta": benchmark_beta,
            "shock_preset": {
                "preset_id": DEFAULT_SHOCK_PRESET_ID,
                "scenario": shock_dict["scenario"],
                "summary": shock_dict["summary"],
                "holdings": shock_dict["holdings"],
            },
            "series_meta": hist_dict["series_meta"],
            "fund_proxy": _summarize_fund_proxies(holdings_list, fund_mapping),
            "heatmap": _build_heatmap_payload(hist_report.panel),
            "assumptions": shock_dict["assumptions"],
            "excluded_factors": shock_dict["excluded_factors"],
        }

    # normalized_mode == "local"
    if local_bundle is None:
        raise ShockCalculationError(
            "ローカル保有データが未設定です。保有資産を保存するか、合成デモ・実価格モードを選択してください。",
            error_code="no_local_holdings",
        )

    snap = local_bundle.holdings_snapshot
    shock_res = calculate_shock(
        holdings=snap.holdings,
        scenario=preset_scenario,
        usdjpy=local_bundle.effective_usdjpy,
        data_mode=DataMode.LOCAL,
        valuation_as_of=local_bundle.effective_as_of,
    )
    if _can_satisfy_from_local_prices(snap.holdings, local_bundle):
        assert local_bundle.price_bundle is not None
        pb = local_bundle.price_bundle
        hist_report = compute_historical_risk_report(
            snap.holdings,
            pb.price_series_by_symbol,
            usdjpy_spot=local_bundle.effective_usdjpy,
            usdjpy_history=pb.usdjpy_history,
            shock_result=shock_res,
            history_source_label=(
                f"ローカル価格履歴ファイル（{pb.source_path.name}、"
                f"共通 {pb.common_aligned_days} 日・非対称欠損 {pb.dropped_asymmetric_days} 日除外）"
            ),
            is_synthetic_history=False,
            extra_warnings=local_bundle.warnings,
        )
    else:
        price_map, fx_history, source_label, proxy_warnings = resolve_synthetic_history_for_holdings(
            snap.holdings, DataMode.LOCAL
        )
        hist_report = compute_historical_risk_report(
            snap.holdings,
            price_map,
            usdjpy_spot=local_bundle.effective_usdjpy,
            usdjpy_history=fx_history,
            shock_result=shock_res,
            history_source_label=source_label,
            is_synthetic_history=True,
            extra_warnings=tuple(local_bundle.warnings) + tuple(proxy_warnings),
        )

    hist_dict = historical_risk_to_dict(hist_report)
    betas = compute_holding_portfolio_betas(hist_report.panel)
    for item in hist_dict["risk_contribution"]["holdings"]:
        item["portfolio_beta"] = betas.get(item["symbol"])

    shock_dict = result_to_dict(shock_res)
    scenarios = _build_scenario_cards(
        snap.holdings,
        local_bundle.effective_usdjpy,
        DataMode.LOCAL,
        local_bundle.effective_as_of,
    )
    sparkline = _build_wealth_sparkline(
        hist_report.panel.portfolio_returns,
        float(shock_dict["summary"]["total_base_value_jpy"]),
    )
    equity_curve = _build_equity_curve_payload(
        hist_report.panel.portfolio_returns,
        hist_dict["max_drawdown"],
        benchmark_source=None,  # Strictly offline in local holdings mode
    )
    benchmark_beta = {
        "is_available": False,
        "basis": "local_offline_privacy",
        "basis_label": "実保有オフライン保護（外部指数未送信）",
        "nasdaq_symbol": "^IXIC",
        "nasdaq_label": "NASDAQ総合",
        "nasdaq_beta": None,
        "nikkei_symbol": "^N225",
        "nikkei_label": "日経225",
        "nikkei_beta": None,
        "n_observations": hist_dict["series_meta"]["n_observations"],
        "note": (
            "実保有銘柄の外部送信を防ぐため、実保有モードでは外部指数への自動通信を行いません。"
            "対指数βの確認は「実価格」モードまたは「比較」画面をご利用ください。"
        ),
    }

    return {
        "view_mode": "local",
        "mode_badge": "実保有",
        "mode_description": "ローカル保存の保有データ（オフライン計算・リポジトリ非追跡）",
        "is_demo": False,
        "is_real_holdings": True,
        "has_local_holdings": True,
        "tickers": [h.symbol for h in snap.holdings],
        "market_tickers_default": list(DEFAULT_MARKET_TICKERS),
        "valuation_as_of": shock_dict["valuation_as_of"],
        "usdjpy": shock_dict["usdjpy"],
        "portfolio": {
            "total_base_value_jpy": shock_dict["summary"]["total_base_value_jpy"],
            "holding_count": len(shock_dict["holdings"]),
            "asset_classes": _compute_asset_class_summary(shock_dict),
            "holdings": shock_dict["holdings"],
        },
        "sparkline": sparkline,
        "equity_curve": equity_curve,
        "scenarios": scenarios,
        "var_es_95": hist_dict["var_es_95"],
        "var_es_99": hist_dict["var_es_99"],
        "max_drawdown": hist_dict["max_drawdown"],
        "risk_contribution": {
            **hist_dict["risk_contribution"],
            "top_holdings": _format_top_risk_contributors(hist_dict, limit=5),
        },
        "benchmark_beta": benchmark_beta,
        "shock_preset": {
            "preset_id": DEFAULT_SHOCK_PRESET_ID,
            "scenario": shock_dict["scenario"],
            "summary": shock_dict["summary"],
            "holdings": shock_dict["holdings"],
        },
        "series_meta": hist_dict["series_meta"],
        "fund_proxy": _summarize_fund_proxies(snap.holdings, fund_mapping),
        "heatmap": _build_heatmap_payload(hist_report.panel),
        "assumptions": shock_dict["assumptions"],
        "excluded_factors": shock_dict["excluded_factors"],
    }


def _classify_index_error(exc: Exception) -> str:
    msg = str(exc).lower()
    if isinstance(exc, ModuleNotFoundError) or "no module named 'yfinance'" in msg or "yfinance" in msg and "module" in msg:
        return "yfinance未導入"
    if isinstance(exc, TimeoutError) or "timed out" in msg or "timeout" in msg:
        return "通信タイムアウト"
    if any(tok in msg for tok in ("connection", "network", "dns", "nameresolution", "urlopen", "failed to perform", "offline")):
        return "通信失敗"
    if any(tok in msg for tok in ("possibly delisted", "not found", "no timezone found", "404")):
        return "Yahoo未提供"
    if any(tok in msg for tok in ("at least 2", "no prices", "empty", "insufficient")):
        return "データ不足"
    return "通信失敗"


def build_market_index_strip(
    source: Optional[PriceSource] = None,
    *,
    start: Optional[str] = None,
    end: Optional[str] = None,
) -> dict[str, Any]:
    """Fetch daily-close market index strip (S&P 500, NASDAQ, Nikkei 225, TOPIX) via existing `load_prices`.

    Never fills missing indices with 0 or estimated values; unavailable indices return `available: False`
    with a concise Japanese `reason_label`.
    """
    price_source: PriceSource = source if source is not None else YahooSource()
    today = date.today()
    req_start = start or (today - timedelta(days=75)).isoformat()
    req_end = end or (today + timedelta(days=1)).isoformat()

    items: list[dict[str, Any]] = []
    for key, symbol, label, unit in MARKET_INDEX_STRIP_SPECS:
        try:
            series_map, _ = load_prices(price_source, [symbol], req_start, req_end, include_fx=False)
            valid = series_map[symbol].dropna()
            if len(valid) < 2:
                raise PriceError("at least 2 daily closes required")
            last_close = float(valid.iloc[-1])
            prev_close = float(valid.iloc[-2])
            if prev_close <= 0.0:
                raise PriceError("non-positive previous close")
            change_pct = (last_close - prev_close) / prev_close
            spark = [round(float(v), 4) for v in valid.tail(MARKET_INDEX_SPARKLINE_DAYS).tolist()]
            as_of = pd.Timestamp(valid.index[-1]).strftime("%Y-%m-%d")
            items.append(
                {
                    "key": key,
                    "symbol": symbol,
                    "label": label,
                    "unit": unit,
                    "available": True,
                    "last_close": round(last_close, 2),
                    "change_pct": float(change_pct),
                    "as_of": as_of,
                    "sparkline": spark,
                    "status_label": None,
                    "reason_label": None,
                }
            )
        except Exception as exc:
            items.append(
                {
                    "key": key,
                    "symbol": symbol,
                    "label": label,
                    "unit": unit,
                    "available": False,
                    "last_close": None,
                    "change_pct": None,
                    "as_of": None,
                    "sparkline": [],
                    "status_label": "取得不可",
                    "reason_label": _classify_index_error(exc),
                }
            )

    return {
        "basis": "daily_close",
        "basis_label": "指数は実データ（日次終値・リアルタイムではありません）",
        "sparkline_days": MARKET_INDEX_SPARKLINE_DAYS,
        "indices": items,
    }


def build_stock_detail_payload(
    ticker: str,
    *,
    price_source: Optional[PriceSource] = None,
    valuation_source: Optional[ValuationSource] = None,
    search_provider: Optional[TickerSearchProvider] = None,
) -> dict[str, Any]:
    """Build stock-detail stretch & valuation payload using existing `stretch` and `valuation` layers."""
    resolved = resolve_ticker(ticker, search_provider=search_provider)
    sym = resolved.symbol

    if sym == "DEMO":
        demo_src = DemoChartSource()
        prices, _ = load_prices(demo_src, ["DEMO"], "2024-01-01", "2027-01-01", include_fx=False)
        close = prices["DEMO"].dropna()
        stretch_data = compute_stretch(close)
        val_metrics = {
            k: {
                "value": None,
                "percentile": None,
                "status": "合成デモ（公開財務データなし）",
                "history_count": 0,
                "history_start": None,
                "history_end": None,
            }
            for k in ("per", "provider_per", "pbr", "psr", "dividend_yield_pct", "fcf_yield_pct")
        }
        return {
            "ticker": "DEMO",
            "query": resolved.query,
            "resolved_name": resolved.name,
            "resolution_source": resolved.source,
            "is_demo": True,
            "as_of": pd.Timestamp(close.index[-1]).strftime("%Y-%m-%d") if len(close) else None,
            "n_sessions": int(len(close)),
            "stretch": stretch_data,
            "valuation": {"as_of": None, "metrics": val_metrics},
        }

    p_src: PriceSource = price_source if price_source is not None else default_market_source()
    v_src: ValuationSource = valuation_source if valuation_source is not None else YahooMetrics()
    req_start, req_end = chart_period()
    prices, _ = load_prices(p_src, [sym], req_start, req_end, include_fx=False)
    close = prices[sym].dropna()
    stretch_data = compute_stretch(close)
    val_data = compute_valuation(v_src, sym)
    return {
        "ticker": sym,
        "query": resolved.query,
        "resolved_name": resolved.name,
        "resolution_source": resolved.source,
        "is_demo": False,
        "as_of": pd.Timestamp(close.index[-1]).strftime("%Y-%m-%d") if len(close) else None,
        "n_sessions": int(len(close)),
        "stretch": stretch_data,
        "valuation": val_data,
    }


class DashboardRequestHandler(BaseHTTPRequestHandler):
    """Loopback-only HTTP handler for the unified RiskLens dashboard."""

    market_source: Optional[PriceSource] = None

    def log_message(self, format: str, *args: Any) -> None:
        # Suppress request logs to avoid leaking local queries or holdings.
        return

    @property
    def _local_bundle(self) -> Optional[LocalPortfolioBundle]:
        lock = getattr(self.server, "state_lock", None)
        if lock is not None:
            with lock:
                return getattr(self.server, "local_bundle", None)
        return getattr(self.server, "local_bundle", None)

    def _set_local_bundle(self, bundle: Optional[LocalPortfolioBundle]) -> None:
        lock = getattr(self.server, "state_lock", None)
        if lock is not None:
            with lock:
                self.server.local_bundle = bundle  # type: ignore[attr-defined]
        else:
            self.server.local_bundle = bundle  # type: ignore[attr-defined]

    @property
    def _holdings_store_path(self) -> Optional[Path]:
        return getattr(self.server, "holdings_store_path", None)

    @property
    def _market_source(self) -> PriceSource:
        srv_source = getattr(self.server, "market_source", None)
        if srv_source is not None:
            return srv_source
        if self.market_source is not None:
            return self.market_source
        return default_market_source()

    @property
    def _rf_fetcher(self) -> Any:
        return getattr(self.server, "rf_fetcher", None)

    @property
    def _index_source(self) -> Optional[PriceSource]:
        return getattr(self.server, "index_source", None)

    @property
    def _valuation_source(self) -> Optional[ValuationSource]:
        return getattr(self.server, "valuation_source", None)

    @property
    def _fund_mapping(self) -> Optional[dict[str, str | FundBenchmark]]:
        return getattr(self.server, "fund_mapping", None)

    def _get_equity_benchmark_source(self) -> PriceSource:
        injected = getattr(self.server, "index_source", None)
        if injected is not None:
            return injected
        lock = getattr(self.server, "state_lock", None)
        cache_attr = "_equity_bench_cache"
        base_src = YahooSource()

        class _CachedBenchSource:
            def close(self_inner, ticker: str, start: str, end: str) -> pd.Series:
                now = time.monotonic()
                key = (ticker, start, end)
                if lock is not None:
                    with lock:
                        cache = getattr(self.server, cache_attr, None)
                        if isinstance(cache, dict) and key in cache:
                            ts, series = cache[key]
                            if (now - ts) < MARKET_INDEX_CACHE_TTL_SEC:
                                return series
                series = base_src.close(ticker, start, end)
                if lock is not None:
                    with lock:
                        cache = getattr(self.server, cache_attr, None)
                        if not isinstance(cache, dict):
                            cache = {}
                            setattr(self.server, cache_attr, cache)
                        cache[key] = (now, series)
                return series

        return _CachedBenchSource()

    def _get_market_index_strip_payload(self) -> dict[str, Any]:
        injected = self._index_source
        if injected is not None:
            return build_market_index_strip(injected)
        lock = getattr(self.server, "state_lock", None)
        now = time.monotonic()
        if lock is not None:
            with lock:
                cached = getattr(self.server, "_index_strip_cache", None)
                if cached is not None and (now - cached[0]) < MARKET_INDEX_CACHE_TTL_SEC:
                    return cached[1]
        payload = build_market_index_strip(YahooSource())
        if lock is not None:
            with lock:
                self.server._index_strip_cache = (now, payload)  # type: ignore[attr-defined]
        return payload

    def _is_allowed_host_header(self) -> bool:
        host_header = (self.headers.get("Host") or "").strip().lower()
        if not host_header:
            return False
        port = self.server.server_port
        allowed = {
            f"127.0.0.1:{port}",
            f"localhost:{port}",
            f"[::1]:{port}",
        }
        return host_header in allowed

    @property
    def _ticker_search_provider(self) -> Optional[TickerSearchProvider]:
        return getattr(self.server, "ticker_search_provider", None)

    def _send_bytes(
        self,
        status: HTTPStatus,
        content_type: str,
        data: bytes,
        *,
        extra_headers: Optional[Mapping[str, str]] = None,
    ) -> None:
        self.send_response(int(status))
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        if extra_headers:
            for k, v in extra_headers.items():
                self.send_header(k, v)
        self.end_headers()
        self.wfile.write(data)

    def _send_json(
        self,
        status: HTTPStatus,
        body: dict[str, Any],
        *,
        extra_headers: Optional[Mapping[str, str]] = None,
    ) -> None:
        encoded = json.dumps(body, ensure_ascii=False, allow_nan=False).encode("utf-8")
        self._send_bytes(
            status,
            "application/json; charset=utf-8",
            encoded,
            extra_headers=extra_headers,
        )

    def _send_raw_json(
        self,
        status: HTTPStatus,
        json_text: str,
        *,
        extra_headers: Optional[Mapping[str, str]] = None,
    ) -> None:
        self._send_bytes(
            status,
            "application/json; charset=utf-8",
            json_text.encode("utf-8"),
            extra_headers=extra_headers,
        )

    def _send_html(self, html_text: str) -> None:
        self._send_bytes(HTTPStatus.OK, "text/html; charset=utf-8", html_text.encode("utf-8"))

    def _send_markdown(self, md_text: str, *, filename: Optional[str] = None) -> None:
        encoded = md_text.encode("utf-8")
        self.send_response(int(HTTPStatus.OK))
        self.send_header("Content-Type", "text/markdown; charset=utf-8")
        if filename:
            self.send_header("Content-Disposition", f'attachment; filename="{filename}"')
        self.send_header("Content-Length", str(len(encoded)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(encoded)

    def _read_json_body(self) -> Optional[dict[str, Any]]:
        content_length_raw = self.headers.get("Content-Length")
        try:
            content_length = int(content_length_raw or "0")
        except ValueError:
            self._send_json(
                HTTPStatus.BAD_REQUEST,
                {"error_code": "invalid_content_length", "message": "Content-Length が不正です。"},
            )
            return None

        if content_length <= 0 or content_length > MAX_REQUEST_BYTES:
            self._send_json(
                HTTPStatus.BAD_REQUEST,
                {"error_code": "invalid_payload_size", "message": "リクエストボディのサイズが不正です。"},
            )
            return None

        raw_body = self.rfile.read(content_length)
        try:
            payload = json.loads(raw_body.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            self._send_json(
                HTTPStatus.BAD_REQUEST,
                {"error_code": "invalid_json", "message": "JSON の解析に失敗しました。"},
            )
            return None
        if not isinstance(payload, dict):
            self._send_json(
                HTTPStatus.BAD_REQUEST,
                {"error_code": "invalid_json", "message": "JSON オブジェクトを指定してください。"},
            )
            return None
        return payload

    def do_GET(self) -> None:  # noqa: N802
        if not self._is_allowed_host_header():
            self._send_json(
                HTTPStatus.FORBIDDEN,
                {"error_code": "forbidden_host", "message": "ループバック以外の Host ヘッダは拒否されました。"},
            )
            return

        url = urlsplit(self.path)
        path = url.path
        query = parse_qs(url.query)

        # 1. Static asset allowlist
        if path in STATIC_ASSET_ALLOWLIST:
            fname, mime = STATIC_ASSET_ALLOWLIST[path]
            self._send_bytes(HTTPStatus.OK, mime, (WEB_DIR / fname).read_bytes())
            return

        # 2. Unified HTML pages
        if path in ("/", "/index.html", "/dashboard"):
            self._send_html(render_unified_page("dashboard"))
            return
        if path == "/shock":
            self._send_html(render_unified_page("shock"))
            return
        if path == "/charts":
            self._send_html(render_unified_page("charts"))
            return
        if path == "/portfolio":
            self._send_html(render_unified_page("portfolio"))
            return
        if path == "/optimization":
            self._send_html(render_unified_page("optimization"))
            return
        if path == "/compare" and "mode" not in query and "symbols" not in query:
            self._send_html(render_unified_page("compare"))
            return

        # 3. Unified API endpoints (single port)
        try:
            if path == "/api/dashboard":
                req_mode = query.get("mode", ["auto"])[0].strip().lower()
                if req_mode == "auto":
                    req_mode = "local" if self._local_bundle is not None else "demo"
                tickers_raw = query.get("tickers", [""])[0] or None
                payload = build_dashboard_payload(
                    mode=req_mode,
                    tickers=tickers_raw,
                    source=self._market_source if req_mode == "market" else None,
                    benchmark_source=(
                        self._get_equity_benchmark_source() if req_mode in ("demo", "market") else None
                    ),
                    local_bundle=self._local_bundle,
                    fund_mapping=self._fund_mapping,
                )
                self._send_json(HTTPStatus.OK, payload)
                return

            if path == "/api/market-indices":
                self._send_json(HTTPStatus.OK, self._get_market_index_strip_payload())
                return

            if path == "/api/stock-detail":
                ticker = query.get("ticker", [""])[0]
                detail = build_stock_detail_payload(
                    ticker,
                    price_source=self._market_source,
                    valuation_source=self._valuation_source,
                    search_provider=self._ticker_search_provider,
                )
                self._send_json(
                    HTTPStatus.OK,
                    detail,
                    extra_headers={"X-Resolved-Ticker": str(detail["ticker"])},
                )
                return

            if path == "/api/initial":
                self._send_json(HTTPStatus.OK, build_initial_payload(self._local_bundle))
                return

            if path == "/api/holdings":
                self._send_json(
                    HTTPStatus.OK,
                    bundle_to_saved_holdings_dict(
                        self._local_bundle,
                        self._holdings_store_path,
                    ),
                )
                return

            if path == "/history":
                raw_ticker = query.get("ticker", [""])[0]
                resolved = resolve_ticker(
                    raw_ticker,
                    search_provider=self._ticker_search_provider,
                )
                if resolved.symbol == "DEMO":
                    body = chart_json(DemoChartSource(), resolved.symbol, "2024-01-01", "2027-01-01")
                else:
                    body = chart_json(self._market_source, resolved.symbol, *chart_period())
                self._send_raw_json(
                    HTTPStatus.OK,
                    body,
                    extra_headers={"X-Resolved-Ticker": resolved.symbol},
                )
                return

            if path == "/basket":
                src = self._market_source if query.get("mode") == ["market"] else None
                self._send_raw_json(HTTPStatus.OK, json.dumps(portfolio_data(src), allow_nan=False))
                return

            if path in ("/compare", "/api/compare"):
                if query.get("mode") == ["demo"]:
                    body = comparison_json(demo_levels(), RollingComparison.extensions)
                else:
                    tickers = query.get("symbols", [""])[0].split(",")
                    body = market_json(
                        self._market_source,
                        tickers,
                        *chart_period(),
                        RollingComparison.extensions,
                    )
                self._send_raw_json(HTTPStatus.OK, body)
                return

            if path in ("/analysis", "/report.md"):
                days = int(query.get("days", ["250"])[0])
                mode = query.get("mode", ["demo"])[0]
                tickers_raw = query.get("tickers", [""])[0] or None
                cap_raw = query.get("cap", [""])[0] or None
                rf_source = query.get("rf", ["none"])[0]
                opt_payload = optimization_report(
                    days,
                    mode=mode,
                    tickers=tickers_raw,
                    source=self._market_source if mode == "market" else None,
                    cap=cap_raw,
                    rf_source=rf_source,
                    rf_fetcher=self._rf_fetcher,
                )
                if path == "/report.md":
                    self._send_markdown(render_optimization_report_markdown(opt_payload))
                    return
                self._send_raw_json(HTTPStatus.OK, json.dumps(opt_payload, allow_nan=False))
                return
        except AmbiguousTickerError as exc:
            self._send_json(
                HTTPStatus.BAD_REQUEST,
                {
                    "error_code": exc.error_code,
                    "message": str(exc),
                    "error": str(exc),
                    "query": exc.query,
                    "candidates": [c.to_dict() for c in exc.candidates],
                },
            )
            return
        except (ShockCalculationError, PriceError, ValueError) as exc:
            self._send_json(
                HTTPStatus.BAD_REQUEST,
                {
                    "error_code": getattr(exc, "error_code", "dashboard_error"),
                    "message": str(exc),
                    "error": str(exc),
                },
            )
            return

        self._send_json(
            HTTPStatus.NOT_FOUND,
            {"error_code": "not_found", "message": f"未定義のパスです: {path}"},
        )

    def do_POST(self) -> None:  # noqa: N802
        if not self._is_allowed_host_header():
            self._send_json(
                HTTPStatus.FORBIDDEN,
                {"error_code": "forbidden_host", "message": "ループバック以外の Host ヘッダは拒否されました。"},
            )
            return

        path = urlsplit(self.path).path
        if path == "/api/holdings":
            store_path = self._holdings_store_path
            if store_path is None:
                self._send_json(
                    HTTPStatus.BAD_REQUEST,
                    {"error_code": "store_disabled", "message": "ローカル保存ストアが無効化されています。"},
                )
                return
            payload = self._read_json_body()
            if payload is None:
                return
            try:
                bundle = save_local_holdings(payload, store_path)
                self._set_local_bundle(bundle)
                dash = build_dashboard_payload(mode="local", local_bundle=bundle)
            except (ShockCalculationError, ValueError) as exc:
                self._send_json(
                    HTTPStatus.BAD_REQUEST,
                    {"error_code": getattr(exc, "error_code", "invalid_holding"), "message": str(exc)},
                )
                return
            resp_body = bundle_to_saved_holdings_dict(bundle, store_path)
            resp_body["dashboard"] = dash
            self._send_json(HTTPStatus.OK, resp_body)
            return

        if path not in ("/api/calculate", "/api/report.md"):
            self._send_json(
                HTTPStatus.NOT_FOUND,
                {"error_code": "not_found", "message": f"未定義のパスです: {path}"},
            )
            return

        payload = self._read_json_body()
        if payload is None:
            return

        try:
            holdings, scenario, usdjpy, data_mode, as_of = parse_calculation_request(payload)
            bt_win = _parse_backtest_window(payload.get("backtest_window"))
            compound_sc, compound_sens = parse_compound_stress_subrequest(
                payload.get("compound_stress"),
                holdings,
                data_mode=data_mode,
            )
            result = calculate_shock(
                holdings=holdings,
                scenario=scenario,
                usdjpy=usdjpy,
                data_mode=data_mode,
                valuation_as_of=as_of,
            )
            compound_res = calculate_compound_stress(
                holdings=holdings,
                scenario=compound_sc,
                usdjpy=usdjpy,
                sensitivities=compound_sens,
                data_mode=data_mode,
                valuation_as_of=as_of,
            )
            hist_dict, bt_dict = _build_historical_and_backtest_dicts(
                holdings,
                usdjpy=usdjpy,
                data_mode=data_mode,
                shock_result=result,
                local_bundle=self._local_bundle,
                backtest_window=bt_win,
            )
        except ShockCalculationError as exc:
            self._send_json(
                HTTPStatus.BAD_REQUEST,
                {"error_code": exc.error_code, "message": str(exc)},
            )
            return

        shock_dict = result_to_dict(result)
        compound_dict = compound_result_to_dict(compound_res)
        if path == "/api/report.md":
            md_text = render_risk_report_markdown(
                shock_dict,
                hist_dict,
                compound_stress_dict=compound_dict,
                backtest_dict=bt_dict,
                customer_name=payload.get("customer_name"),
                include_customer_name=bool(payload.get("include_customer_name", False)),
                client_memo=payload.get("client_memo"),
            )
            fname = "risklens-report-demo.md" if result.is_demo else "risklens-report-local.md"
            self._send_markdown(md_text, filename=fname)
            return

        shock_dict["compound_stress"] = compound_dict
        shock_dict["historical_risk"] = hist_dict
        shock_dict["backtest"] = bt_dict
        self._send_json(HTTPStatus.OK, shock_dict)

    def do_DELETE(self) -> None:  # noqa: N802
        if not self._is_allowed_host_header():
            self._send_json(
                HTTPStatus.FORBIDDEN,
                {"error_code": "forbidden_host", "message": "ループバック以外の Host ヘッダは拒否されました。"},
            )
            return

        path = urlsplit(self.path).path
        if path != "/api/holdings":
            self._send_json(
                HTTPStatus.NOT_FOUND,
                {"error_code": "not_found", "message": f"未定義のパスです: {path}"},
            )
            return

        store_path = self._holdings_store_path
        if store_path is None:
            self._send_json(
                HTTPStatus.BAD_REQUEST,
                {"error_code": "store_disabled", "message": "ローカル保存ストアが無効化されています。"},
            )
            return

        try:
            deleted = delete_saved_holdings(store_path)
        except (ShockCalculationError, ValueError) as exc:
            self._send_json(
                HTTPStatus.BAD_REQUEST,
                {"error_code": getattr(exc, "error_code", "delete_error"), "message": str(exc)},
            )
            return

        self._set_local_bundle(None)
        body = bundle_to_saved_holdings_dict(None, store_path)
        body["deleted"] = deleted
        self._send_json(HTTPStatus.OK, body)


def create_dashboard_server(
    host: str = "127.0.0.1",
    port: int = 8765,
    *,
    local_bundle: Optional[LocalPortfolioBundle] = None,
    market_source: Optional[PriceSource] = None,
    index_source: Optional[PriceSource] = None,
    valuation_source: Optional[ValuationSource] = None,
    fund_mapping: Optional[dict[str, str | FundBenchmark]] = None,
    rf_fetcher: Any = None,
    holdings_store_path: Optional[str | Path] = DEFAULT_HOLDINGS_STORE_PATH,
    ticker_search_provider: Optional[TickerSearchProvider] = None,
) -> ThreadingHTTPServer:
    """Create a loopback-only unified Dashboard ThreadingHTTPServer; refuses external bindings."""
    if host not in ALLOWED_LOOPBACK_HOSTS:
        raise ValueError(
            f"外部公開を防ぐため、ループバックアドレス（127.0.0.1 / localhost）のみ許可しています: {host!r}"
        )

    resolved_store_path: Optional[Path] = None
    if holdings_store_path is not None:
        resolved_store_path = ensure_gitignored_store_path(holdings_store_path)

    effective_bundle = local_bundle
    if effective_bundle is None and resolved_store_path is not None:
        effective_bundle = load_saved_holdings_bundle(resolved_store_path)

    server = ThreadingHTTPServer((host, port), DashboardRequestHandler)
    server.state_lock = threading.Lock()  # type: ignore[attr-defined]
    server.local_bundle = effective_bundle  # type: ignore[attr-defined]
    server.holdings_store_path = resolved_store_path  # type: ignore[attr-defined]
    server.market_source = market_source  # type: ignore[attr-defined]
    server.index_source = index_source  # type: ignore[attr-defined]
    server.valuation_source = valuation_source  # type: ignore[attr-defined]
    server.fund_mapping = fund_mapping  # type: ignore[attr-defined]
    server._index_strip_cache = None  # type: ignore[attr-defined]
    server.rf_fetcher = rf_fetcher  # type: ignore[attr-defined]
    server.ticker_search_provider = ticker_search_provider  # type: ignore[attr-defined]
    return server
