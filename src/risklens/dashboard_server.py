"""Unified local-only dashboard HTTP server for RiskLens (loopback only).

Design constraints:
- Strictly binds to loopback (`127.0.0.1` / `localhost` / `::1`) and validates Host headers.
- Reuses existing calculation modules without altering any financial calculation logic.
- Synthetic demo (`demo`), public real prices (`market`, virtual 1,000,000 JPY), and local
  user holdings (`local`) are strictly separated and explicitly badged.
- Zero `gs_quant` imports.
"""

from __future__ import annotations

import json
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Optional, Sequence
from urllib.parse import parse_qs, urlsplit

import pandas as pd

from risklens.comparison import compare
from risklens.comparison_data import INDICES, demo_levels
from risklens.jpy_returns import resolve_synthetic_history_for_holdings
from risklens.local_loader import LocalPortfolioBundle
from risklens.optimization_app import (
    BASE as MARKET_VIRTUAL_BASE_JPY,
    DEFAULT_MARKET_TICKERS,
    default_market_source,
    infer_asset_class,
    market_period,
    parse_tickers,
)
from risklens.prices import PriceError, PriceSource, load_prices
from risklens.report_export import compute_holding_portfolio_betas
from risklens.risk_metrics import compute_historical_risk_report, historical_risk_to_dict
from risklens.shock import (
    AssetClass,
    DataMode,
    HoldingInput,
    SHOCK_PRESETS,
    ShockCalculationError,
    ShockScenario,
    calculate_shock,
    get_demo_portfolio,
    result_to_dict,
)

ALLOWED_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})
WEB_DIR = Path(__file__).resolve().parent / "web"
DASHBOARD_HTML_PATH = WEB_DIR / "dashboard.html"
MAX_REQUEST_BYTES = 1_048_576
DEFAULT_SHOCK_PRESET_ID = "us_down10_fx_down5"
MARKET_WINDOW_DAYS = 250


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


def build_dashboard_payload(
    *,
    mode: str = "demo",
    tickers: Optional[str | Sequence[str]] = None,
    source: Optional[PriceSource] = None,
    local_bundle: Optional[LocalPortfolioBundle] = None,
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
        "assumptions": shock_dict["assumptions"],
        "excluded_factors": shock_dict["excluded_factors"],
    }


class DashboardRequestHandler(BaseHTTPRequestHandler):
    """Loopback-only HTTP handler for the unified RiskLens dashboard."""

    market_source: Optional[PriceSource] = None

    def log_message(self, format: str, *args: Any) -> None:
        # Suppress request logs to avoid leaking local queries or holdings.
        return

    @property
    def _local_bundle(self) -> Optional[LocalPortfolioBundle]:
        return getattr(self.server, "local_bundle", None)

    @property
    def _market_source(self) -> PriceSource:
        srv_source = getattr(self.server, "market_source", None)
        if srv_source is not None:
            return srv_source
        if self.market_source is not None:
            return self.market_source
        return default_market_source()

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

    def _send_bytes(self, status: HTTPStatus, content_type: str, data: bytes) -> None:
        self.send_response(int(status))
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def _send_json(self, status: HTTPStatus, body: dict[str, Any]) -> None:
        encoded = json.dumps(body, ensure_ascii=False, allow_nan=False).encode("utf-8")
        self._send_bytes(status, "application/json; charset=utf-8", encoded)

    def _send_html(self, html_text: str) -> None:
        self._send_bytes(HTTPStatus.OK, "text/html; charset=utf-8", html_text.encode("utf-8"))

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

        if path in ("/", "/index.html", "/dashboard"):
            self._send_html(DASHBOARD_HTML_PATH.read_text(encoding="utf-8"))
            return

        if path == "/api/dashboard":
            req_mode = query.get("mode", ["auto"])[0].strip().lower()
            if req_mode == "auto":
                req_mode = "local" if self._local_bundle is not None else "demo"
            tickers_raw = query.get("tickers", [""])[0] or None
            try:
                payload = build_dashboard_payload(
                    mode=req_mode,
                    tickers=tickers_raw,
                    source=self._market_source if req_mode == "market" else None,
                    local_bundle=self._local_bundle,
                )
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
            self._send_json(HTTPStatus.OK, payload)
            return

        self._send_json(
            HTTPStatus.NOT_FOUND,
            {"error_code": "not_found", "message": f"未定義のパスです: {path}"},
        )


def create_dashboard_server(
    host: str = "127.0.0.1",
    port: int = 8765,
    *,
    local_bundle: Optional[LocalPortfolioBundle] = None,
    market_source: Optional[PriceSource] = None,
) -> ThreadingHTTPServer:
    """Create a loopback-only unified Dashboard ThreadingHTTPServer; refuses external bindings."""
    if host not in ALLOWED_LOOPBACK_HOSTS:
        raise ValueError(
            f"外部公開を防ぐため、ループバックアドレス（127.0.0.1 / localhost）のみ許可しています: {host!r}"
        )
    server = ThreadingHTTPServer((host, port), DashboardRequestHandler)
    server.local_bundle = local_bundle  # type: ignore[attr-defined]
    server.market_source = market_source  # type: ignore[attr-defined]
    return server
