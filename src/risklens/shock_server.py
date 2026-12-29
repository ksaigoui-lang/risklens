"""Local-only HTTP server for Stage 1 shock scenario UI.

Strictly binds to loopback (`127.0.0.1` / `localhost`) to prevent accidental
external exposure. Uses Python standard library only (zero `gs_quant` dependency).
"""

from __future__ import annotations

import json
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Optional

from risklens.backtest import run_historical_var_backtest, var_backtest_to_dict
from risklens.compound_stress import (
    COMPOUND_STRESS_PRESETS,
    CompoundStressScenario,
    calculate_compound_stress,
    compound_presets_to_list,
    compound_result_to_dict,
    parse_compound_stress_subrequest,
)
from risklens.jpy_returns import resolve_synthetic_history_for_holdings
from risklens.local_loader import LocalPortfolioBundle
from risklens.report_export import (
    compute_holding_portfolio_betas,
    render_risk_report_markdown,
)
from risklens.risk_metrics import (
    compute_historical_risk_report,
    historical_risk_to_dict,
)
from risklens.shock import (
    AssetClass,
    DataMode,
    ShockCalculationError,
    ShockScenario,
    calculate_shock,
    get_demo_portfolio,
    parse_calculation_request,
    presets_to_list,
    result_to_dict,
)

ALLOWED_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})
WEB_DIR = Path(__file__).resolve().parent / "web"
SHOCK_HTML_PATH = WEB_DIR / "shock.html"
MAX_REQUEST_BYTES = 1_048_576  # 1 MiB safety limit for local JSON payloads
DEFAULT_BACKTEST_WINDOW = 60


def _can_satisfy_from_local_prices(
    holdings: Any,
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


def _parse_backtest_window(raw_window: Any) -> int:
    if raw_window is None or raw_window == "":
        return DEFAULT_BACKTEST_WINDOW
    if isinstance(raw_window, bool):
        raise ShockCalculationError("backtest_window は整数で指定してください。")
    try:
        win = int(raw_window)
    except (TypeError, ValueError) as exc:
        raise ShockCalculationError(f"backtest_window が不正です: {raw_window!r}") from exc
    if win < 10 or win > 250:
        raise ShockCalculationError(
            f"backtest_window は 10〜250 営業日の範囲で指定してください: {win}"
        )
    return win


def _build_historical_and_backtest_dicts(
    holdings: Any,
    *,
    usdjpy: Any,
    data_mode: Any,
    shock_result: Any,
    local_bundle: Optional[LocalPortfolioBundle] = None,
    backtest_window: int = DEFAULT_BACKTEST_WINDOW,
) -> tuple[dict[str, Any], dict[str, Any]]:
    # Strict separation: DEMO mode NEVER reads local price history files.
    if data_mode == DataMode.LOCAL and _can_satisfy_from_local_prices(holdings, local_bundle):
        assert local_bundle is not None and local_bundle.price_bundle is not None
        pb = local_bundle.price_bundle
        report = compute_historical_risk_report(
            holdings,
            pb.price_series_by_symbol,
            usdjpy_spot=usdjpy,
            usdjpy_history=pb.usdjpy_history,
            shock_result=shock_result,
            history_source_label=(
                f"ローカル価格履歴ファイル（{pb.source_path.name}、"
                f"共通 {pb.common_aligned_days} 日・非対称欠損 {pb.dropped_asymmetric_days} 日除外）"
            ),
            is_synthetic_history=False,
            extra_warnings=local_bundle.warnings,
        )
    else:
        price_map, fx_history, source_label, proxy_warnings = resolve_synthetic_history_for_holdings(
            holdings, data_mode
        )
        report = compute_historical_risk_report(
            holdings,
            price_map,
            usdjpy_spot=usdjpy,
            usdjpy_history=fx_history,
            shock_result=shock_result,
            history_source_label=source_label,
            is_synthetic_history=True,
            extra_warnings=proxy_warnings,
        )

    bt_report = run_historical_var_backtest(
        report.panel,
        holdings,
        estimation_window=backtest_window,
        confidence_level=0.95,
    )
    hist_dict = historical_risk_to_dict(report)
    betas = compute_holding_portfolio_betas(report.panel)
    for item in hist_dict["risk_contribution"]["holdings"]:
        item["portfolio_beta"] = betas.get(item["symbol"])
    return hist_dict, var_backtest_to_dict(bt_report)


def _default_compound_scenario() -> CompoundStressScenario:
    p = COMPOUND_STRESS_PRESETS[0]  # 金利+1%＋円高10%（金利上昇・円高複合）
    return CompoundStressScenario(
        us_equity_shock=p.us_equity_shock,
        jp_equity_shock=p.jp_equity_shock,
        fx_shock=p.fx_shock,
        interest_rate_shock=p.interest_rate_shock,
        label=p.label,
    )


def build_initial_payload(
    local_bundle: Optional[LocalPortfolioBundle] = None,
) -> dict[str, Any]:
    """Build initial payload (synthetic demo by default; local bundle when explicitly mounted)."""
    demo = get_demo_portfolio()
    initial_scenario = ShockScenario(
        us_equity_shock=0.0,
        jp_equity_shock=0.0,
        fx_shock=0.0,
        label="ショックなし（全0%）",
    )
    default_compound_sc = _default_compound_scenario()

    demo_result = calculate_shock(
        holdings=demo["holdings"],
        scenario=initial_scenario,
        usdjpy=demo["usdjpy"],
        data_mode=demo["data_mode"],
        valuation_as_of=demo["valuation_as_of"],
    )
    demo_compound = calculate_compound_stress(
        holdings=demo["holdings"],
        scenario=default_compound_sc,
        usdjpy=demo["usdjpy"],
        data_mode=demo["data_mode"],
        valuation_as_of=demo["valuation_as_of"],
    )
    demo_hist_dict, demo_bt_dict = _build_historical_and_backtest_dicts(
        demo["holdings"],
        usdjpy=demo["usdjpy"],
        data_mode=demo["data_mode"],
        shock_result=demo_result,
        local_bundle=None,
    )

    if local_bundle is None:
        return {
            "presets": presets_to_list(),
            "compound_presets": compound_presets_to_list(),
            "initial_result": result_to_dict(demo_result),
            "compound_stress": compound_result_to_dict(demo_compound),
            "historical_risk": demo_hist_dict,
            "backtest": demo_bt_dict,
            "has_local_bundle": False,
        }

    snap = local_bundle.holdings_snapshot
    local_result = calculate_shock(
        holdings=snap.holdings,
        scenario=initial_scenario,
        usdjpy=local_bundle.effective_usdjpy,
        data_mode=DataMode.LOCAL,
        valuation_as_of=local_bundle.effective_as_of,
    )
    local_compound = calculate_compound_stress(
        holdings=snap.holdings,
        scenario=default_compound_sc,
        usdjpy=local_bundle.effective_usdjpy,
        data_mode=DataMode.LOCAL,
        valuation_as_of=local_bundle.effective_as_of,
    )
    local_hist_dict, local_bt_dict = _build_historical_and_backtest_dicts(
        snap.holdings,
        usdjpy=local_bundle.effective_usdjpy,
        data_mode=DataMode.LOCAL,
        shock_result=local_result,
        local_bundle=local_bundle,
    )
    return {
        "presets": presets_to_list(),
        "compound_presets": compound_presets_to_list(),
        "initial_result": result_to_dict(local_result),
        "compound_stress": compound_result_to_dict(local_compound),
        "historical_risk": local_hist_dict,
        "backtest": local_bt_dict,
        "has_local_bundle": True,
        "demo_fallback": {
            "initial_result": result_to_dict(demo_result),
            "compound_stress": compound_result_to_dict(demo_compound),
            "historical_risk": demo_hist_dict,
            "backtest": demo_bt_dict,
        },
    }


class ShockRequestHandler(BaseHTTPRequestHandler):
    """HTTP handler exposing display HTML and Python calculation API locally."""

    def log_message(self, format: str, *args: Any) -> None:
        # Suppress default stderr logging to avoid leaking local inputs into logs.
        return

    @property
    def _local_bundle(self) -> Optional[LocalPortfolioBundle]:
        return getattr(self.server, "local_bundle", None)

    def _send_json(self, status: HTTPStatus, body: dict[str, Any]) -> None:
        encoded = json.dumps(body, ensure_ascii=False).encode("utf-8")
        self.send_response(int(status))
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(encoded)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(encoded)

    def _send_html(self, html_bytes: bytes) -> None:
        self.send_response(int(HTTPStatus.OK))
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(html_bytes)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(html_bytes)

    def _send_markdown(self, md_text: str, *, filename: str) -> None:
        encoded = md_text.encode("utf-8")
        self.send_response(int(HTTPStatus.OK))
        self.send_header("Content-Type", "text/markdown; charset=utf-8")
        self.send_header("Content-Disposition", f'attachment; filename="{filename}"')
        self.send_header("Content-Length", str(len(encoded)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(encoded)

    def do_GET(self) -> None:  # noqa: N802
        path = self.path.split("?", 1)[0]
        if path in ("/", "/index.html"):
            self._send_html(SHOCK_HTML_PATH.read_bytes())
            return
        if path == "/api/initial":
            self._send_json(HTTPStatus.OK, build_initial_payload(self._local_bundle))
            return
        self._send_json(
            HTTPStatus.NOT_FOUND,
            {"error_code": "not_found", "message": f"未定義のパスです: {path}"},
        )

    def do_POST(self) -> None:  # noqa: N802
        path = self.path.split("?", 1)[0]
        if path not in ("/api/calculate", "/api/report.md"):
            self._send_json(
                HTTPStatus.NOT_FOUND,
                {"error_code": "not_found", "message": f"未定義のパスです: {path}"},
            )
            return

        content_length_raw = self.headers.get("Content-Length")
        try:
            content_length = int(content_length_raw or "0")
        except ValueError:
            self._send_json(
                HTTPStatus.BAD_REQUEST,
                {"error_code": "invalid_content_length", "message": "Content-Length が不正です。"},
            )
            return

        if content_length <= 0 or content_length > MAX_REQUEST_BYTES:
            self._send_json(
                HTTPStatus.BAD_REQUEST,
                {"error_code": "invalid_payload_size", "message": "リクエストボディのサイズが不正です。"},
            )
            return

        raw_body = self.rfile.read(content_length)
        try:
            payload = json.loads(raw_body.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            self._send_json(
                HTTPStatus.BAD_REQUEST,
                {"error_code": "invalid_json", "message": "JSON の解析に失敗しました。"},
            )
            return

        try:
            holdings, scenario, usdjpy, data_mode, as_of = parse_calculation_request(payload)
            bt_win = _parse_backtest_window(
                payload.get("backtest_window") if isinstance(payload, dict) else None
            )
            compound_sc, compound_sens = parse_compound_stress_subrequest(
                payload.get("compound_stress") if isinstance(payload, dict) else None,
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


def create_server(
    host: str = "127.0.0.1",
    port: int = 8765,
    *,
    local_bundle: Optional[LocalPortfolioBundle] = None,
) -> ThreadingHTTPServer:
    """Create a loopback-only ThreadingHTTPServer; refuses external bindings."""
    if host not in ALLOWED_LOOPBACK_HOSTS:
        raise ValueError(
            f"外部公開を防ぐため、ループバックアドレス（127.0.0.1 / localhost）のみ許可しています: {host!r}"
        )
    server = ThreadingHTTPServer((host, port), ShockRequestHandler)
    server.local_bundle = local_bundle  # type: ignore[attr-defined]
    return server

