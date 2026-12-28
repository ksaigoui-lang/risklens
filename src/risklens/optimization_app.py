"""Synthetic demo and real-market JPY allocation lab (loopback only).

Start with: PYTHONPATH=src python -m risklens.optimization_app
Open http://127.0.0.1:8765/
"""
from __future__ import annotations

import json
import re
from datetime import datetime, timedelta, timezone
from typing import Sequence

import numpy as np
import pandas as pd

from risklens import (
    AssetClass,
    HoldingInput,
    build_jpy_return_panel,
    compute_historical_var_es,
    compute_risk_contribution,
    generate_demo_price_history,
)
from risklens.allocation import allocations, moments
from risklens.capped import capped_allocations
from risklens.chart_server import Charts, WEB, serve
from risklens.daily_charts import DailyCache
from risklens.fred import (
    DEFAULT_RF_CODE,
    RiskFreeRateSnapshot,
    compute_sharpe_ratio,
    latest_risk_free_rate,
)
from risklens.frontier import frontier_json, point
from risklens.prices import FX, PriceError, PriceSource, YahooSource, load_prices
from risklens.stooq import FallbackPriceSource, StooqSource

BASE = 1_000_000
CURRENT = [0.4, 0.3, 0.2, 0.1]
DEFAULT_MARKET_TICKERS = ("AAPL", "MSFT", "7203.T", "6758.T")
DEMO_ASSET_LABELS = ("米A", "米B", "日A", "日B")
MIN_TICKERS = 2
MAX_TICKERS = 8
CAP_BINDING_TOL = 1e-4
_TICKER_RE = re.compile(r"^[A-Za-z0-9^][A-Za-z0-9._^-]{0,19}$")


def default_market_source() -> PriceSource:
    """Default market source: DailyCache wrapping YahooSource with StooqSource fallback."""
    return DailyCache(FallbackPriceSource(YahooSource(), StooqSource()))


def parse_cap(raw_cap: str | float | int | None, n_assets: int) -> float | None:
    """Validate optional per-asset upper weight cap (decimal in [1/n, 1])."""
    if raw_cap is None:
        return None
    if isinstance(raw_cap, str):
        stripped = raw_cap.strip().lower()
        if not stripped or stripped in ("none", "off", "null"):
            return None
        try:
            cap_val = float(stripped)
        except ValueError as exc:
            raise ValueError(f"上限制約（cap）の数値が不正です: {raw_cap!r}") from exc
    elif isinstance(raw_cap, bool):
        raise ValueError("上限制約（cap）は数値で指定してください。")
    else:
        cap_val = float(raw_cap)

    if not np.isfinite(cap_val):
        raise ValueError("上限制約（cap）に無効な数値（NaN/無限大）は指定できません。")
    min_feasible = 1.0 / float(n_assets)
    if cap_val < min_feasible - 1e-12:
        raise ValueError(
            f"実行不可能な上限制約です：{n_assets} 銘柄で合計 100% を満たすには "
            f"1 銘柄上限 {min_feasible * 100:.2f}% 以上が必要です（指定: {cap_val * 100:.2f}%）。"
        )
    if cap_val > 1.0 + 1e-12:
        raise ValueError(
            f"上限制約（cap）は 100%（1.0）以下で指定してください（指定: {cap_val * 100:.2f}%）。"
        )
    return min(1.0, max(min_feasible, cap_val))


def parse_tickers(raw: str | Sequence[str] | None) -> tuple[str, ...]:
    """Parse and validate 2..8 unique equity tickers (never accepting FX or empty tokens)."""
    if raw is None:
        return DEFAULT_MARKET_TICKERS
    if isinstance(raw, str):
        tokens = [tok.strip().upper() for tok in re.split(r"[,\s、]+", raw.strip()) if tok.strip()]
    else:
        tokens = [str(tok).strip().upper() for tok in raw if str(tok).strip()]

    if len(tokens) < MIN_TICKERS or len(tokens) > MAX_TICKERS:
        raise ValueError(
            f"ティッカーは {MIN_TICKERS}〜{MAX_TICKERS} 銘柄で指定してください（現在 {len(tokens)} 件）。"
        )
    if len(set(tokens)) != len(tokens):
        raise ValueError("重複したティッカーが指定されています。異なる銘柄を入力してください。")
    for tok in tokens:
        if tok == FX or tok == "JPY=X":
            raise ValueError(f"為替シンボル {tok} は自動取得されるため銘柄欄に含めないでください。")
        if not _TICKER_RE.match(tok):
            raise ValueError(f"不正なティッカー形式です: {tok!r}")
    return tuple(tokens)


def infer_asset_class(ticker: str) -> AssetClass:
    """Classify `.T` / JP indices / `DEMO-JP-*` as JPY equity, others as USD equity."""
    upper = ticker.upper()
    if upper.startswith("DEMO-JP") or upper.endswith(".T") or upper in ("^N225", "^TOPX", "N225"):
        return AssetClass.JP_EQUITY
    return AssetClass.US_EQUITY


def market_period(days: int, *, end_date: str | None = None) -> tuple[str, str]:
    """Compute an ISO date range `[start, end)` wide enough for `days + 1` common sessions."""
    if end_date is None:
        # Exclude the current New York session even after Tokyo has closed.
        end_d = datetime.now(timezone(timedelta(hours=-5))).date()
    else:
        end_d = datetime.fromisoformat(end_date).date()
    lookback_calendar_days = max(460, int(days * 2.3) + 120)
    start_d = end_d - timedelta(days=lookback_calendar_days)
    return start_d.isoformat(), end_d.isoformat()


def sample(days: int, weights: Sequence[float] = CURRENT):
    """Build synthetic demo JPY return panel (backward-compatible entry point)."""
    if days not in (125, 250, 500):
        raise ValueError("期間は125・250・500日から選択してください")
    prices, fx = generate_demo_price_history(raw_business_days=511, seed=20261227)
    spot = float(fx.iloc[-1])
    holdings = []
    for sym, weight in zip(prices, weights):
        us = sym.startswith("DEMO-US")
        kind = AssetClass.US_EQUITY if us else AssetClass.JP_EQUITY
        holdings.append(HoldingInput(sym, sym, kind, BASE * weight / (spot if us else 1)))
    panel = build_jpy_return_panel(
        holdings,
        prices,
        usdjpy_spot=spot,
        usdjpy_history=fx,
        window_days=days,
        is_synthetic_history=True,
    )
    return panel, holdings


def _panel_from_loaded_prices(
    prices: dict[str, pd.Series],
    fx: pd.Series | None,
    tickers: Sequence[str],
    days: int,
    weights: Sequence[float],
    *,
    is_synthetic: bool,
    source_label: str,
):
    series_list = [prices[t] for t in tickers]
    if fx is not None:
        series_list.append(fx)
    common = pd.concat(series_list, axis=1, sort=True).dropna()
    required_price_days = days + 1
    if len(common) < required_price_days:
        raise PriceError(
            f"共通営業日の終値が不足しています（必要 {required_price_days} 日に対し {len(common)} 日。"
            "欠損日の0埋めは行いません。期間を短くするか銘柄を見直してください）。"
        )
    spot = float(common.iloc[-1, -1]) if fx is not None else None
    holdings = []
    for sym, weight in zip(tickers, weights):
        kind = infer_asset_class(sym)
        if kind == AssetClass.US_EQUITY:
            if spot is None or spot <= 0:
                raise PriceError("USD/JPY 終値が取得できないため米国株を円換算できません（0埋め禁止）。")
            native_val = BASE * float(weight) / spot
        else:
            native_val = BASE * float(weight)
        holdings.append(HoldingInput(sym, sym, kind, native_val))

    panel = build_jpy_return_panel(
        holdings,
        {t: prices[t] for t in tickers},
        usdjpy_spot=spot,
        usdjpy_history=fx,
        window_days=days,
        is_synthetic_history=is_synthetic,
        history_source_label=source_label,
    )
    return panel, holdings, spot


def _resolve_risk_free(
    *,
    rf_source: str,
    rf_rate: float | None,
    rf_fetcher=None,
) -> RiskFreeRateSnapshot:
    if rf_rate is not None:
        if not np.isfinite(rf_rate):
            raise ValueError(f"無リスク金利（rf_rate）が無効です: {rf_rate!r}")
        pct = float(rf_rate) * 100.0
        return RiskFreeRateSnapshot(
            code="CUSTOM",
            rate_decimal=float(rf_rate),
            rate_percent=pct,
            observation_date=None,
            source_label=f"指定金利（{pct:.2f}%）",
            is_fallback=False,
            fallback_reason=None,
        )
    if rf_source == "fred":
        return latest_risk_free_rate(DEFAULT_RF_CODE, fetcher=rf_fetcher)
    if rf_source == "none":
        return RiskFreeRateSnapshot(
            code="ZERO",
            rate_decimal=0.0,
            rate_percent=0.0,
            observation_date=None,
            source_label="無リスク金利 0.00%（FRED 未取得）",
            is_fallback=False,
            fallback_reason=None,
        )
    raise ValueError(f"不正な rf_source です: {rf_source!r}")


def report(
    days: int,
    *,
    mode: str = "demo",
    tickers: str | Sequence[str] | None = None,
    source: PriceSource | None = None,
    start: str | None = None,
    end: str | None = None,
    cap: str | float | int | None = None,
    rf_source: str = "none",
    rf_rate: float | None = None,
    rf_fetcher=None,
) -> dict:
    """Compute historical JPY efficient frontier, allocations, VaR/ES, Sharpe (0% & FRED), and risk contributions."""
    if days not in (125, 250, 500):
        raise ValueError("期間は125・250・500日から選択してください")
    if mode not in ("demo", "market"):
        raise ValueError(f"mode は 'demo' または 'market' を指定してください: {mode!r}")

    if mode == "demo":
        prices, fx = generate_demo_price_history(raw_business_days=511, seed=20261227)
        ordered_tickers = tuple(prices.keys())
        validated_cap = parse_cap(cap, len(ordered_tickers))
        base_weights: Sequence[float] = CURRENT
        is_synthetic = True
        source_label = "合成デモ履歴（seed=20261227・実保有なし）"
        mode_label = "合成デモ"
        asset_labels = list(DEMO_ASSET_LABELS)
        include_current = True
    else:
        ordered_tickers = parse_tickers(tickers)
        validated_cap = parse_cap(cap, len(ordered_tickers))
        has_us = any(infer_asset_class(t) == AssetClass.US_EQUITY for t in ordered_tickers)
        price_source = source if source is not None else default_market_source()
        req_start, req_end = (start, end) if (start and end) else market_period(days)
        prices, fx = load_prices(price_source, ordered_tickers, req_start, req_end, include_fx=has_us)
        base_weights = [1.0 / len(ordered_tickers)] * len(ordered_tickers)
        is_synthetic = False
        source_label = f"実価格（{type(price_source).__name__}・共通営業日アライン・0埋めなし）"
        mode_label = "実価格"
        asset_labels = list(ordered_tickers)
        include_current = False

    rf_snapshot = _resolve_risk_free(rf_source=rf_source, rf_rate=rf_rate, rf_fetcher=rf_fetcher)

    panel, _, spot = _panel_from_loaded_prices(
        prices,
        fx,
        ordered_tickers,
        days,
        base_weights,
        is_synthetic=is_synthetic,
        source_label=source_label,
    )
    returns = panel.returns_df
    mu, cov = moments(returns)
    out = json.loads(frontier_json(returns, base_weights, cap=validated_cap))

    if validated_cap is not None:
        raw_capped = capped_allocations(returns, cap=validated_cap)
        plans = {
            "minimum": raw_capped["minimum"],
            "sharpe": raw_capped["sharpe"],
            "parity": raw_capped["risk_budget"],
        }
        constraint_desc = (
            f"空売りなし・合計100%・1銘柄上限 {validated_cap * 100:.1f}%"
            "（上限到達時はリスク寄与率が均等にならない）"
        )
        parity_label = "制約付きリスク予算"
    else:
        plans = allocations(returns)
        constraint_desc = "空売りなし・合計100%（上限キャップなし）"
        parity_label = "リスクパリティ"

    plans["equal"] = np.array(out["equal"]["weights"])
    if include_current:
        plans["current"] = np.array(CURRENT)

    out.update(
        mode=mode,
        mode_label=mode_label,
        days=days,
        start=panel.start_date,
        end=panel.end_date,
        n_observations=panel.n_observations,
        dropped_missing_days=panel.dropped_missing_days,
        asset_labels=asset_labels,
        include_current=include_current,
        source_label=source_label,
        usdjpy_spot=spot,
        cap=validated_cap,
        cap_enabled=(validated_cap is not None),
        parity_label=parity_label,
        risk_free=rf_snapshot.to_dict(),
        assumptions={
            "estimation_days": days,
            "annualization_factor": 252,
            "risk_free_rate": 0.0,
            "market_risk_free_rate": rf_snapshot.rate_decimal,
            "market_risk_free_label": rf_snapshot.source_label,
            "market_risk_free_is_fallback": rf_snapshot.is_fallback,
            "cap": validated_cap,
            "constraints": constraint_desc,
            "base_jpy": BASE,
            "fx_hedged": False,
            "currency_rule": "末尾 .T を日本株（円建て）、それ以外を米国株（USDJPY=X で円換算）として評価",
        },
    )

    constrained_keys = {"minimum", "sharpe", "parity"}
    for key, weights in plans.items():
        p, holdings, _ = _panel_from_loaded_prices(
            prices,
            fx,
            ordered_tickers,
            days,
            weights,
            is_synthetic=is_synthetic,
            source_label=source_label,
        )
        risk = compute_historical_var_es(
            p.portfolio_loss_jpy,
            base_value_jpy=BASE,
            confidence_level=0.95,
        )
        shares = compute_risk_contribution(p, holdings).holdings
        by_symbol = {item.symbol: item.risk_contribution_share for item in shares}
        pt = point(mu, cov, weights)
        if validated_cap is not None and key in constrained_keys:
            cap_binding = [bool(w >= validated_cap - CAP_BINDING_TOL) for w in pt["weights"]]
        else:
            cap_binding = [False] * len(ordered_tickers)
        binding_assets = [asset_labels[i] for i, is_hit in enumerate(cap_binding) if is_hit]
        out[key] = dict(
            pt,
            var=round(risk.var_jpy),
            es=round(risk.es_jpy),
            sharpe_rf0=compute_sharpe_ratio(pt["return"], pt["volatility"], 0.0),
            sharpe_rf_market=compute_sharpe_ratio(
                pt["return"], pt["volatility"], rf_snapshot.rate_decimal
            ),
            contributions=[by_symbol[s] for s in returns.columns],
            cap_binding=cap_binding,
            binding_assets=binding_assets,
        )
    return out


class Optimization(Charts):
    source: PriceSource = default_market_source()
    rf_fetcher = None

    def route(self, path, query):
        if path == "/":
            return "text/html", (WEB / "optimization.html").read_text(encoding="utf8")
        if path in ("/analysis", "/report.md"):
            days = int(query.get("days", ["250"])[0])
            mode = query.get("mode", ["demo"])[0]
            tickers_raw = query.get("tickers", [""])[0] or None
            cap_raw = query.get("cap", [""])[0] or None
            rf_source = query.get("rf", ["none"])[0]
            payload = report(
                days,
                mode=mode,
                tickers=tickers_raw,
                source=self.source if mode == "market" else None,
                cap=cap_raw,
                rf_source=rf_source,
                rf_fetcher=type(self).rf_fetcher,
            )
            if path == "/report.md":
                from risklens.report_export import render_optimization_report_markdown

                return "text/markdown", render_optimization_report_markdown(payload)
            return "application/json", json.dumps(payload, allow_nan=False)
        raise ValueError("Unknown route")


if __name__ == "__main__":
    serve(Optimization)
