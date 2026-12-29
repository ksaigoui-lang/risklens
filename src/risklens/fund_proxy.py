"""Explicit fund-to-index mapping for historical JPY risk. No fund name lookup."""
from __future__ import annotations

from dataclasses import dataclass, replace
from math import isfinite
from typing import Mapping, Sequence
from unicodedata import normalize

from risklens.jpy_returns import AlignedJpyReturnPanel, build_jpy_return_panel
from risklens.prices import FX, PriceSource, YahooSource, load_prices
from risklens.risk_metrics import (
    RiskContributionResult, VarEsResult, compute_historical_var_es, compute_risk_contribution,
)
from risklens.shock import AssetClass, HoldingInput, MissingFxRateError


@dataclass(frozen=True)
class Benchmark:
    benchmark: str
    currency: str = "USD"
    fx_hedged: bool = False

    def __post_init__(self):
        if (not isinstance(self.benchmark, str) or not self.benchmark.strip()
                or self.benchmark.strip() != self.benchmark or self.benchmark == FX
                or self.currency not in ("USD", "JPY") or type(self.fx_hedged) is not bool):
            raise ValueError("invalid benchmark, currency or hedge flag")


@dataclass(frozen=True)
class FundApproximation:
    symbol: str
    benchmark: str
    currency: str
    fx_hedged: bool
    value_jpy: float
    is_approximation: bool = True


@dataclass(frozen=True)
class FundRisk:
    panel: AlignedJpyReturnPanel | None
    var_es_95: VarEsResult | None
    risk_contribution: RiskContributionResult | None
    approximations: tuple[FundApproximation, ...]
    excluded_funds: tuple[HoldingInput, ...]
    warnings: tuple[str, ...]


def _key(name):
    return normalize("NFKC", name).strip()


def fund_risk(
    holdings: Sequence[HoldingInput], mapping: Mapping[str, str | Benchmark],
    start: str, end: str, *, source: PriceSource | None = None,
    usdjpy_spot: float | None = None, is_synthetic_history: bool = False,
) -> FundRisk:
    """Use load_local_holdings(...).holdings. The end date is exclusive.

    FUND-CASH-* is the broker importer's reserved JPY fund identifier.
    Unmapped funds are excluded from both the history and the valuation base.
    """
    rules = {}
    for name, config in mapping.items():
        key = _key(name)
        if not key or key == "投信相当額" or key in rules:
            raise ValueError("missing, anonymous or duplicate fund name")
        rule = Benchmark(config) if isinstance(config, str) else config
        if not isinstance(rule, Benchmark):
            raise ValueError("supply a benchmark symbol or Benchmark")
        rules[key] = rule

    included, excluded, proxies, warnings = [], [], {}, []
    tickers = {}
    native_us = False
    needs_fx = False
    seen = set()
    for h in holdings:
        if not h.symbol.strip() or h.symbol != h.symbol.strip() or h.symbol in seen:
            raise ValueError("expected unique nonempty holding identifiers")
        seen.add(h.symbol)
        if h.asset_class == AssetClass.JPY_CASH and h.symbol.startswith("FUND-CASH-"):
            rule = rules.get(_key(h.name))
            if rule is None:
                excluded.append(h)
                warnings.append(f"{h.symbol}: 連動指数未設定。評価額・リスク集計から除外")
                continue
            proxies[h.symbol] = FundApproximation(h.symbol, rule.benchmark, rule.currency,
                                                  rule.fx_hedged, h.market_value_native)
            tickers[h.symbol] = rule.benchmark
            needs_fx |= rule.currency == "USD" and not rule.fx_hedged
            warnings.append(f"{h.symbol}: {rule.benchmark} の終値で近似（基準価額ではありません）")
        elif h.asset_class != AssetClass.JPY_CASH:
            tickers[h.symbol] = h.symbol
            native_us |= h.asset_class == AssetClass.US_EQUITY
        included.append(h)

    if not tickers:
        warnings.append("価格系列のある対象がないためリスク算出不可")
        return FundRisk(None, None, None, (), tuple(excluded), tuple(warnings))
    if native_us and usdjpy_spot is None:
        raise MissingFxRateError("米国株の評価には基準ドル円が必要です")
    if usdjpy_spot is not None and (not isfinite(usdjpy_spot) or usdjpy_spot <= 0):
        raise MissingFxRateError("基準ドル円が不正です")
    if source is None:
        if is_synthetic_history:
            raise ValueError("synthetic history requires an explicit source")
        source = YahooSource()
    prices, fx = load_prices(source, list(dict.fromkeys(tickers.values())), start, end,
                             include_fx=native_us or needs_fx)
    by_symbol = {symbol: prices[key] for symbol, key in tickers.items()}

    # An unhedged USD index follows the existing US return path. Its valuation
    # starts in JPY: the same spot divides and multiplies it, cancelling exactly
    # in economic terms. Never infer an actual US equity's valuation spot.
    spot = usdjpy_spot
    if needs_fx and spot is None:
        spot = float(fx.dropna().iloc[-1])
    inputs = []
    for h in included:
        proxy = proxies.get(h.symbol)
        if proxy is None:
            inputs.append(h)
        elif proxy.currency == "USD" and not proxy.fx_hedged:
            inputs.append(replace(h, asset_class=AssetClass.US_EQUITY,
                                  market_value_native=proxy.value_jpy / spot))
        else:
            # JPY indices and hedged funds need the local return only.
            inputs.append(replace(h, asset_class=AssetClass.JP_EQUITY))

    panel = build_jpy_return_panel(
        inputs, by_symbol, usdjpy_spot=spot, usdjpy_history=fx,
        history_source_label=type(source).__name__ + ("（投信は指数近似）" if proxies else ""),
        is_synthetic_history=is_synthetic_history, extra_warnings=warnings,
    )
    risk = compute_historical_var_es(panel.portfolio_loss_jpy,
                                     base_value_jpy=panel.total_base_value_jpy,
                                     confidence_level=.95)
    contributions = compute_risk_contribution(panel, inputs)
    rows = tuple(replace(row, asset_class="fund_proxy") if row.symbol in proxies else row
                 for row in contributions.holdings)
    return FundRisk(panel, risk, replace(contributions, holdings=rows),
                    tuple(proxies.values()), tuple(excluded), tuple(warnings))
