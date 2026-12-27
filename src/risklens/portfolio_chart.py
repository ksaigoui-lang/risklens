"""Hypothetical daily rebalanced portfolio, using the existing JPY risk engine."""
import json

import pandas as pd

from risklens import (
    AssetClass, HoldingInput, build_jpy_return_panel, compute_historical_var_es,
    generate_demo_price_history,
)
from risklens.chart_server import Charts, WEB, period, serve
from risklens.prices import load_prices

SYMBOLS = ("AAPL", "MSFT", "7203.T", "6758.T")
BASE = 1_000_000


def portfolio_data(source=None):
    if source is None:
        prices, fx = generate_demo_price_history()
    else:
        prices, fx = load_prices(source, SYMBOLS, *period())
    common = pd.concat([*prices.values(), fx], axis=1, sort=True).dropna().tail(251)
    if len(common) < 251:
        raise ValueError("共通終値が251日分必要です")
    spot = float(common.iloc[-1, -1])
    holdings = []
    for symbol in prices:
        us = symbol.startswith("DEMO-US") or symbol in SYMBOLS[:2]
        kind = AssetClass.US_EQUITY if us else AssetClass.JP_EQUITY
        holdings.append(HoldingInput(symbol, symbol, kind, BASE / 4 / (spot if us else 1)))
    panel = build_jpy_return_panel(
        holdings, prices, usdjpy_history=fx, usdjpy_spot=spot, window_days=250,
        is_synthetic_history=source is None,
    )
    wealth = BASE * (1 + panel.portfolio_returns).cumprod()
    wealth = wealth.reindex(common.index)
    wealth.iloc[0] = BASE
    rows = pd.DataFrame({"date": wealth.index.strftime("%Y-%m-%d"), "yen": wealth,
                         "dd": 100 * (wealth / wealth.cummax() - 1)})
    risk = []
    for level in (.95, .99):
        result = compute_historical_var_es(panel.portfolio_loss_jpy, base_value_jpy=BASE,
                                          confidence_level=level)
        risk.append([round(level * 100), round(result.var_jpy), round(result.es_jpy)])
    return {"symbols": list(prices), "rows": rows.to_dict("records"), "risk": risk}


class PortfolioCharts(Charts):
    def route(self, path, query):
        if path == "/portfolio":
            return "text/html", (WEB / "portfolio.html").read_text(encoding="utf8")
        if path == "/basket":
            source = self.source if query.get("mode") == ["market"] else None
            return "application/json", json.dumps(portfolio_data(source), allow_nan=False)
        mime, body = super().route(path, query)
        if path == "/":
            body = body.replace("<!--portfolio-->", '<a href="/portfolio">仮想ポートフォリオ →</a>')
        return mime, body


if __name__ == "__main__":
    serve(PortfolioCharts)
