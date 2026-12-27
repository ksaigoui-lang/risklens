"""Offline synthetic allocation lab. Start with python -m risklens.optimization_app."""
import json

import numpy as np

from risklens import (AssetClass, HoldingInput, build_jpy_return_panel,
                      compute_historical_var_es, compute_risk_contribution,
                      generate_demo_price_history)
from risklens.allocation import allocations, moments
from risklens.chart_server import Charts, WEB, serve
from risklens.frontier import frontier_json, point

BASE = 1_000_000
CURRENT = [.4, .3, .2, .1]


def sample(days, weights=CURRENT):
    if days not in (125, 250, 500):
        raise ValueError("期間は125・250・500日から選択してください")
    prices, fx = generate_demo_price_history(raw_business_days=511, seed=20261227)
    spot = float(fx.iloc[-1])
    holdings = []
    for sym, weight in zip(prices, weights):
        us = sym.startswith("DEMO-US")
        kind = AssetClass.US_EQUITY if us else AssetClass.JP_EQUITY
        holdings.append(HoldingInput(sym, sym, kind, BASE * weight / (spot if us else 1)))
    panel = build_jpy_return_panel(holdings, prices, usdjpy_spot=spot, usdjpy_history=fx,
                                   window_days=days, is_synthetic_history=True)
    return panel, holdings


def report(days):
    panel, _ = sample(days)
    returns = panel.returns_df
    mu, cov = moments(returns)
    out = json.loads(frontier_json(returns, CURRENT))
    out.update(start=panel.start_date, end=panel.end_date)
    plans = allocations(returns)
    plans.update(equal=np.array(out["equal"]["weights"]), current=np.array(CURRENT))
    for key, weights in plans.items():
        p, holdings = sample(days, weights)
        risk = compute_historical_var_es(p.portfolio_loss_jpy, base_value_jpy=BASE,
                                         confidence_level=.95)
        shares = compute_risk_contribution(p, holdings).holdings
        by_symbol = {item.symbol: item.risk_contribution_share for item in shares}
        out[key] = dict(point(mu, cov, weights), var=round(risk.var_jpy), es=round(risk.es_jpy),
                        contributions=[by_symbol[s] for s in returns.columns])
    return out


class Optimization(Charts):
    def route(self, path, query):
        if path == "/":
            return "text/html", (WEB / "optimization.html").read_text(encoding="utf8")
        if path == "/analysis":
            return "application/json", json.dumps(report(int(query.get("days", [250])[0])),
                                                  allow_nan=False)
        raise ValueError("Unknown route")


if __name__ == "__main__":
    serve(Optimization)
